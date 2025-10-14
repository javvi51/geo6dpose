#Debugging
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

#Imports
import os
import numpy as np
import json
import torch
from scipy.spatial import cKDTree
import cv2
from tqdm import tqdm 
import glob
import matplotlib.pyplot as plt
from time import time

from core.rendering import OffscreenRenderer
from core.utils import get_lm_K, compute_t_init, save_results_to_csv, load_ppf_npz, interleave_candidates
from core.dino import load_dinov3, embed_real_img_close_view, get_topk_poses_dense
from core.pcd_registration import icp_refine_from_zbuffer, intrinsics_from_K, get_topk_poses_ppf

#region Helper Functions
def load_lm_obj(renderer, class_id, model3D_folder):
    model_path = os.path.join(model3D_folder, "models_info.json")

    with open(model_path) as f:
        model_data = json.load(f)
        diameter = model_data[str(class_id)]['diameter']

    obj_path = os.path.join(model3D_folder, f"obj_{class_id:06d}.ply")
    mesh_data = renderer.load_object(obj_path, scale=0.001)

    return mesh_data, diameter

def get_obj_list(scene_gt, image_id):
    """Return a list of obj_ids present in a given image_id from scene_gt."""
    return [obj["obj_id"] for obj in scene_gt[str(image_id)]]
    
def get_masks(test_folder, image_id):
    mask_folder = os.path.join(test_folder, "mask_visib")
    pattern = os.path.join(mask_folder, f"{image_id:06d}_*.png")

    mask_paths = sorted(glob.glob(pattern))
    return [cv2.imread(p, cv2.IMREAD_GRAYSCALE) for p in mask_paths]

def get_bboxes(info, image_id):
    return [obj["bbox_visib"] for obj in info[str(image_id)]]

def plot_k(renderer, topk):
    fig, axes = plt.subplots(1, len(topk) + 1, figsize=(4*(len(topk)+1), 4))

    # --- Ground truth rendering ---
    axes[0].imshow(img)
    axes[0].set_title("Ground Truth")
    axes[0].axis("off")

    idx=0
    for T_init in topk:
        # Render the candidate
        pred_img = renderer.render(T_init[:3, :3], T_init[:3, 3], depth=False)
        axes[idx+1].imshow(pred_img)
        axes[idx+1].set_title(f"Top-{idx+1}")
        axes[idx+1].axis("off")
        idx+=1

    plt.tight_layout()
    plt.show()

def show_depth_matplotlib(depth: np.ndarray, title="Depth, red areas are 0 value"):
    """
    Show depth image in grayscale with zeros colored red.
    depth: 2D numpy array of shape (H, W)
    """
    assert depth.ndim == 2, "Depth must be a 2D array"

    # Normalize valid depth values for grayscale
    valid_mask = depth > 0
    depth_norm = np.zeros_like(depth, dtype=np.float32)
    if np.any(valid_mask):
        vmin, vmax = depth[valid_mask].min(), depth[valid_mask].max()
        depth_norm[valid_mask] = (depth[valid_mask] - vmin) / (vmax - vmin)
    
    # Create RGB image: grayscale for valid pixels
    depth_rgb = np.zeros((*depth.shape, 3), dtype=np.float32)
    depth_rgb[valid_mask] = np.stack([depth_norm[valid_mask]]*3, axis=-1)

    # Set invalid pixels (depth==0) to red
    depth_rgb[~valid_mask] = [1.0, 0.0, 0.0]  # RGB red

    plt.figure(figsize=(8, 6))
    plt.imshow(depth_rgb)
    plt.axis('off')
    plt.title(title)
    plt.show()

    return depth_rgb

def fill_depth_nearest(depth):
    """
    Fill zeros in depth (2D array) by nearest non-zero pixel value.
    depth: float array (meters or mm), zeros mark invalid.
    Returns filled_depth (same dtype).
    """
    depth = depth.copy()
    h, w = depth.shape
    valid_mask = depth > 0
    if valid_mask.sum() == 0:
        return depth  # nothing to do

    ys, xs = np.nonzero(valid_mask)
    vals = depth[ys, xs]

    tree = cKDTree(np.vstack((ys, xs)).T)
    zero_ys, zero_xs = np.nonzero(~valid_mask)
    if zero_ys.size == 0:
        return depth

    dists, idxs = tree.query(np.vstack((zero_ys, zero_xs)).T, k=1)
    depth[zero_ys, zero_xs] = vals[idxs]
    return depth

#endregion

if __name__ == "__main__":
    #depth = cv2.imread('datasets/lmo/test/000002/depth/001176.png', cv2.IMREAD_UNCHANGED)
    #show_depth_matplotlib(depth)

    # Choose which modalities to load and the top-k candidate numbers
    USE_EMBEDDINGS = True
    USE_PPF = True
    k_dino = 5
    k_ppf = 5

    #Tryout Embeddings with a real image and a rendered image
    model3D_folder = "datasets/lmo/models"
    K = get_lm_K()
    width, height = 640, 480
    intr = intrinsics_from_K(K, width, height)

    renderer = OffscreenRenderer(K, width, height)
    
    test_folder = "datasets/lmo/test/000002"
    with open(os.path.join(test_folder, "scene_gt.json")) as f:
        scene_gt = json.load(f)
    with open(os.path.join(test_folder, "scene_gt_info.json")) as f:
        info = json.load(f)
    
    results = []
    image_times = {}
    
    # (Offline) Load Precomputed embeddigs of renderings from many poses
    obj_ids = [1, 5, 6, 8, 9, 10, 11, 12]
    object_data = {}

    for class_id in tqdm(obj_ids, desc="Loading Data"):
        entry = {}
        
        # --- Dino embeddings ---
        if USE_EMBEDDINGS:
            dino_model = load_dinov3()
            emb_path = os.path.join(model3D_folder, f'embed_{class_id:06d}.pt')
            emb = torch.load(emb_path, map_location="cpu", weights_only=True)
            entry["emb"] = {
                "p2": emb["p2"],
                "m2": emb["m2"],
                "R": emb["R"],
            }

        # --- PPF hash table ---
        if USE_PPF:
            ppf_path = os.path.join(model3D_folder, f"ppf_hash_{class_id:06d}.npz")
            hash_table, pts_model, nrms_model, meta = load_ppf_npz(ppf_path)
            entry["ppf"] = {
                "hash_table": hash_table,
                "points": pts_model,
                "normals": nrms_model,
                "meta": meta,
            }

        # Store everything
        object_data[class_id] = entry

    # (Online) Pose prediction per object in each image
    for rgb in tqdm(sorted(os.listdir(os.path.join(test_folder, "rgb"))), desc=f"LineMod-O Testing"):
        start = time()
        img = cv2.imread(os.path.join(test_folder, "rgb", rgb))
        depth = cv2.imread(os.path.join(test_folder, "depth", rgb), cv2.IMREAD_UNCHANGED)

        image_id = int(rgb.split(".")[0])
        obj_list = get_obj_list(scene_gt, image_id)
        masks = get_masks(test_folder, image_id)
        bboxes = get_bboxes(info, image_id)

        for i in range(len(obj_list)):
            class_id = obj_list[i]
            renderer = OffscreenRenderer(K, width, height)
            mesh_data, diameter = load_lm_obj(renderer, obj_list[i], model3D_folder)
            mask = masks[i]

            # Compute t_init
            bbox = np.array(bboxes[i])
            if all(v == -1 for v in bbox):
                tqdm.write(f"⚠️ Warning: empty bbox on img {image_id}, mask {i}. Skipping...")
                continue  # Skip invalid bbox
            bbox[bbox < 0] = 0 # Correct outliers if any

            bbox_center = (int(bbox[0] + bbox[2]/ 2), int(bbox[1] + bbox[3]/ 2))
            t_init = compute_t_init(depth, bbox_center, diameter, K)
            if all(v == 0 for v in t_init):
                tqdm.write(f"⚠️ Warning: invalid depth=0 region on img {image_id}, mask {i}. Skipping...")
                continue  # Skip invalid depth region
            
            topk_candidates = []
            
            if USE_EMBEDDINGS:
                # Embedding of the image close view and 3d descriptor
                p1, m1, dim = embed_real_img_close_view(img, mask, bbox, dino_model)

                # Find top-k similar embeddings
                topk_R = get_topk_poses_dense(object_data[class_id]["emb"]['p2'].to("cuda"), 
                                            object_data[class_id]["emb"]['m2'].to("cuda"), 
                                            object_data[class_id]["emb"]['R'], p1, m1, dim, k=k_dino)
                topk_T = [np.vstack((np.hstack((R, t_init.reshape(3, 1))), [0, 0, 0, 1])) for R in topk_R]
                topk_candidates.extend(topk_T)
                plot=False
                if plot:
                    plot_k(renderer, topk_T)
            k_ppf_ = k_ppf
            if USE_PPF: 
                # Find top-k similar 3D descriptors
                masked_depth = cv2.bitwise_and(depth, depth, mask=mask)
                topk = get_topk_poses_ppf(masked_depth, object_data[class_id]["ppf"]["points"], 
                                          object_data[class_id]["ppf"]["normals"], 
                                          object_data[class_id]["ppf"]["hash_table"], 
                                          object_data[class_id]["ppf"]["meta"], intr, k=k_ppf, stride=10)
                k_ppf_ = len(topk)
                if len(topk) == 0:
                    tqdm.write(f"⚠️ Warning: No ppf candidates found on img {image_id}, mask {i}.")
                    topk_candidates.extend([np.eye(4)]) 
                    k_ppf_ += 1
                else:
                    plot=False
                    if plot:
                        plot_k(renderer, topk)
                    topk_candidates.extend(topk)
            
            #Interleave Fusion
            topk_candidates = interleave_candidates(topk_candidates, k_dino, k_ppf_)

            # ICP Alignment
            T_refined, chamfer = icp_refine_from_zbuffer(renderer, intr, mask, depth, topk_candidates, diameter/1000, plot=False)
            
            if T_refined is not False: #Skip empty pcds
                R_refined, t_refined = T_refined[:3,:3], T_refined[:3, 3]
                results.append({
                        "scene_id": "000002",
                        "im_id": f'{image_id:06d}',
                        "obj_id": obj_list[i],
                        "score": 1 / (1 + np.exp(-(2.197 / (diameter * 0.15 - diameter * 0.05) * (diameter * 0.15 - chamfer)))),
                        "R": R_refined,
                        "t": t_refined,
                        "time": -1
                        })
                
            else:
                tqdm.write(f"⚠️ Warning: Pointcloud size < 20 points on img {rgb}, mask {i}. Skipping...")
        image_times[f"{image_id:06d}"] = time() - start
    for r in results:
        r["time"] = image_times[r["im_id"]]        
    save_results_to_csv(save_path='results/ppf_lmo-test.csv', results=results)

    renderer.cleanup()