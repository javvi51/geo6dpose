#Debugging
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

#Imports
import os
import numpy as np
import json
import torch
import cv2
from tqdm import tqdm 
import glob
import matplotlib.pyplot as plt
from time import time

from core.rendering import OffscreenRenderer
from core.utils import get_itodd_K, compute_t_init, save_results_to_csv, load_ppf_npz, interleave_candidates
from core.dino import load_dinov3, embed_real_img_close_view, get_topk_poses_dense
from core.pcd_registration import icp_refine_from_zbuffer, intrinsics_from_K, get_topk_poses_ppf

#region Helper Functions
def load_itodd_obj(renderer, class_id, model3D_folder):
    model_path = os.path.join(model3D_folder, "models_info.json")

    with open(model_path) as f:
        model_data = json.load(f)
        diameter = model_data[str(class_id)]['diameter']

    obj_path = os.path.join(model3D_folder, f"obj_{class_id:06d}.ply")
    mesh_data = renderer.load_object(obj_path, scale=0.001)

    return mesh_data, diameter

def get_obj_class_count(test_tgts, image_id):
    for entry in test_tgts:
        if entry["im_id"] == image_id:
            return entry["inst_count"], entry["obj_id"]
    
def get_masks(test_folder, image_id):
    mask_folder = os.path.join(test_folder, "mask_visib")
    pattern = os.path.join(mask_folder, f"{image_id:06d}_*.png")

    mask_paths = sorted(glob.glob(pattern))
    return [cv2.imread(p, cv2.IMREAD_GRAYSCALE) for p in mask_paths]

def get_bbox(mask):
    ys, xs = np.nonzero(mask)

    if len(xs) == 0 or len(ys) == 0:
        return None  # no foreground

    xmin, xmax = xs.min(), xs.max()
    ymin, ymax = ys.min(), ys.max()

    return int(xmin), int(ymin), int(xmax - xmin), int(ymax - ymin)

def plot_ppf(renderer, topk):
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

#endregion

if __name__ == "__main__":
    # Choose which modalities to load
    USE_EMBEDDINGS = True
    USE_PPF = True
    k_dino = 5
    k_ppf = 5

    #Tryout Embeddings with a real image and a rendered image
    model3D_folder = "datasets/itodd/models_eval"
    K = get_itodd_K()
    width, height = 1280, 960
    intr = intrinsics_from_K(K, width, height)

    renderer = OffscreenRenderer(K, width, height)
    dino_model = load_dinov3()

    test_folder = "datasets/itodd/test/000001"
    with open("datasets/itodd/test_targets_bop19.json") as f:
        test_tgts = json.load(f)
    
    results = []
    image_times = {}

    # (Offline) Load Precomputed embeddigs of renderings from many poses
    obj_ids = range(1, 29)
    object_data = {}

    for class_id in tqdm(obj_ids, desc="Loading Data"):
        entry = {}

        # --- Dino embeddings ---
        if USE_EMBEDDINGS:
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
    for gray in tqdm(sorted(os.listdir(os.path.join(test_folder, "gray"))), desc=f"ITODD Testing"):
        start = time()
        img = cv2.imread(os.path.join(test_folder, "gray", gray))
        depth = cv2.imread(os.path.join(test_folder, "depth", gray), cv2.IMREAD_UNCHANGED)

        image_id = int(gray.split(".")[0])
        if image_id in {318, 319, 320}:
            continue
        count, class_id = get_obj_class_count(test_tgts, image_id)
        masks = get_masks(test_folder, image_id)
        bboxes = [get_bbox(m) for m in masks]
        mesh_data, diameter = load_itodd_obj(renderer, class_id, model3D_folder)
        
        for i in range(count):
            # If plotting results per obj:
            #renderer = OffscreenRenderer(K, width, height)
            #mesh_data, diameter = load_itodd_obj(renderer, class_id, model3D_folder)
            
            mask = masks[i]

            # Compute t_init
            bbox = bboxes[i]
            if bbox is None:
                tqdm.write(f"⚠️ Warning: empty bbox on img {image_id}, mask {i}. Skipping...")
                continue

            elif all(v == -1 for v in bbox):
                tqdm.write(f"⚠️ Warning: empty bbox on img {image_id}, mask {i}. Skipping...")
                continue  # Skip invalid bbox
            bbox = np.array(bbox)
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
                                            object_data[class_id]["emb"]['R'], p1, m1, dim, k=5)
                topk_T = [np.vstack((np.hstack((R, t_init.reshape(3, 1))), [0, 0, 0, 1])) for R in topk_R]
                topk_candidates.extend(topk_T)
            
            if USE_PPF: 
                # Find top-k similar 3D descriptors
                masked_depth = cv2.bitwise_and(depth, depth, mask=mask)
                topk = get_topk_poses_ppf(masked_depth, object_data[class_id]["ppf"]["points"], 
                                          object_data[class_id]["ppf"]["normals"], 
                                          object_data[class_id]["ppf"]["hash_table"], 
                                          object_data[class_id]["ppf"]["meta"], intr, k=5, stride=10)
                k_ppf_ = len(topk)
                if len(topk) == 0:
                    tqdm.write(f"⚠️ Warning: No ppf candidates found on img {image_id}, mask {i}.")
                    topk_candidates.extend([np.eye(4)]) 
                    k_ppf_ += 1
                else:
                    plot=False
                    if plot:
                        plot_ppf(renderer, topk)
                    topk_candidates.extend(topk) 
            #Interleave Fusion
            topk_candidates = interleave_candidates(topk_candidates, k_dino, k_ppf_)

            # ICP Alignment
            T_refined, chamfer = icp_refine_from_zbuffer(renderer, intr, mask, depth, topk_candidates, diameter/1000, plot=False)
            if T_refined is not False: #Skip empty pcds
                R_refined, t_refined = T_refined[:3,:3], T_refined[:3, 3]
                results.append({
                        "scene_id": "000001",
                        "im_id": f'{image_id:06d}',
                        "obj_id": class_id,
                        "score": 1 / (1 + np.exp(-(2.197 / (diameter * 0.15 - diameter * 0.05) * (diameter * 0.15 - chamfer)))), #Sigmoid confidence based on chamfer distance
                        "R": R_refined,
                        "t": t_refined,
                        "time": -1
                        })
            else:
                tqdm.write(f"⚠️ Warning: Pointcloud size < 20 points on img {gray}, mask {i}. Skipping...")
        image_times[f"{image_id:06d}"] = time() - start
    for r in results:
        r["time"] = image_times[r["im_id"]]        
    save_results_to_csv(save_path='results/bl_itodd-test.csv', results=results)

    renderer.cleanup()


