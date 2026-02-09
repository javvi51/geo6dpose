
#Debugging
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

#Imports
import os
import numpy as np
import json
import torch
import argparse
import cv2
from tqdm import tqdm 
import glob
import matplotlib.pyplot as plt
import time

from core.rendering import OffscreenRenderer, composite_renderings_on_img
from core.utils import load_camera_parameters, save_results_to_csv, get_bbox, failsafe_pose
from core.utils import detect_extension, build_target_index
from core.dino import load_dino, resize_obj, get_patch_features, dense_filtering
from core.dino import backproject_centers_to_pcd, sparse_filtering
from core.pcd_registration import intrinsics_from_K, icp_refine_from_zbuffer, pointcloud_from_depth, ransac_filtering_error, visualize_correspondences

from inference.test_dino import run_warm_up_silent

#region Helper Functions

def get_masks_for_target_tless(scene_path, image_id, obj_id):
    """
    Get masks for a given object ID in T-LESS using scene_gt.json index order.
    Prevents relying on tgt_index ordering.

    Args:
        scene_path: /path/to/scene_xxxxxx
        image_id: int (frame number)
        obj_id: int (target object ID)

    Returns:
        list of binary masks belonging to that object in the image
    """
    scene_gt_file = os.path.join(scene_path, "scene_gt.json")
    if not os.path.exists(scene_gt_file):
        return []

    with open(scene_gt_file, "r") as f:
        scene_gt = json.load(f)

    img_key = str(int(image_id))
    if img_key not in scene_gt:
        return []

    masks = []
    gt_instances = scene_gt[img_key]  # list of object instances in this frame

    for instance_index, inst in enumerate(gt_instances):
        if inst["obj_id"] == obj_id:
            mask_path = os.path.join(
                scene_path, "mask_visib", f"{image_id:06d}_{instance_index:06d}.png"
            )
            if os.path.exists(mask_path):
                mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
                masks.append(mask)

    return masks

def get_masks_for_target(scene_path, image_id, obj_id, tgt_index):
    """
    Retrieve all masks corresponding to the given object in an image.
    Returns a list (even if there’s just one mask).
    """
    key = (int(os.path.basename(scene_path)), image_id)
    mask_folder = os.path.join(scene_path, "mask_visib")
    mask_paths = sorted(glob.glob(os.path.join(mask_folder, f"{image_id:06d}_*.png")))

    obj_list = tgt_index.get(key, [])
    masks = []

    for i, current_obj_id in enumerate(obj_list):
        if current_obj_id == obj_id and i < len(mask_paths):
            masks.append(cv2.imread(mask_paths[i], cv2.IMREAD_GRAYSCALE))
    return masks

def plot_k(img, renderer, embeddings, topk_idx, max_k=5):
    """
    Visualize the top-k template renderings next to the input crop.

    Args:
        img:          np.ndarray (H, W, 3) – cropped RGB scene image
        renderer:     Renderer instance
        embeddings:   dict containing template data ("T", etc.)
        topk_idx:     list/array of indices of top-k templates
        max_k:        how many to show at most
    """
    k = min(len(topk_idx), max_k)
    fig, axes = plt.subplots(1, k + 1, figsize=(4 * (k + 1), 4))

    # --- Left: input image ---
    axes[0].imshow(img)
    axes[0].set_title("Input Crop")
    axes[0].axis("off")

    # --- Render top-k templates ---
    for i, idx in enumerate(topk_idx[:k]):
        T_init = idx["T"]
        if torch.is_tensor(T_init):
            T_init = T_init.cpu().numpy()

        pred_img = renderer.render(T_init[:3, :3], T_init[:3, 3], depth=False)
        axes[i + 1].imshow(pred_img)
        axes[i + 1].set_title(f"Top-{i + 1}")
        axes[i + 1].axis("off")

    plt.tight_layout()
    plt.show()

def load_K_tless(scene_path, image_id):
    camera_json_path = os.path.join(scene_path, 'scene_camera.json')
    with open(camera_json_path, 'r') as f:
        data = json.load(f)
    k_list = data[str(image_id)]['cam_K']
    return np.array(k_list, dtype=np.float32).reshape((3, 3))

#endregion

# Debug placeholder
from types import SimpleNamespace
args = SimpleNamespace(
    dataset="lmo",
    plot=False,
    refine=False,
    k=15
)

def parse_args():
    parser = argparse.ArgumentParser(
        description="Testing script for top-k evaluation on BOP datasets."
    )
    parser.add_argument(
        "--dataset", type=str, required=True,
        help="Dataset name (e.g., itodd, tless, ycbv)."
    )

    parser.add_argument(
        "--plot", dest="plot", action="store_true",
        help="Plot intermediate results (only for debug)."
    )
    parser.add_argument(
        "--no-refine", dest="refine", action="store_false",
        help="Skip ICP refinement"
    )
    parser.add_argument(
        "--k", type=int, default=15,
        help="Pose candidates after sparse filtering"
    )

    return parser.parse_args()

if __name__ == "__main__":
    try:
        args = parse_args()
    except:
        pass

    print("Warming up models...")
    run_warm_up_silent()
    print("Warm-up complete.")

    dataset = args.dataset
    model3D_folder = f"datasets/{dataset}/models_eval"

    # --- Load camera intrinsics ---
    K, depth_scale, width, height = load_camera_parameters(f"datasets/{dataset}/camera.json")
    if dataset == "tless": #Why scaled K is given? idk
        scale_x = 720 / width 
        scale_y = 540 / height
        K[0, 2] *= scale_x  # cx
        K[1, 2] *= scale_y  # cy
        width, height = 720, 540
    intr = intrinsics_from_K(K, width, height)
    K_render =K.copy()
    
    scale= 0.001
    # --- Load model info ---
    with open(os.path.join(model3D_folder, "models_info.json")) as f:
        model_data = json.load(f)
        obj_ids = sorted(int(obj_id) for obj_id in model_data.keys())

    # --- Load Precomputed embeddigs and hash tables ---
    object_data = {}
    

    for class_id in tqdm(obj_ids, desc="Loading Data"):

        # --- Dino embeddings ---
        emb_path = os.path.join(model3D_folder, f'embed_{class_id:06d}.pt')
        emb = torch.load(emb_path, map_location="cpu", weights_only=True)
        entry = {
            "p": emb["p"],
            "m": emb["m"],
            "T": emb["T"],
            "pts": emb["pts"],
            "pose_dist": emb["pose_dist"],
            "pca": emb["pca"],
        }

        object_data[class_id] = entry

    # Dino Parameters
    dino_model = load_dino(emb["dino_path"])
    patch_size = dino_model.config.patch_size
    layer_index = emb["layer_idx"]

    if "v2" in emb["dino_path"]:
        im_size = 420
    else:
        im_size = 480
    K_render[:2,2] = (im_size // 2, im_size // 2)
    renderer = OffscreenRenderer(K_render, im_size, im_size)
    
    test_folder = f"datasets/{dataset}/test"
    if dataset in ("tless", "hb"):
        test_folder = f"datasets/{dataset}/test_primesense"
    with open(f"datasets/{dataset}/test_targets_bop19.json") as f:
        test_tgts = json.load(f)
    
    rgb_ext, depth_ext = detect_extension(test_folder, test_tgts)
    tgt_index = build_target_index(test_tgts)

    # --- Testing Scene loop ---
    results = []
    times = []
    for entry in tqdm(test_tgts, desc=f"{dataset} Testing"):

        scene_id, image_id, obj_id = entry["scene_id"], entry["im_id"], entry["obj_id"]
        scene_path = os.path.join(test_folder, f"{scene_id:06d}")

        # Load object in renderer
        obj_path = os.path.join(model3D_folder, f"obj_{obj_id:06d}.ply")
        diameter = model_data[str(class_id)]["diameter"] * scale
        mesh_data = renderer.load_object(obj_path, scale=scale)
         
        # Load RGB/Depth
        img = cv2.imread(os.path.join(scene_path, "rgb", f"{image_id:06d}{rgb_ext}"))
        depth = cv2.imread(os.path.join(scene_path, "depth", f"{image_id:06d}{depth_ext}"), cv2.IMREAD_UNCHANGED)
        depth = depth.astype(np.float32) * depth_scale

        # Load all masks for that obj_id
        masks = get_masks_for_target(scene_path, image_id, obj_id, tgt_index)
        if args.dataset == "tless":
            masks = get_masks_for_target_tless(scene_path, image_id, obj_id)
        
        for i in range(len(masks)):
            #Get T-less scene K
            if args.dataset == "tless":
                K = load_K_tless(scene_path, image_id)
                intr = intrinsics_from_K(K, width, height)
                K_render =K.copy()
                K_render[:2,2] = (im_size // 2, im_size // 2)
                renderer = OffscreenRenderer(K_render, im_size, im_size)
            start_time = time.time()
            if args.plot: #Refresh renderer (Open3D interferes opengl)
                renderer = OffscreenRenderer(K_render, im_size, im_size)
                renderer.load_object(obj_path, scale=scale)
            mask = masks[i]
            
            bbox = get_bbox(mask)
            masked_depth = cv2.bitwise_and(depth, depth, mask=mask)
            pcd_real  = pointcloud_from_depth(masked_depth, intr, scale=scale)
            if len(pcd_real.points) < 10:
                tqdm.write(f"⚠️ Warning: Pointcloud size < 20 points on img {image_id}. Skipping...")
                continue

            # Compute t_init
            if bbox is None:
                tqdm.write(f"⚠️ Warning: empty bbox on img {image_id}. Skipping...")
                continue

            elif all(v == -1 for v in bbox):
                tqdm.write(f"⚠️ Warning: empty bbox on img {image_id}. Skipping...")
                continue  # Skip invalid bbox


            pca_comp, pca_mean = object_data[obj_id]['pca']
            
            # Crop and Resize ROI -> Img 420px (30 patches 16x16)
            img_crop, mask_crop, depth_crop, res_utils= resize_obj(img, mask, depth, bbox, K_render, im_size=im_size)

            #Get dino patch level features from the crop ROI
            p1, m1 = get_patch_features(dino_model, img_crop, mask_crop, image_size=im_size,
                                        pca_components=pca_comp, pca_mean=pca_mean, layer_index=layer_index)
            # Use Dense correspondence to find the top-k most similar templates
            '''topk_idx = dense_filtering(object_data[obj_id], p1, m1, k=20)
            if len(topk_idx) == 0:
                tqdm.write(f"⚠️ Warning: small mask on img {image_id}. Skipping...")
                continue
            if args.plot:
                plot_k(img_crop, renderer, object_data[obj_id], topk_idx)'''
            topk_idx = np.arange(len(object_data[obj_id]['p']))
            #Backproject the centers 3d pointcloud of the scene
            pts1 = backproject_centers_to_pcd(depth_crop, mask_crop, res_utils["K_scaled"], patch_size)

            # Find Correspondences scene-topk templates and choose the template with highest number
            topk_corr = sparse_filtering(object_data[obj_id], topk_idx, pts1, p1, device="cuda", sim_thres=0.3, k=args.k)
            best_T, error, depth_median, pcd_scene = ransac_filtering_error(img, topk_corr, masked_depth, K, res_utils, diameter, mask, mesh_data[0], scale=0.001, n_iter=500)
                
            #Failsafe for RANSAC -> best template pose
            best_T = failsafe_pose(best_T, object_data[obj_id]["T"][topk_idx[0]], bbox, K, error, depth_median)

            if args.plot:
                renderer = OffscreenRenderer(K, width, height)
                mesh_data = renderer.load_object(obj_path, scale=scale)
                rgb_pred = composite_renderings_on_img(img, best_T, renderer)
                cv2.imshow(f'Ransac pred w error={error}', rgb_pred)
                cv2.waitKey(0)
                cv2.destroyAllWindows()
            # ICP Alignment
            T_refined = best_T.copy()
            fitness = -1.0

            if args.refine:
                renderer_ref = OffscreenRenderer(K, width, height)
                renderer_ref.load_object(obj_path, scale=scale)

                T_refined, fitness = icp_refine_from_zbuffer(renderer_ref, intr, pcd_scene, best_T, diameter, plot=args.plot)

            R_refined, t_refined = T_refined[:3,:3], T_refined[:3, 3]

            ob_time = time.time()-start_time
            results.append({
                    "scene_id": scene_id,
                    "im_id": image_id,
                    "obj_id": obj_id,
                    "score": fitness,
                    "R": R_refined,
                    "t": t_refined,
                    "time": -1
                    })
            existing = next(
                (t for t in times if int(t["scene_id"]) == int(scene_id) and int(t["im_id"]) == int(image_id)),
                None
            )

            if existing:
                # image already seen → accumulate
                existing["time"] += ob_time
            else:
                # first time seeing this image
                times.append({
                    "scene_id": int(scene_id),
                    "im_id": int(image_id),
                    "time": ob_time
                })    

    for r in results:
        for t in times:
            if int(r["scene_id"]) == int(t["scene_id"]) and int(r["im_id"]) == int(t["im_id"]):
                r["time"] = t["time"]
                break
    ref = "ref" if args.refine else ""
    lay_idx = "last" if layer_index is None else str(layer_index)
    pca = f"PCA{pca_comp.shape[0]}" if isinstance(pca_comp, torch.Tensor) else ""
    if emb["dino_path"] == "facebook/dinov3-vitb16-pretrain-lvd1689m":
        dino = "v3b"
    elif emb["dino_path"] == "facebook/dinov2-small":
        dino = "v2s"
    elif emb["dino_path"] == "facebook/dinov2-base":
        dino = "v2b"
    else:
        dino = "v3s"
    
    a_d = emb["alpha_delta"] 
    save_path = f'results/gtDINO{dino}{pca}L{lay_idx}A{a_d[0]}D{a_d[1]}{ref}_{dataset}-test.csv'
    save_results_to_csv(save_path=save_path, results=results, append=False)
    renderer.cleanup()
    print(f"Testing complete. Results saved to: {save_path}")

