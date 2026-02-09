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
import time

from core.rendering import OffscreenRenderer, composite_renderings_on_img
from core.utils import load_camera_parameters, save_results_to_csv, failsafe_pose, detect_extension
from core.dino import load_dino, resize_obj, get_patch_features, dense_filtering
from core.dino import backproject_centers_to_pcd, sparse_filtering
from core.pcd_registration import intrinsics_from_K, icp_refine_from_zbuffer, pointcloud_from_depth, ransac_filtering_error, ransac_filtering

from inference.test_dino import run_warm_up_silent 
from test_gt_prior import plot_k, parse_args
from collections import defaultdict
import random
import hashlib
#region Helper Functions

def decode_coco_rle(size, counts, flat=True):
    """
    Decodes COCO uncompressed RLE to a binary mask.

    Args:
        size (list): [rows, cols]
        counts (list): RLE counts, alternating zeros and ones
        flat (bool): Whether to return a flat array or 2D list

    Returns:
        list: Binary mask as flat or 2D list
    """
    rows, cols = size
    pixel_position = 0

    if flat:
        binary_mask = [0] * (rows * cols)
    else:
        binary_mask = [[0 for _ in range(cols)] for _ in range(rows)]

    i = 0
    while i < len(counts):
        zeros = counts[i]
        ones = counts[i + 1] if i + 1 < len(counts) else 0
        pixel_position += zeros

        while ones > 0:
            row_index = pixel_position % rows
            col_index = (pixel_position - row_index) // rows

            if flat:
                array_index = row_index * cols + col_index
                binary_mask[array_index] = 1
            else:
                binary_mask[row_index][col_index] = 1

            pixel_position += 1
            ones -= 1

        i += 2
    binary_mask = np.array(binary_mask, dtype=np.uint8)*255
    
    return binary_mask

def group_by_obj(cnos_tgts):
    grouped = defaultdict(list)
    for e in cnos_tgts:
        grouped[e["category_id"]].append(e)
    return grouped

def load_K_tless(scene_path, image_id):
    camera_json_path = os.path.join(scene_path, 'scene_camera.json')
    with open(camera_json_path, 'r') as f:
        data = json.load(f)
    k_list = data[str(image_id)]['cam_K']
    return np.array(k_list, dtype=np.float32).reshape((3, 3))

def id_to_color(obj_id):
    """
    Generate a consistent RGB color for a given obj_id.
    Uses a hash so colors are reproducible and well distributed.
    """
    h = hashlib.md5(str(obj_id).encode()).digest()  # 16 bytes
    return (h[0], h[1], h[2])  # take first 3 bytes as RGB

def overlay_masks(image, results, alpha=0.5):
    """
    image: H x W x 3 (uint8 RGB)
    results: list of dicts with 'mask' and 'obj_id'
    alpha: transparency of mask overlay
    """
    def fade_image(image, fade_factor=0.05):
        # fade_factor = 0 = black, 1 = original brightness
        return (image.astype(np.float32) * fade_factor).astype(np.uint8)

    overlay = image.copy()
    faded = fade_image(overlay)

    for item in results:
        mask = item["mask"]
        obj_id = item["obj_id"]

        # ensure boolean 2D mask
        if mask.dtype != bool:
            mask = mask > 0

        # consistent color
        r, g, b = id_to_color(obj_id)
        color = np.array([r, g, b], dtype=np.uint8)

        # assign per-channel (NumPy-friendly)
        faded[mask] = color

    blended = cv2.addWeighted(faded, alpha, image, 1 - alpha, 0)
    return blended

def render_compose(image, results, renderer):
    faded = (image.astype(np.float32) * 0.3).astype(np.uint8)
    output = faded.copy()

    for item in results:
        obj_path = item["obj_path"]
        renderer.load_object(obj_path, scale=scale)
        T = item["T"]
        rgb, depth = renderer.render(T[:3, :3], T[:3, 3])
        rgb_lin = rgb.astype(np.float32) / 255.0
        rgb_corrected = np.power(np.clip(rgb_lin, 0, 1), 1/2.2)
        rgb = (rgb_corrected * 255).astype(np.uint8)

        mask = depth > 0
        output[mask] = rgb[mask]
    return output


#endregion

# Debug placeholder
from types import SimpleNamespace
args = SimpleNamespace(
    dataset="hb",
    plot=False,
    refine=False,
    k=15
)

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
    if dataset == "tless": #T-less K is a LIE, use scene K instead!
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

    with open(f"datasets/{dataset}/cnos-fastsam_{dataset}-post.json") as f:
        cnos_tgts = json.load(f)
    
    # --- Pick random key ---
    pairs = {(d["scene_id"], d["image_id"]) for d in cnos_tgts}
    scene_id, image_id = random.choice(list(pairs))
    #scene_id, image_id = 50, 1756
    print(scene_id, image_id)
    selected_items = [
        d for d in cnos_tgts
        if d["scene_id"] == scene_id and d["image_id"] == image_id
    ]
    
    # --- Testing Scene loop ---
    results = []
    image_times = {}
    last_scene, last_im = None, None
    image_time = None

    obj_groups = group_by_obj(selected_items)

    c = 0
    results = []
    for obj_id, entries in obj_groups.items():
        # Load 3D model
        obj_path = os.path.join(model3D_folder, f"obj_{obj_id:06d}.ply")
        mesh_data = renderer.load_object(obj_path, scale=0.001)
        diameter = model_data[str(obj_id)]["diameter"] * scale
        c += 1

        for entry in entries:
            if args.plot: #Refresh renderer (Open3D interferes opengl)
                renderer = OffscreenRenderer(K_render, im_size, im_size)
                renderer.load_object(obj_path, scale=scale)
            scene_id, image_id= entry["scene_id"], entry["image_id"]
            key = (scene_id, image_id)
            

            # Load RGB/Depth
            scene_path = os.path.join(test_folder, f"{scene_id:06d}")

            img = cv2.imread(os.path.join(scene_path, "rgb", f"{image_id:06d}{rgb_ext}"))
            depth = cv2.imread(os.path.join(scene_path, "depth", f"{image_id:06d}{depth_ext}"), cv2.IMREAD_UNCHANGED)
            depth = depth.astype(np.float32) * depth_scale
            
            bbox = entry["bbox"]
            segmentation = entry["segmentation"]
            mask = decode_coco_rle(segmentation["size"], segmentation["counts"], flat=False)

            #Get T-less scene K
            if args.dataset in ("tless", "itodd"):
                K = load_K_tless(scene_path, image_id)
                intr = intrinsics_from_K(K, width, height)
                K_render =K.copy()
                K_render[:2,2] = (im_size // 2, im_size // 2)
                renderer = OffscreenRenderer(K_render, im_size, im_size)

            masked_depth = cv2.bitwise_and(depth, depth, mask=mask)
            pcd_real  = pointcloud_from_depth(masked_depth, intr, scale=scale)
            
            if len(pcd_real.points) < 10:
                tqdm.write(f"⚠️ Warning: Pointcloud size < 20 points on img {image_id}. Skipping...")
                continue
            
            pca_comp, pca_mean = object_data[obj_id]['pca']
            # Crop and Resize ROI -> Img 420px (30 patches 16x16)
            img_crop, mask_crop, depth_crop, res_utils= resize_obj(img, mask, depth, bbox, K_render, im_size=im_size)

            #Get dino patch level features from the crop ROI
            p1, m1 = get_patch_features(dino_model, img_crop, mask_crop, image_size=im_size,
                                        pca_components=pca_comp, pca_mean=pca_mean, layer_index=layer_index)
       
            topk_idx = np.arange(len(object_data[obj_id]['p']))
            #Backproject the centers 3d pointcloud of the scene
            pts1 = backproject_centers_to_pcd(depth_crop, mask_crop, res_utils["K_scaled"], patch_size)
            if len(pts1) == 0:
                tqdm.write(f"⚠️ Warning: No depth matching mask on img {image_id}. Skipping...")
                continue

            # Find Correspondences scene-topk templates and choose the template with highest number
            topk_corr = sparse_filtering(object_data[obj_id], topk_idx, pts1, p1, device="cuda", sim_thres=0.3, k=args.k)
            best_T, error, depth_median, pcd_scene = ransac_filtering_error(img, topk_corr, masked_depth, K, res_utils, diameter, mask, mesh_data[0], scale=0.001, n_iter=500)  

            #Failsafe for RANSAC -> best template pose
            best_T = failsafe_pose(best_T, topk_corr[0]["T"], bbox, K, error, depth_median)
            
            if args.plot:
                renderer = OffscreenRenderer(K, width, height)
                mesh_data = renderer.load_object(obj_path, scale=scale)
                rgb_pred = composite_renderings_on_img(img, best_T, renderer)
                cv2.imshow(f'Ransac pred w error={error}', rgb_pred)
                cv2.waitKey(0)
                cv2.destroyAllWindows()
            results.append({
                "obj_id": obj_id,
                "obj_path": obj_path,
                "T": best_T,
                "mask": mask,
                "depth_median": depth_median
            })

    # Compose masks
    masked_img = overlay_masks(img[..., ::-1], results, alpha=0.6)
    '''cv2.imshow("Masked Image", masked_img[..., ::-1])
    cv2.waitKey(0)
    cv2.destroyAllWindows()'''
    cv2.imwrite(f"paper_images/qualitative/{dataset}_{scene_id}-{image_id}_masked.png", masked_img[..., ::-1])
    cv2.imwrite(f"paper_images/qualitative/{dataset}_{scene_id}-{image_id}_original.png", img)


    # Order by depth median (increasing)
    results = sorted(results, key=lambda x: x["depth_median"], reverse=True)

    # Render and compose
    renderer = OffscreenRenderer(K, width, height)
    final_img = render_compose(img[..., ::-1], results, renderer)
    #Plot and save images
    '''cv2.imshow("Objects", final_img[..., ::-1])
    cv2.waitKey(0)
    cv2.destroyAllWindows()'''
    cv2.imwrite(f"paper_images/qualitative/{dataset}_{scene_id}-{image_id}_rendered.png", final_img[..., ::-1])

    renderer.cleanup()

