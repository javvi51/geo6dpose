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

from core.rendering import OffscreenRenderer
from core.utils import get_itodd_K, compute_t_init, save_results_to_csv
from core.dino import load_dinov3, embed_real_img_close_view, get_topk_poses_dense
from core.icp_refiner import icp_refine_from_zbuffer

#region Helper Functions
def load_lm_obj(renderer, class_id, model3D_folder):
    model_path = os.path.join(model3D_folder, "models_info.json")

    with open(model_path) as f:
        model_data = json.load(f)
        diameter = model_data[str(class_id)]['diameter']

    obj_path = os.path.join(model3D_folder, f"obj_{class_id:06d}.ply")
    mesh_data = renderer.load_object(obj_path, scale=0.001)

    return mesh_data, diameter

def get_obj(scene_gt, image_id):
    """Return a list of obj_ids present in a given image_id from scene_gt."""
    return [r["obj_id"] for r in scene_gt if r["im_id"] == image_id][0]
    
def get_masks(test_folder, image_id):
    mask_folder = os.path.join(test_folder, "mask_visib")
    pattern = os.path.join(mask_folder, f"{image_id:06d}_*.png")

    mask_paths = sorted(glob.glob(pattern))
    return [cv2.imread(p, cv2.IMREAD_GRAYSCALE) for p in mask_paths]

def get_bboxes(masks):
    all_bboxes = []
    for mask in masks:
        if mask.dtype != np.uint8:
            mask = mask.astype(np.uint8)

        # Find contours
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        bboxes = []
        for cnt in contours:
            if cv2.contourArea(cnt) > 0:
                x, y, w, h = cv2.boundingRect(cnt)
                bboxes.append([x, y, w, h])

        all_bboxes.append(bboxes[0])

    return all_bboxes

#endregion

if __name__ == "__main__":
    #Tryout Embeddings with a real image and a rendered image
    model3D_folder = "datasets/itodd/models_eval"

    dino_model = load_dinov3()

    test_folder = "datasets/itodd/test/000001"
    with open("datasets/itodd/test_targets_bop19.json") as f:
        scene_gt = json.load(f)
    
    results = []

    # (Offline) Load Precomputed embeddigs of renderings from many poses
    obj_ids = list(range(1,29))
    embeddings = {}

    #If loading to cuda, 16gb VRAM can load up to 6 objs, else load to cpu and load to gpu later
    for class_id in tqdm(obj_ids, desc='Loading Embeddings'):
        emb = torch.load(os.path.join(model3D_folder, f'embed_{class_id:06d}.pt'), map_location="cpu", weights_only=True)
        embeddings[class_id] = {'p2': emb["p2"], 'm2': emb["m2"], 'R': emb["R"]}

    # (Online) Pose prediction per object in each image
    for rgb in tqdm(sorted(os.listdir(os.path.join(test_folder, "gray"))), desc=f"ITODD Testing"):
            
        img = cv2.imread(os.path.join(test_folder, "gray", rgb))
        depth = cv2.imread(os.path.join(test_folder, "depth", rgb), cv2.IMREAD_UNCHANGED)

        image_id = int(rgb.split(".")[0])
        K = get_itodd_K(image_id=image_id)
        renderer = OffscreenRenderer(K, 1280, 960)
        obj = get_obj(scene_gt, image_id)
        masks = get_masks(test_folder, image_id)
        bboxes = get_bboxes(masks)

        for i in range(len(masks)):

            #renderer = OffscreenRenderer(K, 1280, 960)
            mesh_data, diameter = load_lm_obj(renderer, obj, model3D_folder)
            mask = masks[i]

            # Compute t_init
            bbox = np.array(bboxes[i])
            bbox[bbox < 0] = 0 # Correct outliers if any

            bbox_center = (int(bbox[0] + bbox[2]/ 2), int(bbox[1] + bbox[3]/ 2))
            t_init = compute_t_init(depth, bbox_center, diameter, K)
            if all(v == 0 for v in t_init):
                tqdm.write(f"⚠️ Warning: invalid depth=0 region on img {rgb}, mask {i}. Skipping...")
                continue  # Skip invalid depth region

            # Embedding of the image close view
            p1, m1, dim = embed_real_img_close_view(img, mask, bbox, dino_model)

            # Find top-k similar embeddings
            topk_candidates = get_topk_poses_dense(embeddings[obj]['p2'].to("cuda"), embeddings[obj]['m2'].to("cuda"), embeddings[obj]['R'], p1, m1, dim, k=10)

            # ICP Alignment
            '''masked_img = cv2.bitwise_and(img, img, mask=mask)
            cv2.imshow('masked rgb', masked_img)
            cv2.waitKey(0)
            cv2.destroyAllWindows()'''
            T_refined, fitness = icp_refine_from_zbuffer(renderer, K, mask, depth, topk_candidates, t_init, plot=False)
            if T_refined is not False: #Skip empty pcds
                R_refined, t_refined = T_refined[:3,:3], T_refined[:3, 3]
                results.append({
                        "scene_id": "000002",
                        "im_id": f'{image_id:06d}',
                        "obj_id": obj,
                        "score": fitness,
                        "R": R_refined,
                        "t": t_refined,
                        "time": -1
                        })
            else:
                tqdm.write(f"⚠️ Warning: Pointcloud size < 10 points on img {rgb}, mask {i}. Skipping...")
            
    save_results_to_csv(save_path='results/bl_itodd-test.csv', results=results)

    renderer.cleanup()


