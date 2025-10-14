import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
import json
import time
import numpy as np
import cv2
from core.rendering import OffscreenRenderer, render_candidates
from core.dino import load_dinov3, precompute_embeddings
from core.utils import get_lm_K, save_ppf_npz
from core.pcd_registration import precompute_ppf_hashtable

if __name__ == "__main__":
    model3D_folder = 'datasets/lmo/models'
    with open(os.path.join(model3D_folder, "models_info.json")) as f:
        model_data = json.load(f)
    im_size = (640, 480)
    K = get_lm_K()
    renderer = OffscreenRenderer(K, im_size[0], im_size[1])
    dino_model = load_dinov3()
    obj_ids = [1, 5, 6, 8, 9, 10, 11, 12]

    for class_id in obj_ids:
        obj_path = os.path.join(model3D_folder, f"obj_{class_id:06d}.ply")
        diameter = model_data[str(class_id)]['diameter'] * 0.001
          
        mesh_data = renderer.load_object(obj_path, scale=0.001)

        images, depths, rotations = render_candidates(renderer, class_id, mesh_data, K, angle=30, roll=45, im_size=im_size, resize = 1)
        embeddings = precompute_embeddings(class_id, dino_model, images, rotations)
        
        hash_table, points, normals, meta = precompute_ppf_hashtable(obj_path, diameter, voxel_size=0.005, angle_step_rad=np.deg2rad(25.0), max_points=500)
        
        start = time.time()
        # Save descriptors
        save_ppf_npz(os.path.join(model3D_folder, f"ppf_hash_{class_id:06d}.npz"), hash_table, points, normals, meta)

        # Save embeddings
        torch.save(embeddings, os.path.join(model3D_folder, f"embed_{class_id:06d}.pt"))

        print('Saving took ', time.time() - start, 's')
