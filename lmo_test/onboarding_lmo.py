import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
import time
from core.rendering import OffscreenRenderer
from core.dino import load_dinov3, precompute_embeddings
from core.utils import get_lm_K

if __name__ == "__main__":
    model3D_folder = 'datasets/lmo/models_eval'
    im_size = (640, 480)
    K = get_lm_K()
    renderer = OffscreenRenderer(K, im_size[0], im_size[1])
    dino_model = load_dinov3()
    obj_ids = [1, 5, 6, 8, 9, 10, 11, 12]

    for class_id in obj_ids:
        obj_path = os.path.join(model3D_folder, f"obj_{class_id:06d}.ply")
          
        mesh_data = renderer.load_object(obj_path, scale=0.001)
        embeddings = precompute_embeddings(renderer, class_id, mesh_data, K, dino_model, angle=30, roll=45, im_size=im_size, resize = 0.75)

        start = time.time()
        save_path = os.path.join(model3D_folder, f"embed_{class_id:06d}.pt")
        torch.save(embeddings, save_path)
        print('Saving took ', time.time() - start, 's')
