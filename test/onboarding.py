import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# Debug placeholder
from types import SimpleNamespace
args = SimpleNamespace(dataset="hb", dino_model="facebook/dinov2-base", 
                       pca=256, layer_index=9, alpha=25, delta=60)

import os
import argparse
import torch
import json
from tqdm import tqdm

from core.rendering import OffscreenRenderer, render_candidates
from core.dino import load_dino, precompute_embeddings, train_PCA, gather_data
from core.utils import load_camera_parameters

def parse_args():
    parser = argparse.ArgumentParser(
        description="Precompute DINO embeddings and/or PPF hash tables for BOP-style datasets."
    )
    parser.add_argument(
        "--dataset", type=str, required=True,
        help="Dataset name (e.g., itodd, tless, ycbv)."
    )
    # Default True → optional --no_dino flag to disable
    parser.add_argument(
        "--dino_model", type=str, required=True,
        help="Dino model from Hugg.Face collection"
    )
    # PCA dimensionality
    parser.add_argument(
        "--pca", type=int, default=None,
        help="Number of PCA components to retain (default: None)."
    )

    # Layer index
    parser.add_argument(
        "--layer_index", type=int, default=None,
        help="DINO layer index to extract features from (default: None)."
    )

    parser.add_argument(
        "--alpha", type=int, default=20,
        help="Angular distance between templates (degrees)."
    )
    parser.add_argument(
        "--delta", type=int, default=60,
        help="In-plane rotation distance (degrees)."
    )

    return parser.parse_args()

if __name__ == "__main__":
    try:
        args = parse_args()
    except:
        pass

    dataset = args.dataset
    model3D_folder = f"datasets/{dataset}/models_eval"

    # --- Load model info ---
    with open(os.path.join(model3D_folder, "models_info.json")) as f:
        model_data = json.load(f)
        obj_ids = sorted(int(obj_id) for obj_id in model_data.keys())
    scale = 0.001
    # --- Load camera intrinsics ---
    K, _, width, height = load_camera_parameters(f"datasets/{dataset}/camera.json")

    # --- Initialize renderer only if needed ---

    K_render =K.copy()
    if "v2" in args.dino_model:
        im_size = 420
    else:
        im_size = 480

    K_render[:2,2] = (im_size // 2, im_size // 2)
    renderer = OffscreenRenderer(K_render, im_size, im_size)
    dino_model = load_dino(args.dino_model)
    patch_size = dino_model.config.patch_size

    print(f"\nProcessing {len(obj_ids)} objects from dataset '{dataset}'...\n")

    # --- Main loop with tqdm progress bar ---
    pbar = tqdm(obj_ids, desc="Objects", ncols=100)
    for class_id in pbar:
        obj_path = os.path.join(model3D_folder, f"obj_{class_id:06d}.ply")
        diameter = model_data[str(class_id)]["diameter"] * scale

        # --- DINO embeddings (requires rendering) ---

        pbar.set_description(f"[{class_id:06d}] Rendering")
        mesh_data = renderer.load_object(obj_path, scale=scale)
        views, pose_dist = render_candidates(renderer, mesh_data, K, angle=args.alpha, roll=args.delta)

        pbar.set_description(f"[{class_id:06d}] PCA Training")
        if args.pca:
            pca = train_PCA(dino_model, views, args.pca, layer_index=args.layer_index)
        else:
            pca=(None, None)
        pbar.set_description(f"[{class_id:06d}] Computing DINO embeddings")
        embeddings = precompute_embeddings(dino_model, views, pca[0], pca[1], args.layer_index, im_size=im_size)

        pbar.set_description(f"[{class_id:06d}] Saving DINO embeddings")
        dino_data = gather_data(views, pose_dist, pca, embeddings, args.layer_index, args.dino_model, K_render, patch_size, args.alpha, args.delta)
        torch.save(dino_data, os.path.join(model3D_folder, f"embed_{class_id:06d}.pt"))

    # --- Cleanup ---
    if renderer:
        renderer.cleanup()

    print("\n✅ All objects processed successfully.")
