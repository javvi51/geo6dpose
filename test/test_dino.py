#Debugging
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import json
import numpy as np
import cv2
import torch

from core.dino import load_dino, train_PCA, precompute_embeddings, dense_filtering, get_patch_features
from core.dino import backproject_centers_to_pcd, sparse_filtering, resize_obj, gather_data
from core.pcd_registration import visualize_correspondences, ransac_filtering_error
from core.rendering import OffscreenRenderer, render_candidates, composite_renderings_on_img
from core.utils import load_camera_parameters, get_bbox

import matplotlib.pyplot as plt
import time
from sklearn.decomposition import PCA

def dino_pca_viz(dino_model, image, mask):
    """
    Learn PCA on masked region only, but visualize PCA on the full image (background included).
    """

    # 1) Extract patch features + mask
    feats, mask_p = get_patch_features(dino_model, image, mask)  # (C, Hp, Wp), (1, Hp, Wp)
    if mask_p.ndim == 3:
        mask_p = mask_p.squeeze(0)  # (Hp, Wp)

    C, Hp, Wp = feats.shape
    N = Hp * Wp

    # 2) Flatten
    feats_flat = feats.reshape(C, N).T                # (N, 384)
    mask_flat  = mask_p.reshape(N) > 0.5              # (N,)

    if mask_flat.sum() == 0:
        raise ValueError("Mask has no foreground pixels!")

    # 3) Fit PCA ONLY on masked region
    pca = PCA(n_components=3)
    pca.fit(feats_flat[mask_flat].cpu().numpy())

    # 4) Apply PCA to ALL patches (including background!)
    rgb_all = pca.transform(feats_flat.cpu().numpy())  # (N, 3)

    # 5) Normalize 0–1
    rgb_all -= rgb_all.min(axis=0, keepdims=True)
    rgb_all /= (rgb_all.max(axis=0, keepdims=True) + 1e-6)

    # 6) Reshape to patch map
    pca_map = rgb_all.reshape(Hp, Wp, 3)

    # 7) Resize to original image size
    H, W = image.shape[:2]
    pca_big = cv2.resize(pca_map, (W, H), interpolation=cv2.INTER_NEAREST)

    return pca_big  # float32 in range [0,1]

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
    axes[0].imshow(img[..., ::-1])
    axes[0].set_title("Input Crop")
    axes[0].axis("off")

    # --- Render top-k templates ---
    for i, idx in enumerate(topk_idx[:k]):
        T_init = embeddings["T"][idx]
        if torch.is_tensor(T_init):
            T_init = T_init.cpu().numpy()

        pred_img = renderer.render(T_init[:3, :3], T_init[:3, 3], depth=False)
        axes[i + 1].imshow(pred_img)
        axes[i + 1].set_title(f"Top-{i + 1}")
        axes[i + 1].axis("off")

    plt.tight_layout()
    plt.show()

def main(vis=False):
    #1- Load Image sample and GT mask from dataset and CAD model
    dataset = 'lmo'
    model3D_folder = f"datasets/{dataset}/models_eval"

    with open(os.path.join(model3D_folder, "models_info.json")) as f:
        model_data = json.load(f)

    K, depth_scale, width, height = load_camera_parameters(f"datasets/{dataset}/camera.json")
    
    scale= 0.001
    class_id = 6
    obj_path = os.path.join(model3D_folder, f"obj_{class_id:06d}.ply")
    diameter = model_data[str(class_id)]["diameter"] * scale
    
    scene_path = f"datasets/{dataset}/test/000002/"
    with open(f'{scene_path}scene_gt.json') as f:
        pose_data = json.load(f)
        R_gt = np.array(pose_data['3'][2]['cam_R_m2c']).reshape(3, 3) 
        t_gt = np.array(pose_data['3'][2]['cam_t_m2c'])
    
    img = cv2.imread(os.path.join(scene_path, "rgb/000003.png"))
    depth = cv2.imread(os.path.join(scene_path, "depth/000003.png"), cv2.IMREAD_UNCHANGED)
    depth = depth.astype(np.float32) * depth_scale
    mask = cv2.imread(os.path.join(scene_path, "mask_visib/000003_000002.png"), cv2.IMREAD_UNCHANGED)
    bbox = get_bbox(mask)
    masked_depth = cv2.bitwise_and(depth, depth, mask=mask)

    #2- Onboarding
    onboarding = False
    if onboarding:
        im_size=480
        K_render =K.copy()
        K_render[:2,2] = (im_size // 2, im_size // 2)
        renderer = OffscreenRenderer(K_render, im_size, im_size)
        layer_index = None
        dino_path ="facebook/dinov3-vits16-pretrain-lvd1689m"
        dino_model = load_dino(dino_path)
        mesh_data = renderer.load_object(obj_path, scale=scale)
        views, pose_dist = render_candidates(renderer, mesh_data, K, angle=30, roll=45)
        pca = train_PCA(dino_model, views, 128, layer_index=layer_index)

        embeddings = precompute_embeddings(dino_model, views, pca[0], pca[1], layer_index)
        dino_data = gather_data(views, pose_dist, pca, embeddings, layer_index, dino_path, K_render, dino_model.config.patch_size)
        torch.save(dino_data, f"test_{class_id:06d}.pt")
        emb_path = f"test_{class_id:06d}.pt"
    else:
        emb_path = os.path.join(model3D_folder, f'embed_{class_id:06d}.pt')
    warm_up_path = 'test_000006.pt'
    embeddings = torch.load(warm_up_path, map_location="cpu", weights_only=True)

    K_render =K.copy()
    dino_model = load_dino(embeddings["dino_path"])
    patch_size = dino_model.config.patch_size
    if "v2" in embeddings["dino_path"]:
        im_size = 420
    else:
        im_size = 480
    K_render[:2,2] = (im_size // 2, im_size // 2)
    renderer = OffscreenRenderer(K_render, im_size, im_size)
    mesh_data =renderer.load_object(obj_path, scale=scale)

    pca_comp, pca_mean = embeddings["pca"]
    layer_index=embeddings["layer_idx"]
    
    #3- Crop and Resize ROI -> Img 480px (30 patches 16x16)
    img_crop, mask_crop, depth_crop, res_utils= resize_obj(img, mask, depth, bbox, K_render, im_size=im_size)
    
    #4- Get dino patch level features from the crop ROI
    p1, m1= get_patch_features(dino_model, img_crop, mask_crop, pca_components=pca_comp, pca_mean=pca_mean, layer_index=layer_index, image_size=im_size)
    if vis:
        pca_image = dino_pca_viz(dino_model, img_crop, mask_crop)
        cv2.imwrite("paper_images/scene_dino.png", (pca_image * 255).astype(np.uint8))
        cv2.imshow("Ransac", pca_image)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    
    start = time.time()
    p1, m1 = get_patch_features(dino_model, img_crop, mask_crop, pca_components=pca_comp, pca_mean=pca_mean, 
                                layer_index=layer_index, image_size=im_size)
    #5- Use Dense correspondence to find the top-k most similar templates
    #topk_idx = dense_filtering(embeddings, p1, m1, k=5)
    topk_idx = np.arange(len(embeddings['p']))
    time_d = time.time() - start
    print(f"Get patch features time: {time_d:>8.4f} s")

    if vis:
        plot_k(img_crop, renderer, embeddings, topk_idx)
    start = time.time()
    #6- Backproject the features into a 3d pointcloud of the scene
    pts1 = backproject_centers_to_pcd(depth_crop, mask_crop, res_utils["K_scaled"], patch_size)

    #7- Find Correspondences in scene-topk templates
    topk_corr = sparse_filtering(embeddings, topk_idx, pts1, p1, device="cuda", sim_thres=0.3, k=5)
    time_s = time.time() - start
    print(f"Sparse filtering time: {time_s:>8.4f} s")

    best_T, _,_,_ = ransac_filtering_error(img, topk_corr, masked_depth, K, res_utils, diameter, mask, mesh_data[0], scale=0.001, n_iter=10)
    start = time.time()
    best_T, error,_,_ = ransac_filtering_error(img, topk_corr, masked_depth, K, res_utils, diameter, mask, mesh_data[0],  scale=0.001, n_iter=500)

    time_r = time.time() - start
    print(f"RANSAC time: {time_r:>8.4f} s")
    print(f"Total Dino time: {time_r+time_s+time_d:>8.4f} s")
    print(t_gt - best_T[:3, 3])
    
    if vis:
        renderer = OffscreenRenderer(K, width, height)
        renderer.load_object(obj_path, scale=scale)
        rgb_final = composite_renderings_on_img(img, best_T, renderer)
        cv2.imwrite("paper_images/Figure_final.png", rgb_final)
        cv2.imshow("Ransac", rgb_final)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

def run_warm_up_silent():
    import io
    from contextlib import redirect_stdout
    f = io.StringIO()
    with redirect_stdout(f):
        main()

if __name__ == "__main__":

    # Careful! Precomputation Required from Onboarding script!
    # Numba & Torch Warm-Up functions run to measure proper times

    main(vis=True)
    