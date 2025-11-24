from test_dino import *
from test_ppf import *
from core.utils import fuse_corresp
from core.pcd_registration import icp_refine_from_zbuffer, pointcloud_from_depth
import matplotlib.pyplot as plt
import io
from contextlib import redirect_stdout

def timed_section(name, prev_time):
    now = time()
    print(f"{name:<30} {now - prev_time:>8.4f}s")
    return now

def plot_k(img, renderer, topk_candi):
    topk = topk_candi["T"][0:5]
    fig, axes = plt.subplots(1, len(topk) + 1, figsize=(4*(len(topk)+1), 4))

    # --- Ground truth rendering ---
    axes[0].imshow(img)
    axes[0].set_title("Ground Truth")
    axes[0].axis("off")

    idx=0
    for T_init in topk:
        T_init = T_init.cpu().numpy()
        # Render the candidate
        pred_img = renderer.render(T_init[:3, :3], T_init[:3, 3], depth=False)
        axes[idx+1].imshow(pred_img)
        axes[idx+1].set_title(f"Top-{idx+1}")
        axes[idx+1].axis("off")
        idx+=1

    plt.tight_layout()
    plt.show()

def main(vis=False):
    dataset = 'lmo'
    model3D_folder = f"datasets/{dataset}/models_eval"

    with open(os.path.join(model3D_folder, "models_info.json")) as f:
        model_data = json.load(f)

    K, depth_scale, width, height = load_camera_parameters(f"datasets/{dataset}/camera.json")
    intr = intrinsics_from_K(K, width, height)
    renderer = OffscreenRenderer(K, width, height)
    dino_model = load_dinov3()
    patch_size = dino_model.config.patch_size
    scale= 0.001
    class_id = 8
    obj_path = f'datasets/{dataset}/models_eval/obj_{class_id:06d}.ply'
    diameter = model_data[str(class_id)]["diameter"] * scale
    mesh_data = renderer.load_object(obj_path, scale=scale)

    # Load Image
    scene_path = f"datasets/{dataset}/test/000002/"
    with open(f'{scene_path}scene_gt.json') as f:
        pose_data = json.load(f)
        R_gt = np.array(pose_data['3'][3]['cam_R_m2c']).reshape(3, 3) 
        t_gt = np.array(pose_data['3'][3]['cam_t_m2c'])
    
    img = cv2.imread(os.path.join(scene_path, "rgb/000003.png"))
    depth = cv2.imread(os.path.join(scene_path, "depth/000003.png"), cv2.IMREAD_UNCHANGED)
    depth = depth.astype(np.float32) * depth_scale
    mask = cv2.imread(os.path.join(scene_path, "mask_visib/000003_000003.png"), cv2.IMREAD_UNCHANGED)
    bbox = get_bbox(mask)
    masked_depth = cv2.bitwise_and(depth, depth, mask=mask)
    pcd_scene  = pointcloud_from_depth(masked_depth, intr, scale=scale)

    # Load embeddings and PPF table
    emb_path = os.path.join(model3D_folder, f'embed_{class_id:06d}.pt')
    embeddings = torch.load(emb_path, map_location="cpu", weights_only=True)
    pca_comp, pca_mean = embeddings["pca"]
    layer_index=embeddings["layer"]

    ppf_path = os.path.join(model3D_folder, f"ppf_hash_{class_id:06d}.npz")
    hash_keys, hash_values, pts_model, meta = load_ppf_npz(ppf_path)

    #Dino stream
    img_crop, mask_crop, depth_crop, scale_factor, scaled_K, crop_0 = resize_obj(img, mask, depth, bbox, K)
    _, _, _ = get_patch_features(dino_model, img_crop, mask_crop, image_size=480, pca_components=pca_comp, pca_mean=pca_mean, layer_index=layer_index)
    start = time()
    t = start
    img_crop, mask_crop, depth_crop, scale_factor, scaled_K, crop_0 = resize_obj(img, mask, depth, bbox, K)
    t = timed_section("resize_obj (dino)", t)
    p1, m1, dim = get_patch_features(dino_model, img_crop, mask_crop, image_size=480, pca_components=pca_comp, pca_mean=pca_mean, layer_index=layer_index)
    t = timed_section("get_patch_features (dino)", t)

    topk_idx = get_topk_templates(embeddings['p2'], embeddings['m2'], 
                                    embeddings['T'], p1, m1, dim, k=20, batch_size=512)
    t = timed_section("topk_templates (dino)", t)

    topk_candi = {
        "T": embeddings["T"][topk_idx],  # tensor indexing works directly
        "pts": [embeddings["pts"][i] for i in topk_idx],
        "pt_feats": [embeddings["pt_feats"][i] for i in topk_idx]
    }

    pts1, feats1 = backproject_dino_features_to_pcd(p1.cpu().numpy(), depth_crop, mask_crop, scaled_K, patch_size)
    corr_crop_dino, corr_temp_dino, temp_idx, conf = find_correspondences(topk_candi, pts1, feats1, device="cuda", sim_thres=0.3)
    corr_scene_dino = backproject_pts(corr_crop_dino, depth, K, scaled_K, crop_0, scale_factor, scale)
    corr_model_dino = transform_points_inverse(corr_temp_dino, topk_candi["T"][temp_idx].cpu().numpy(), scale)
    t = timed_section("find correspondences (dino)", t)
    t_dino = time() - start
    if vis:
        plot_k(img, renderer, topk_candi)
    #PPF stream
    _,_,_= get_ppf_correspondences(pcd_scene, pts_model, hash_keys, hash_values, meta, stride=10000)
    start2 = time()
    t2 = start2
    corr_model_ppf, corr_scene_ppf, votes_ppf= get_ppf_correspondences(pcd_scene, pts_model, hash_keys, hash_values, meta, stride=20)
    
    t2 = timed_section("get_ppf_correspondences (ppf)", t2)

    #Fusion
    
    corr_scene_fused, corr_model_fused, conf_fused, r_dino, r_ppf = fuse_corresp(diameter, corr_model_dino, corr_scene_dino, conf, corr_model_ppf, corr_scene_ppf, votes_ppf)
    t2 = timed_section("fusion", t2)
    
    #RANSAC 3D-3D
    T, best_inliers, inlier_ratio = ransac_pose_estimation(corr_model_fused.astype(np.float32), corr_scene_fused.astype(np.float32), diameter, conf_fused)
    start3 = time()
    t3 = start3
    T, best_inliers, inlier_ratio = ransac_pose_estimation(corr_model_fused.astype(np.float32), corr_scene_fused.astype(np.float32), diameter, conf_fused)
    t3 = timed_section("RANSAC", t3)

    #ICP refinement
    
    _, _ = icp_refine_from_zbuffer(renderer, intr, pcd_scene, T, diameter, plot=vis)
    start4 = time()
    t4 = start4
    T_refined, chamfer = icp_refine_from_zbuffer(renderer, intr, pcd_scene, T, diameter, plot=False)
    t4 = timed_section("ICP refinement", t4)

    print("-" * 45)
    total_t = t - start + t2 - start2 + t3 - start3 + t4 - start4
    print(f"{'Dino Total':<30} {t_dino:>8.4f}s")
    print(f"{'Total':<30} {total_t:>8.4f}s")

    if vis:
        renderer = OffscreenRenderer(K, width, height)
        mesh_data = renderer.load_object(obj_path, scale=scale)
        rgb_pred, depth = renderer.render(T[:3,:3], T[:3,3])
        rgb_ref, depth = renderer.render(T_refined[:3,:3], T_refined[:3,3])

        cv2.imshow('gt', img)
        cv2.imshow('fusion pred', rgb_pred)
        cv2.imshow('icp pred', rgb_ref)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

def run_warm_up_silent():
    f = io.StringIO()
    with redirect_stdout(f):
        main()

if __name__ == "__main__":

    # Careful! Precomputation Required from Onboarding script!
    # Numba & Torch Warm-Up functions run to measure proper times

    main(vis=True)
