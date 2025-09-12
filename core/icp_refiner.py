import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import open3d as o3d
import numpy as np
import yaml
import cv2
from core.rendering import OffscreenRenderer, composite_renderings_on_img
from scipy.spatial.transform import Rotation

def intrinsics_from_K(K, width, height):
    fx, fy, cx, cy = K[0,0], K[1,1], K[0,2], K[1,2]
    intr = o3d.camera.PinholeCameraIntrinsic()
    intr.set_intrinsics(width, height, fx, fy, cx, cy)
    return intr

def pointcloud_from_depth(depth_img_o3d, intr, stride=1):
    # identity extrinsic: depth is already in the camera frame
    rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
        color=o3d.geometry.Image(np.zeros((intr.height, intr.width, 3), np.uint8)),
        depth=depth_img_o3d,
        depth_scale=1.0,      # meters already
        depth_trunc=1000.0,   # already masked
        convert_rgb_to_intensity=False
    )
    pcd = o3d.geometry.PointCloud.create_from_rgbd_image(rgbd, intr, np.eye(4))
    return pcd

# ---- Normals (needed for point-to-plane) ----
def estimate_normals(pcd, radius, max_nn=30):
    pcd.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=radius, max_nn=max_nn)
    )
    pcd.orient_normals_towards_camera_location(camera_location=np.array([0.0, 0.0, 0.0]))

def refine_icp_multi_scale(pcd_src_cam, pcd_tgt_cam,voxel_sizes=(0.02, 0.01, 0.005),max_iters=(40, 30, 20),robust=True):
    """
    Aligns model (pcd_src_cam) to real depth (pcd_tgt_cam), both already in the camera frame.
    Returns ΔT (4x4) such that: T_refined = ΔT @ T_coarse
    """
    assert len(max_iters) == len(voxel_sizes)
    ΔT = np.eye(4)  # init = identity because both clouds are already in the same frame

    for vs, it in zip(voxel_sizes, max_iters):
        src = pcd_src_cam.voxel_down_sample(vs)
        tgt = pcd_tgt_cam.voxel_down_sample(vs)

        # Clean a bit (optional but helps)
        # tgt, _ = tgt.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)

        # Point-to-plane uses TARGET normals
        estimate_normals(tgt, radius=5.0*vs)

        # Correspondence threshold: a bit wider than 3*voxel
        thr = 5.0 * vs
        if robust:
            loss = o3d.pipelines.registration.TukeyLoss(k=thr)
            est  = o3d.pipelines.registration.TransformationEstimationPointToPlane(loss)
        else:
            est  = o3d.pipelines.registration.TransformationEstimationPointToPlane()

        result = o3d.pipelines.registration.registration_icp(
            src, tgt, thr, ΔT, est,
            o3d.pipelines.registration.ICPConvergenceCriteria(
                max_iteration=it, relative_fitness=1e-6, relative_rmse=1e-6
            )
        )

        # Guardrail: if inlier fitness collapses, don’t apply a wild jump
        if result.fitness < 0.05:  # tune this to your data
            # try a smaller threshold once
            thr2 = 3.0 * vs
            result2 = o3d.pipelines.registration.registration_icp(
                src, tgt, thr2, ΔT, est,
                o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=max(10, it//2))
            )
            if result2.fitness > result.fitness:
                result = result2
        
    if result.fitness < 0.05:
        return ΔT, result.fitness
    
    return result.transformation, result.fitness

def replace_zeros_with_nan(depth_m: np.ndarray) -> np.ndarray:
    """
    Replace all zero values in a depth image with NaN.

    Args:
        depth_m (np.ndarray): Depth image in meters, shape (H, W).

    Returns:
        np.ndarray: Depth image where all 0.0 values are replaced with NaN.
    """
    depth_out = depth_m.astype(np.float32).copy()
    depth_out[depth_out == 0] = np.nan
    return depth_out

def icp_refine_from_zbuffer(renderer, K, mask, real_depth, topk_candidates, t_init, voxel_pyramid=(0.01, 0.005, 0.0025), plot=True):
    
    def plott():
        rgb, z_buffer = renderer.render(T_refined[:3,:3], T_refined[:3,3])
        cv2.imshow('rendered rgb', rgb)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        z_buffer = cv2.bitwise_and(z_buffer, z_buffer, mask=mask)
        z_buffer = replace_zeros_with_nan(z_buffer)
        o3d_z_buffer = o3d.geometry.Image(z_buffer.astype(np.float32))
        pcd_model = pointcloud_from_depth(o3d_z_buffer, intr)
        pcd_real.paint_uniform_color([1, 0, 0])
        pcd_model.paint_uniform_color([0, 1, 0])
        o3d.visualization.draw_geometries([pcd_real, pcd_model], window_name="Two PCDs Overlap")

    intr = intrinsics_from_K(K, real_depth.shape[1], real_depth.shape[0])

    masked_depth = cv2.bitwise_and(real_depth, real_depth, mask=mask)
    masked_depth = replace_zeros_with_nan(masked_depth) / 1000
    o3d_depth = o3d.geometry.Image(masked_depth.astype(np.float32))
    pcd_real  = pointcloud_from_depth(o3d_depth,  intr)
    if len(pcd_real.points) < 10:
        return False, False

    best_fitness = 0.0

    T_init = np.eye(4)
    T_init[:3,:3] = topk_candidates[0]['R']
    T_init[:3, 3] = t_init
    T_refined = T_init.copy()

    for i in range(len(topk_candidates)):
        if best_fitness > 0.9: #Convergence
            if plot:
                plott()

            return T_refined, best_fitness
        R_candi = topk_candidates[i]['R']
        z_buffer = renderer.render(R_candi, t_init, rgb=False)
        z_buffer = cv2.bitwise_and(z_buffer, z_buffer, mask=mask)
        z_buffer = replace_zeros_with_nan(z_buffer)

        o3d_z_buffer = o3d.geometry.Image(z_buffer.astype(np.float32))
        pcd_model = pointcloud_from_depth(o3d_z_buffer, intr)

        T_delta_norm, fitness = refine_icp_multi_scale(pcd_model, pcd_real, voxel_sizes=voxel_pyramid)

        T_delta = T_delta_norm.copy()
        T_delta[:3, 3] *= 1000
        
        if fitness > best_fitness:
            best_fitness = fitness
            T_init[:3,:3] = R_candi
            T_init[:3, 3] = t_init
            T_refined = T_delta @ T_init

    if plot:
        plott()
    return T_refined, best_fitness
    
if __name__ == "__main__":
    # Example usage using Linemod data
    crop_size = (240, 240)
    scene_folder = 'linemod/Linemod_preprocessed/data/04'
    image_id = 137

    model3D_folder = 'linemod/Linemod_preprocessed/models'    

    # Load RGB and depth
    img_path = os.path.join(scene_folder, 'rgb', f"{image_id:04d}.png")
    depth_path = os.path.join(scene_folder, 'depth', f"{image_id:04d}.png")
    mask_path = os.path.join(scene_folder, 'mask', f"{image_id:04d}.png")

    image = cv2.imread(img_path)
    depth = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)

    mask = cv2.imread(mask_path, cv2.IMREAD_UNCHANGED)
    mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
    mask = (mask > 0).astype(np.uint8) * 255

    masked_depth = cv2.bitwise_and(depth, depth, mask=mask)
    composite_img = image.copy()

    pose_gt_path = os.path.join(scene_folder, "gt.yml")
    cam_gt_path = os.path.join(scene_folder, "info.yml")

    with open(pose_gt_path) as f:
        pose_data = yaml.safe_load(f)

    with open(cam_gt_path) as f:
        cam_data = yaml.safe_load(f)

    K = cam_data[image_id]['cam_K']
    K = np.array(K).reshape(3, 3)
    depth_scale = cam_data[image_id]['depth_scale']
    depth = depth.astype(np.float32) * depth_scale
    
    renderer = OffscreenRenderer(K, image.shape[1], image.shape[0])
    pose_data = pose_data[image_id]
    coarse_list = []

    obj = pose_data[0]
    class_id = obj['obj_id']
    obj_path = os.path.join(model3D_folder, f"obj_{class_id:02d}.obj")
    mesh_data = renderer.load_object(obj_path)
    R_gt, t_gt = obj['cam_R_m2c'], obj['cam_t_m2c']
    R_gt = np.array(R_gt).reshape(3, 3)

    # Modify the R and t to test ICP
    t_mod = t_gt + np.array([5, 5, -10])
    R_roll = Rotation.from_euler('xyz', np.deg2rad([-12, 0, -20])).as_matrix()
    R_mod = R_gt @ R_roll

    T_mod = np.eye(4)
    T_mod[:3,:3] = R_mod
    T_mod[:3, 3] = t_mod

    topk_candidates = [{'score': 1.0, 'R': R_mod}]
    # Perform ICP refinement
    T_refined = icp_refine_from_zbuffer(renderer, K, masked_depth, topk_candidates, t_mod)
    R_refined, t_refined = T_refined[:3,:3], T_refined[:3, 3]

    def translation_error(t_est, t_gt):
        """Euclidean translation error in cm."""
        return np.linalg.norm(t_est - t_gt) 
    print("  Trans err (mm):", translation_error(t_refined, t_gt))

    # Composite fine estimation
    composite_img = composite_renderings_on_img(composite_img, R=R_refined, t=t_refined, K=K, mesh_data=mesh_data, renderer=renderer)







        