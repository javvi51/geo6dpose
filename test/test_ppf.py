#Debugging
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import json
import numpy as np
from time import time
import cv2

from core.rendering import OffscreenRenderer
from core.utils import save_ppf_npz, load_ppf_npz
from core.pcd_registration import intrinsics_from_K
from core.pcd_registration import ransac_pose_estimation, get_ppf_correspondences, precompute_ppf_hashtable
from core.pcd_registration import visualize_correspondences, pointcloud_from_depth

def rotation_error_degrees(R_est, R_gt):
    R_diff = R_est @ R_gt.T
    cos_angle = (np.trace(R_diff) - 1) / 2
    cos_angle = np.clip(cos_angle, -1.0, 1.0)  # Clamp to avoid numerical issues
    angle_rad = np.arccos(cos_angle)
    angle_deg = np.degrees(angle_rad)
    return angle_deg

if __name__ == "__main__":
    vis = True
    #1- Load Image sample and GT mask from dataset and CAD model
    class_id = 8
    obj_path = f'datasets/lmo/models_eval/obj_{class_id:06d}.ply'
    model3D_folder = f"datasets/lmo/models_eval"
    scale= 0.001
    width, height = 640, 480
    
    with open('datasets/lmo/test/000002/scene_gt.json') as f:
        pose_data = json.load(f)
        R_gt = np.array(pose_data['8'][3]['cam_R_m2c']).reshape(3, 3) 
        t_gt = np.array(pose_data['8'][3]['cam_t_m2c'])

    with open('datasets/lmo/test/000002/scene_camera.json') as f:
        cam_data = json.load(f)
        K = np.array(cam_data['8']['cam_K']).reshape(3, 3)
        intr = intrinsics_from_K(K, width, height)

    with open('datasets/lmo/models_eval/models_info.json') as f:
        model_info = json.load(f)
        diameter = model_info[str(class_id)]['diameter'] * scale # in meters
    
    scene_path = f"datasets/lmo/test/000002/"
    rgb_image = cv2.imread(os.path.join(scene_path, "rgb/000008.png"))
    depth = cv2.imread(os.path.join(scene_path, "depth/000008.png"), cv2.IMREAD_UNCHANGED)
    depth = depth.astype(np.float32)
    mask = cv2.imread(os.path.join(scene_path, "mask_visib/000008_000003.png"), cv2.IMREAD_UNCHANGED)
    masked_depth = cv2.bitwise_and(depth, depth, mask=mask)

    #2- Onboarding
    onboarding=False
    vs= 0.02 * diameter
    vs=0.005
    if onboarding:
        hash_keys, hash_values, pts_model, nrms_model, meta = precompute_ppf_hashtable(
                obj_path, diameter, voxel_size=vs,
                angle_step_rad=np.deg2rad(25.0), max_points=2500
            )
        save_ppf_npz(f'ppf_hash_{class_id:06d}.npz', hash_keys, hash_values, pts_model, meta)
        h_path = f'ppf_hash_{class_id:06d}.npz'
    else:
        h_path = os.path.join(model3D_folder, f"ppf_hash_{class_id:06d}.npz")
    hash_keys, hash_values, pts_model, meta = load_ppf_npz(h_path)

    #3- Numba warm up
    pcd_scene  = pointcloud_from_depth(masked_depth, intr, scale=scale)
    _, _, _ = get_ppf_correspondences(pcd_scene, pts_model, hash_keys, hash_values, meta, stride=10000)

    #4 - PPF Correspondences (test X times to verify stability)
    for s in range(100, 1, -10):
        stride = int(len(pcd_scene.points) * s/1000)
        start = time()
        corr_model, corr_scene, votes = get_ppf_correspondences(pcd_scene, pts_model, hash_keys, hash_values, meta, stride=stride)
        print(f"PPF time: {time() - start:.4f}s. Correspondences: {len(corr_model)}. Stride: {stride} ")

        start = time()
        T, best_inliers, inlier_ratio = ransac_pose_estimation(corr_model.astype(np.float32), corr_scene.astype(np.float32), diameter)
        rot_err = rotation_error_degrees(T[:3,:3], R_gt)
        print(f"Inlier_ratio: {inlier_ratio}. RANSAC time: {time() - start:.4f}s. Error (degrees):", rot_err)

    
        if vis:
            renderer = OffscreenRenderer(K, width, height)
            mesh_data = renderer.load_object(obj_path, scale=scale)
            rgb_ppf, depth = renderer.render(T[:3,:3] , T[:3,3])
            cv2.imshow('gt', rgb_image)
            cv2.imshow('ppf pred', rgb_ppf)
            cv2.waitKey(0)
            cv2.destroyAllWindows()