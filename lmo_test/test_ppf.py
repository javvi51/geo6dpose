#Debugging
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import json
import numpy as np
from time import time
import matplotlib.pyplot as plt
from core.rendering import OffscreenRenderer
from core.pcd_registration import intrinsics_from_K, get_topk_poses_ppf
from core.utils import load_ppf_npz

def _rotation_error_degrees(R_est, R_gt):
    R_diff = R_est @ R_gt.T
    cos_angle = (np.trace(R_diff) - 1) / 2
    cos_angle = np.clip(cos_angle, -1.0, 1.0)  # Clamp to avoid numerical issues
    angle_rad = np.arccos(cos_angle)
    angle_deg = np.degrees(angle_rad)
    return angle_deg

if __name__ == "__main__":
    
    class_id = 6
    obj_path = f'datasets/lmo/models/obj_{class_id:06d}.ply'
    
    width, height = 640, 480
    
    with open('datasets/lmo/test/000002/scene_gt.json') as f:
        pose_data = json.load(f)
        R_gt = np.array(pose_data['3'][0]['cam_R_m2c']).reshape(3, 3) 
        t_gt = np.array(pose_data['3'][0]['cam_t_m2c'])

    with open('datasets/lmo/test/000002/scene_camera.json') as f:
        cam_data = json.load(f)
        K = np.array(cam_data['3']['cam_K']).reshape(3, 3)
        intr = intrinsics_from_K(K, width, height)

    with open('datasets/lmo/models/models_info.json') as f:
        model_info = json.load(f)
        diameter = model_info[str(class_id)]['diameter'] * 0.001  # in meters
    
    renderer = OffscreenRenderer(K, width, height)
    mesh_data = renderer.load_object(obj_path, scale=0.001)
    rgb_image, depth = renderer.render(R_gt, t_gt)
    depth = (depth * 1000).astype(np.uint16)  # Convert to mm and uint16
    
    hash_table, pts_model, nrms_model, meta = load_ppf_npz(f'datasets/lmo/models/ppf_hash_{class_id:06d}.npz')

    #Run PPF
    start = time()
    topk = get_topk_poses_ppf(depth, pts_model, nrms_model, hash_table, meta, intr, k=5, stride=20)
    print(f"PPF took {time() - start:.2f}s with model pts: {pts_model.shape[0]}")

    fig, axes = plt.subplots(1, len(topk) + 1, figsize=(4*(len(topk)+1), 4))

    # --- Ground truth rendering ---
    axes[0].imshow(rgb_image)
    axes[0].set_title("Ground Truth")
    axes[0].axis("off")

    # --- Top-k results ---
    rot_errors = []
    trans_errors = []
    idx=0
    for T_init in topk:
        # Compute metrics
        rot_err = _rotation_error_degrees(T_init[:3, :3], R_gt)
        trans_err = np.linalg.norm(T_init[:3, 3] - t_gt)

        rot_errors.append(rot_err)
        trans_errors.append(trans_err)

        # Render the candidate
        pred_img = renderer.render(T_init[:3, :3], T_init[:3, 3], depth=False)
        axes[idx+1].imshow(pred_img)
        axes[idx+1].set_title(f"Top-{idx+1}\nR: {rot_err:.1f}°\nT: {trans_err:.1f}mm")
        axes[idx+1].axis("off")
        idx+=1

    plt.tight_layout()
    plt.show()

    # --- Print summary ---
    print("\nTop-1 Result:")
    print(f"Rotation error: {rot_errors[0]:.2f} deg")
    print(f"Translation error: {trans_errors[0]:.2f} mm")

    print("\nAverage over Top-k Results:")
    print(f"Rotation error: {np.mean(rot_errors):.2f} deg")
    print(f"Translation error: {np.mean(trans_errors):.2f} mm")