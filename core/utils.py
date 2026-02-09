import numpy as np
import os
import csv
import cv2
import json
from scipy.spatial.transform import Rotation
from collections import defaultdict

def load_camera_parameters(json_path='datasets/lmo/camera.json'):
    """
    Load camera intrinsics and other parameters from a BOP-style JSON file.

    Args:
        json_path (str): Path to the camera JSON file.

    Returns:
        K (np.ndarray): 3x3 camera intrinsic matrix.
        depth_scale (float): Depth scaling factor.
        width (int): Image width in pixels.
        height (int): Image height in pixels.
    """
    with open(json_path, 'r') as f:
        data = json.load(f)

    fx = data['fx']
    fy = data['fy']
    cx = data['cx']
    cy = data['cy']
    depth_scale = data['depth_scale']
    width = data['width']
    height = data['height']

    # Construct intrinsic matrix
    K = np.array([
        [fx, 0,  cx],
        [0,  fy, cy],
        [0,  0,  1]
    ], dtype=float)

    return K, depth_scale, width, height

def sample_fibonacci_grid(geod_dis=30, roll_angle=60):
        """
        Generates camera rotation matrices that point in Fibonacci directions on the sphere,
        with different roll angles applied around each viewing axis.
        
        Args:
            distance_radians (float): Approximate geodesic distance between points.
            roll_angles_deg (list[float]): List of roll angles (in degrees) to sweep around each direction.

        Returns:
            List[np.ndarray]: A list of 3x3 camera rotation matrices.
        """
        distance_radians = np.radians(geod_dis)
        N = int(4 * np.pi / (distance_radians ** 2))
        offset = 2.0 / N
        increment = np.pi * (3.0 - np.sqrt(5))  # Golden angle

        rotations = []
        points = []

        for i in range(N):
            y = 1 - (i + 0.5) * offset
            r = np.sqrt(1 - y * y)
            phi = i * increment
            x = r * np.cos(phi)
            z = r * np.sin(phi)

            view_dir = np.array([x, y, z])  # camera looking from this dir
            z_axis = -view_dir / np.linalg.norm(view_dir)
            points.append((x, y, z))

            up = np.array([0, 1, 0])
            if abs(np.dot(up, z_axis)) > 0.999:
                up = np.array([1, 0, 0])

            x_axis = np.cross(up, z_axis)
            x_axis /= np.linalg.norm(x_axis)
            y_axis = np.cross(z_axis, x_axis)
            R_cam_to_world = np.stack([x_axis, y_axis, z_axis], axis=1)

            # Rotate the object instead of the camera
            R_obj = R_cam_to_world.T  # Inverse rotation

            
            roll_angles_deg = [i for i in range(0, 360, roll_angle)]
            for roll_deg in roll_angles_deg:
                roll_rad = np.radians(roll_deg)
                R_roll = Rotation.from_euler('z', roll_rad).as_matrix()
                R_final = R_obj @ R_roll  # Apply roll *after* object rotation
                rotations.append(R_final)

        return rotations, np.array(points)

def pose_dist(Rs):
    N = len(Rs)
    ang_dist = np.zeros((N, N), dtype=np.float32)
    for i in range(N):
        for j in range(i + 1, N):
            a = rot_angle(Rs[i], Rs[j])
            ang_dist[i, j] = ang_dist[j, i] = a
    return ang_dist

def save_results_to_csv(save_path, results, append=True):
    """
    Save pose estimation results to a CSV file.

    Args:
        save_path (str): Path to CSV file.
        results (list of dict): Each dict must have keys:
            {"scene_id", "im_id", "obj_id", "score", "R", "t", "time"}
        append (bool): If True, append to file. If False, overwrite.
    """
    # Ensure directory exists
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    mode = "a" if append else "w"
    file_exists = os.path.exists(save_path)

    with open(save_path, mode, newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["scene_id", "im_id", "obj_id", "score", "R", "t", "time"]
        )
        # Write header if new file or overwrite mode
        if not file_exists or not append:
            writer.writeheader()

        for res in results:
            # Flatten R and t into strings (BOP expects space-separated floats)
            row = {
                "scene_id": res["scene_id"],
                "im_id": res["im_id"],
                "obj_id": res["obj_id"],
                "score": res["score"],
                "R": " ".join(map(str, res["R"].flatten().tolist())),
                "t": " ".join(map(str, res["t"].flatten().tolist())),
                "time": res["time"],
            }
            writer.writerow(row)

def detect_extension(test_folder, test_tgts):
    scene_id = test_tgts[0]["scene_id"]
    rgb_f = os.path.join(test_folder, f"{scene_id:06d}", "rgb")
    depth_f = os.path.join(test_folder, f"{scene_id:06d}", "depth")
    rgb_ext = next(os.path.splitext(f)[1] for f in os.listdir(rgb_f) if not f.startswith('.'))
    depth_ext = next(os.path.splitext(f)[1] for f in os.listdir(depth_f) if not f.startswith('.'))
    return rgb_ext, depth_ext
   
def build_target_index(test_tgts):
    """
    Build mapping:
    (scene_id, im_id) → list of object IDs (one per visible instance).
    Handles inst_count > 1.
    """
    tgt_index = defaultdict(list)
    for entry in test_tgts:
        key = (entry["scene_id"], entry["im_id"])
        obj_id = entry["obj_id"]
        count = entry.get("inst_count", 1)
        tgt_index[key].extend([obj_id] * count)  # repeat for each instance
    return tgt_index

def clean_depth(depth):
    depth_norm = depth / np.max(depth)
    depth_dx = cv2.Sobel(depth_norm, cv2.CV_32F, 1, 0, ksize=3)
    depth_dy = cv2.Sobel(depth_norm, cv2.CV_32F, 0, 1, ksize=3)
    depth_grad = np.sqrt(depth_dx**2 + depth_dy**2)

    # Threshold to keep smooth (non-edge) pixels
    depth_grad_mask = depth_grad < 0.99
    clean_depth = depth.copy()
    clean_depth[~depth_grad_mask] = 0
    return clean_depth

def get_bbox(mask):
    ys, xs = np.nonzero(mask)

    if len(xs) == 0 or len(ys) == 0:
        return None  # no foreground

    xmin, xmax = xs.min(), xs.max()
    ymin, ymax = ys.min(), ys.max()

    return int(xmin), int(ymin), int(xmax - xmin), int(ymax - ymin)

def rot_angle(Ra, Rb):
    R_rel = Ra @ Rb.T
    val = np.clip((np.trace(R_rel) - 1.0) / 2.0, -1.0, 1.0)
    return np.arccos(val)

#Dino Utils

def project_pts(image, corr_crop, depth, K, res_utils, depth_median, diameter, scale=0.001, ):

    uv_scaled, _ = cv2.projectPoints(corr_crop, np.zeros(3), np.zeros(3), res_utils["K_scaled"], distCoeffs=None)
    uv_scaled = uv_scaled.reshape(-1, 2).astype(np.float64) 

    #UV_scaled adjusted to the big img_scaled
    uv_scaled[:, 0] += res_utils["crop_xy"][0]
    uv_scaled[:, 1] += res_utils["crop_xy"][1]

    #Scale down
    uv_orig = uv_scaled/res_utils["scale_factor"]
    #draw_uv_points(image, uv_orig)

    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]

    u = uv_orig[..., 0].astype(np.int32)
    v = uv_orig[..., 1].astype(np.int32)
    z = depth[v,u]* scale

    inlier_mask = (z >= depth_median - diameter) & (z <= depth_median + diameter) & (z > 0)
    z_clipped = z.copy()
    z_clipped[~inlier_mask] = depth_median
    z_clipped = z_clipped 

    x = (u - cx) * z_clipped / fx
    y = (v - cy) * z_clipped / fy

    return np.stack((x, y, z_clipped), axis=-1)

def transform_points_inverse(points, T, scale=0.001):
    """
    Apply the inverse of a 4x4 transform matrix T to 3D points.
    Converts points from template/world → model/camera coordinates.

    Args:
        points: (N, 3) array of 3D points
        T: (4, 4) transform matrix (model → template)

    Returns:
        (N, 3) array of transformed 3D points
    """
    R, t = T[:3, :3], T[:3, 3] * scale
    R_inv = R.T
    t_inv = -R_inv @ t
    T_inv = np.eye(4)
    T_inv[:3, :3], T_inv[:3, 3] = R_inv, t_inv

    points_h = np.c_[points, np.ones(len(points))]
    return (T_inv @ points_h.T).T[:, :3]

# RANSAC failsafe

def failsafe_pose(T_ransac, topk_candi, bbox, K, error, depth_median, scale =0.001):
    """
    If RANSAC pose fails (identity), fall back to template-based pose.

    Args:
        T_ransac (np.ndarray): 4x4 transformation from RANSAC.
        topk_candi (list[np.ndarray]): List of 4x4 template poses (sorted by confidence).
        depth_map (np.ndarray): Depth map.
        bbox_center (tuple): (cx, cy).
        K (np.ndarray): Camera intrinsics.

    Returns:
        np.ndarray: Final 4x4 transformation.
    """

    

    # Check if RANSAC pose is valid (not identity or degenerate)
    if isinstance(error, int): #Inliers
        if error > 3:
            return T_ransac
    elif error < 0.5: #WAE
        return T_ransac  # okey pose

    # --- Fallback ---
    T_fallback = topk_candi.cpu().numpy().copy()
    bbox_center = (int(bbox[0] + bbox[2]/ 2), int(bbox[1] + bbox[3]/ 2))
    z = depth_median / scale
    fx, fy = K[0, 0], K[1, 1]
    px, py = K[0, 2], K[1, 2]

    X = (bbox_center[0] - px) * z / fx
    Y = (bbox_center[1] - py) * z / fy
    t_est = np.array([X, Y, z], dtype=np.float32)
    # Replace translation with estimated one
    T_fallback[:3, 3] = t_est
    return T_fallback

