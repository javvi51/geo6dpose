import numpy as np
import os
import csv
import cv2
import json
from scipy.spatial.transform import Rotation

def depth_to_normals_fast(masked_depth: np.ndarray, K: np.ndarray) -> np.ndarray:
    """
    Approximate normals from depth map using finite differences.
    
    Args:
        masked_depth: (H, W) depth map in meters
        K: (3,3) intrinsic matrix [[fx, 0, cx], [0, fy, cy], [0,0,1]]
    
    Returns:
        normals: (H, W, 3) float32 normals in [-1,1], (0,0,0) where invalid
    """
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    H, W = masked_depth.shape
    
    # Compute depth gradients
    dzdx = cv2.Sobel(masked_depth, cv2.CV_64F, 1, 0, ksize=3)
    dzdy = cv2.Sobel(masked_depth, cv2.CV_64F, 0, 1, ksize=3)
    
    # Pixel grid
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    
    Z = masked_depth
    X = (u - cx) * Z / fx
    Y = (v - cy) * Z / fy
    
    # Partial derivatives of 3D point wrt u,v
    dXdu = (Z / fx) + ((u - cx) / fx) * dzdx
    dYdu = ((v - cy) / fy) * dzdx
    dZdu = dzdx
    
    dXdv = ((u - cx) / fx) * dzdy
    dYdv = (Z / fy) + ((v - cy) / fy) * dzdy
    dZdv = dzdy
    
    # Cross product → normal
    Nx = dYdu * dZdv - dZdu * dYdv
    Ny = dZdu * dXdv - dXdu * dZdv
    Nz = dXdu * dYdv - dYdu * dXdv
    
    normals = np.stack([Nx, Ny, Nz], axis=-1)
    
    # Normalize
    norm = np.linalg.norm(normals, axis=2, keepdims=True) + 1e-8
    normals /= norm
    
    # Mask invalid depth
    normals[Z <= 0] = 0
    return normals.astype(np.float32)

def get_lm_K(lm_path='datasets/lmo/test/000002/scene_camera.json'):
    with open(lm_path) as f:
        cam_data = json.load(f)
        K = np.array(cam_data['3']['cam_K']).reshape(3, 3)
    return K

def get_itodd_K(itodd_path='datasets/itodd/test/000001/scene_camera.json', image_id=1):
    with open(itodd_path) as f:
        cam_data = json.load(f)
        K = np.array(cam_data[str(image_id)]['cam_K']).reshape(3, 3)
    return K

def compute_t_init(depth, bbox_center, diameter, K):

    def get_valid_depth(depth, center, max_radius=30):
        """
        Finds the nearest non-zero depth around the given center pixel.
        
        depth: (H, W) depth map
        center: (x, y) pixel coordinates
        max_radius: search radius in pixels
        """
        cx, cy = center
        if depth[cy, cx] > 0:
            return depth[cy, cx]

        H, W = depth.shape
        for r in range(1, max_radius+1):
            # Create a square window around the center
            x_min, x_max = max(0, cx-r), min(W, cx+r+1)
            y_min, y_max = max(0, cy-r), min(H, cy+r+1)
            window = depth[y_min:y_max, x_min:x_max]

            # Mask non-zero values
            non_zero = window[window > 0]
            if non_zero.size > 0:
                return np.min(non_zero)  # closest depth

        return 0  # fallback if no valid depth found

    def estimate_T(depth, K, bbox_center):
        """
        Estimate translation vector T based on depth and bounding box.
        
        Args:
            depth (float): Depth value.
            K (np.ndarray): Camera intrinsic matrix.
            bbox (tuple): Bounding box coordinates (x_min, y_min, x_max, y_max).
        
        Returns:
            T (np.ndarray): Translation vector.
        """
        center_x = bbox_center[0]
        center_y = bbox_center[1]    
        # Compute T based on depth and bounding box center
        T = np.array([
            (center_x - K[0, 2]) * depth / K[0, 0],
            (center_y - K[1, 2]) * depth / K[1, 1],
            depth
        ])
        
        return T

    depth_coord = get_valid_depth(depth, bbox_center)

    if depth_coord == 0:
        return (0,0,0)

    t_init = estimate_T(depth_coord, K, bbox_center)
    t_init[2] += diameter / 3 #Adjust depth surface -> geocenter depth
    return t_init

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

def save_ppf_npz(filepath, hash_table, model_points, model_normals, meta):
    keys = []
    indices = []
    alphas = []
    for k, vlist in hash_table.items():
        for (i, j, alpha) in vlist:
            keys.append(k)
            indices.append((i, j))
            alphas.append(alpha)
    np.savez_compressed(filepath,
        keys=np.array(keys, dtype=np.int32),
        indices=np.array(indices, dtype=np.int32),
        alphas=np.array(alphas, dtype=np.float32),
        model_points=model_points,
        model_normals=model_normals,
        meta=np.array([json.dumps(meta)], dtype=object)
    )

def load_ppf_npz(filepath):
    data = np.load(filepath, allow_pickle=True)
    keys = data['keys']
    indices = data['indices']
    alphas = data['alphas']
    model_points = data['model_points']
    model_normals = data['model_normals']
    meta = json.loads(data['meta'][0])

    hash_table = {}
    for k, (ij, alpha) in zip(keys, zip(indices, alphas)):
        key = tuple(k)
        if key not in hash_table:
            hash_table[key] = []
        i, j = ij
        hash_table[key].append((i, j, alpha))
    return hash_table, model_points, model_normals, meta

def interleave_candidates(all_candidates, k_dino, k_ppf):
    """
    Interleave two groups of candidates (DINO + PPF) already appended to one list.
    Works even if lengths differ.
    
    Example:
        topk_candidates = []
        topk_candidates.extend(dino_topk[:10])
        topk_candidates.extend(ppf_topk[:5])
        topk_candidates = interleave_candidates(topk_candidates, 10, 5)
    """
    if k_dino + k_ppf != len(all_candidates):
        raise ValueError("Sum of k_dino and k_ppf must equal len(all_candidates)")

    dino = all_candidates[:k_dino]
    ppf  = all_candidates[k_dino:k_dino + k_ppf]

    interleaved = []
    for i in range(max(len(dino), len(ppf))):
        if i < len(dino):
            interleaved.append(dino[i])
        if i < len(ppf):
            interleaved.append(ppf[i])
    return interleaved