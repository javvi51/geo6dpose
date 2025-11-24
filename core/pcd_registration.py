import open3d as o3d
import numpy as np
from scipy.spatial import cKDTree
from collections import defaultdict
from numba import njit, prange
from scipy.spatial import cKDTree

from core.utils import project_pts, transform_points_inverse

# region Utils for registration
def intrinsics_from_K(K, width, height):
    fx, fy, cx, cy = K[0,0], K[1,1], K[0,2], K[1,2]
    intr = o3d.camera.PinholeCameraIntrinsic()
    intr.set_intrinsics(width, height, fx, fy, cx, cy)
    return intr

def pointcloud_from_depth(masked_depth, intr, stride=1, scale=1):
    # identity extrinsic: depth is already in the camera frame
    masked_depth = replace_zeros_with_nan(masked_depth) * scale
    o3d_depth = o3d.geometry.Image(masked_depth.astype(np.float32))
    rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
        color=o3d.geometry.Image(np.zeros((intr.height, intr.width, 3), np.uint8)),
        depth=o3d_depth,
        depth_scale=1.0,      # meters already
        depth_trunc=1000.0,   # already masked
        convert_rgb_to_intensity=False
    )
    pcd = o3d.geometry.PointCloud.create_from_rgbd_image(rgbd, intr, np.eye(4))
    return pcd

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

#endregion

#region Point Pair Features (PPF)

# PPF Helpers
@njit(fastmath=True)
def _compute_alpha(n_ref, d_unit, eps=1e-9):
    n_ref = n_ref / (np.linalg.norm(n_ref) + eps)
    d_unit = d_unit / (np.linalg.norm(d_unit) + eps)
    target = np.array([1.0, 0.0, 0.0])

    v = np.cross(n_ref, target)
    c = np.dot(n_ref, target)
    v_norm = np.linalg.norm(v)

    if v_norm < eps and c > 0.0:
        R = np.eye(3)
    elif v_norm < eps and c < 0.0:
        R = np.array([[-1.0, 0.0, 0.0],
                      [ 0.0, 1.0, 0.0],
                      [ 0.0, 0.0,-1.0]])
    else:
        vx = np.array([[0.0, -v[2], v[1]],
                       [v[2], 0.0, -v[0]],
                       [-v[1], v[0], 0.0]])
        R = np.eye(3) + vx + vx @ vx * (1.0 / (1.0 + c))

    d_aligned = R @ d_unit
    alpha = np.arctan2(d_aligned[2], d_aligned[1])
    if alpha < 0.0:
        alpha += 2.0 * np.pi
    return alpha

@njit(parallel=True, fastmath=True)
def compute_ppf_batch(i, pts, nrms, distance_step, angle_step_rad, eps=1e-9):
    N = pts.shape[0]
    p1 = pts[i].astype(np.float32)
    n1 = nrms[i].astype(np.float32)

    f_quant = np.zeros((N, 4), np.int32)
    alphas = np.zeros(N, np.float32)
    valid_mask = np.zeros(N, np.bool_)

    for j in prange(N):
        if j == i:
            continue

        diff = pts[j].astype(np.float32) - p1
        d_norm = np.sqrt(diff[0]**2 + diff[1]**2 + diff[2]**2)
        if d_norm < eps:
            continue

        valid_mask[j] = True
        d_unit = diff / d_norm
        n2 = nrms[j].astype(np.float32)

        # ---- safe manual clipping ----
        dot1 = np.dot(n1, d_unit)
        if dot1 > 1.0:
            dot1 = 1.0
        elif dot1 < -1.0:
            dot1 = -1.0
        a1 = np.arccos(dot1)

        dot2 = np.dot(n2, d_unit)
        if dot2 > 1.0:
            dot2 = 1.0
        elif dot2 < -1.0:
            dot2 = -1.0
        a2 = np.arccos(dot2)

        dot3 = np.dot(n1, n2)
        if dot3 > 1.0:
            dot3 = 1.0
        elif dot3 < -1.0:
            dot3 = -1.0
        a3 = np.arccos(dot3)

        # ---- quantization ----
        f_quant[j, 0] = int(np.floor(a1 / angle_step_rad))
        f_quant[j, 1] = int(np.floor(a2 / angle_step_rad))
        f_quant[j, 2] = int(np.floor(a3 / angle_step_rad))
        f_quant[j, 3] = int(np.floor(d_norm / distance_step))

        # ---- alpha ----
        alphas[j] = _compute_alpha(n1, d_unit)

    valid_idx = np.nonzero(valid_mask)[0]
    return f_quant[valid_idx], alphas[valid_idx], valid_idx

@njit(fastmath=True)
def vote_accumulator(f_quant, alphas, hash_keys, hash_vals, n_model, n_alpha_bins, angle_step):
    accumulator = np.zeros((n_model, n_alpha_bins), dtype=np.int32)
    
    for k in range(f_quant.shape[0]):
        key = np.floor(f_quant[k]).astype(np.int32)
        for h_idx in range(hash_keys.shape[0]):
            match = True
            for dim in range(key.shape[0]):
                if hash_keys[h_idx, dim] != key[dim]:
                    match = False
                    break
            if match:
                # loop over all model entries for this key
                for v_idx in range(hash_vals.shape[1]):
                    i_m = int(hash_vals[h_idx, v_idx, 0])
                    if i_m == -1:  # sentinel for unused slots
                        break
                    # j_m = int(hash_vals[h_idx, v_idx, 1])  # if needed
                    alpha_m = hash_vals[h_idx, v_idx, 2]

                    d_alpha = (alphas[k] - alpha_m + 2*np.pi) % (2*np.pi)
                    alpha_disc = int(d_alpha // angle_step) % n_alpha_bins

                    accumulator[i_m, alpha_disc] += 1
    return accumulator

@njit(parallel=True)
def parallel_vote_loop(f_quant_list, alphas_list, hash_keys, hash_vals, n_model, n_alpha_bins, angle_step):
    n_points = len(f_quant_list)
    result_accumulators = np.zeros((n_points, n_model, n_alpha_bins), dtype=np.int32)
    for idx in prange(n_points):
        result_accumulators[idx] = vote_accumulator(f_quant_list[idx], alphas_list[idx],
                                                    hash_keys, hash_vals,
                                                    n_model, n_alpha_bins, angle_step)
    return result_accumulators

def get_pts_and_normals(pcd, voxel_size, nn_radius, max_points=1000):
    def _normalize(v):
        v = np.asarray(v, dtype=np.float64)
        n = np.linalg.norm(v)
        return (v / n, n) if n > 1e-12 else (v, 0.0)
    
    #Preprocessing
    pcd = pcd.voxel_down_sample(voxel_size)
    if len(pcd.points) > max_points:
        idx = np.random.choice(len(pcd.points), size=max_points, replace=False)
        pcd = pcd.select_by_index(idx)
    #Points
    pts = np.asarray(pcd.points, dtype=np.float32)
    #Normals
    pcd.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=nn_radius, max_nn=50))
    try:
        pcd.orient_normals_consistent_tangent_plane(50)
    except:
        pass
    nrms = np.asarray(pcd.normals, dtype=np.float32)
    #Normalize normals
    for i in range(len(nrms)):
        nrms[i], _ = _normalize(nrms[i])
    return pts, nrms

# Onboarding
def precompute_ppf_hashtable(obj_path, diameter, model_scale=0.001,
                             voxel_size=0.005, angle_step_rad=0.05, max_points=1000):
    nn_radius = 2.5 * voxel_size
    distance_step = diameter / 20.0

    # --- Load mesh and sample points ---
    mesh = o3d.io.read_triangle_mesh(obj_path)
    pcd = mesh.sample_points_uniformly(number_of_points=10000)
    pcd.scale(model_scale, center=(0,0,0))

    # --- Get points and normals ---
    pts, nrms = get_pts_and_normals(pcd, voxel_size=voxel_size,
                                    nn_radius=nn_radius, max_points=max_points)

    # --- Build Python hash table ---
    hash_table = defaultdict(list)
    N = len(pts)

    for i in range(N):
        f_quants, alphas, valid_idx = compute_ppf_batch(i, pts, nrms, distance_step, angle_step_rad)
        for k in range(len(valid_idx)):
            key = tuple(f_quants[k])   # 4-int tuple
            j = valid_idx[k]
            hash_table[key].append((i, j, alphas[k]))

    # --- Convert to Numba-friendly arrays ---
    sample_f_quant = next(iter(hash_table.keys()))
    key_dim = len(sample_f_quant)
    max_entries = max(len(vals) for vals in hash_table.values())

    hash_keys = np.zeros((len(hash_table), key_dim), dtype=np.int32)
    hash_vals = -np.ones((len(hash_table), max_entries, 3), dtype=np.float32)

    for idx, (key, vals) in enumerate(hash_table.items()):
        hash_keys[idx, :] = np.array(key, dtype=np.int32)
        for v_idx, val in enumerate(vals):
            if v_idx >= max_entries:
                break
            i_m, j_m, alpha_m = val
            hash_vals[idx, v_idx, 0] = int(i_m)
            hash_vals[idx, v_idx, 1] = int(j_m)
            hash_vals[idx, v_idx, 2] = float(alpha_m)

    meta = {
        "angle_step_rad": angle_step_rad,
        "distance_step": distance_step,
        "voxel_size": voxel_size,
        "N": len(pts),
        "nn_radius": nn_radius
    }

    # --- Return NumPy arrays ready for JIT ---
    return hash_keys, hash_vals, pts, nrms, meta

def get_ppf_correspondences(pcd_scene, pts_model, hash_keys, hash_vals, meta, stride=20, vote_thresh=0.9):
    
    pts_scene, nrms_scene = get_pts_and_normals(pcd_scene, meta["voxel_size"], meta["nn_radius"], meta["N"])

    n_model = len(pts_model)
    n_alpha_bins = int(np.ceil(2 * np.pi / meta["angle_step_rad"]))

    # --- Prepare all PPFs for each scene point in the stride ---
    f_quant_list, alphas_list, scene_indices = [], [], []

    for i in range(0, len(pts_scene), stride):
        f_quant, alphas, _ = compute_ppf_batch(
            i, pts_scene, nrms_scene,
            meta["distance_step"], meta["angle_step_rad"]
        )
        f_quant_list.append(f_quant)
        alphas_list.append(alphas)
        scene_indices.append(i)

    # --- Parallel voting ---
    result_accumulators = parallel_vote_loop(
        f_quant_list, alphas_list, hash_keys, hash_vals,
        n_model, n_alpha_bins, meta["angle_step_rad"]
    )

    # --- Collect correspondences ---
    corr_model, corr_scene, votes= [], [], []

    for idx, acc in enumerate(result_accumulators):
        max_votes = acc.max()
        if max_votes == 0:
            continue

        vote_cutoff = max_votes * vote_thresh
        idxs_peaks = np.argwhere(acc > vote_cutoff)
        scene_idx = scene_indices[idx]

        for i_m, alpha_bin in idxs_peaks:
            if i_m < len(pts_model) and scene_idx < len(pts_scene):
                corr_model.append(pts_model[i_m])
                corr_scene.append(pts_scene[scene_idx])
                votes.append(acc[i_m, alpha_bin])

    if len(corr_model) == 0:
        return (np.zeros((0, 3), np.float32),
                np.zeros((0, 3), np.float32),
                np.zeros((0,), np.float32))

    corr_model = np.array(corr_model, dtype=np.float32)
    corr_scene = np.array(corr_scene, dtype=np.float32)
    votes = np.array(votes, dtype=np.float32)

    return corr_model, corr_scene, votes

#endregion

#region RANSAC + Kabsch
@njit(fastmath=True, cache=True)
def ransac_pose_estimation(corr_model, corr_scene, diameter, n_iter=500,
                            min_inliers=6, scale=0.001):
    """
    Robust 6D pose estimation (R, t) from 3D-3D correspondences via RANSAC + Kabsch.
    Everything is kept as float32 for Numba compatibility.
    """
    distance_thresh = 0.05 * diameter
    # --- enforce consistent dtype (Numba can't mix float32/float64)
    corr_model = corr_model.astype(np.float32)
    corr_scene = corr_scene.astype(np.float32)
    n = corr_model.shape[0]

    if n < 3:
        return np.eye(4, dtype=np.float32), np.zeros(n, dtype=np.bool_), 0.0

    best_score = 0.0
    best_R = np.eye(3, dtype=np.float32)
    best_t = np.zeros(3, dtype=np.float32)
    best_inliers = np.zeros(n, dtype=np.bool_)

    for _ in range(n_iter):
        # random 3 correspondences
        idx = np.random.choice(n, 3, replace=False)
        src = corr_model[idx]
        dst = corr_scene[idx]

        # centroids
        src_centroid = np.zeros(3, dtype=np.float32)
        dst_centroid = np.zeros(3, dtype=np.float32)
        for i in range(3):
            src_centroid += src[i]
            dst_centroid += dst[i]
        src_centroid /= 3.0
        dst_centroid /= 3.0

        src_c = src - src_centroid
        dst_c = dst - dst_centroid

        # cross-covariance
        H = np.dot(src_c.T, dst_c)   # both float32 now

        # SVD
        U, S, Vt = np.linalg.svd(H)
        R = np.dot(Vt.T, U.T)
        if np.linalg.det(R) < 0.0:
            Vt[2, :] *= -1.0
            R = np.dot(Vt.T, U.T)

        t = dst_centroid - np.dot(R, src_centroid)

        # compute inliers
        pred = np.dot(corr_model, R.T) + t
        th2 = distance_thresh * distance_thresh
        d2 = np.sum((pred - corr_scene) ** 2, axis=1)
        inliers = d2 < th2
        count = np.sum(inliers)

        if count > best_score and count >= min_inliers:
            best_score = count
            best_R = R
            best_t = t
            best_inliers = inliers

    inlier_ratio = np.sum(best_inliers) / max(n, 1)
    T = np.eye(4, dtype=np.float32)
    T[:3,:3] = best_R.astype(np.float32)
    T[:3, 3]= (best_t / scale).astype(np.float32)
    return T, best_inliers, inlier_ratio

def visualize_correspondences(corr_model, corr_scene, full_model, full_scene):
    # Convert to Open3D point clouds
    
    ful_model = o3d.geometry.PointCloud()
    pcd_scene = o3d.geometry.PointCloud()

    # Apply transform if given (to align model into scene frame)

    #corr_scene[:, 2] -= 0.8
    full_scene.points = o3d.utility.Vector3dVector(
        np.asarray(full_scene.points)
    )
    #idx = np.random.choice(len(full_model), size=3000, replace=False)
    #full_model = full_model[idx]
    ful_model.points = o3d.utility.Vector3dVector(full_model)
    pcd_scene.points = o3d.utility.Vector3dVector(corr_scene)

    # Colorize them for clarity
    full_scene.paint_uniform_color([0.0, 1.0, 0.0])  # green = scene
    
    ful_model.paint_uniform_color([1.0, 0.0, 0.0]) 

    # Create line set to connect correspondences
    lines = [[i, i + len(corr_model)] for i in range(len(corr_model))]
    line_set = o3d.geometry.LineSet()
    combined_points = np.vstack([corr_model, corr_scene])
    line_set.points = o3d.utility.Vector3dVector(combined_points)
    line_set.lines = o3d.utility.Vector2iVector(lines)
    line_set.colors = o3d.utility.Vector3dVector([[0, 0, 1]] * len(lines))  # blue lines

    o3d.visualization.draw_geometries([ful_model, full_scene, line_set])

def compute_alignment_error(corr_model, T, tree, pcd_scene):
    """
    corr_model: (N, 3) template/model points
    T: (4,4) pose
    depth: (H, W) scene depth map
    K: (3,3) camera intrinsics
    """
    # Transform template points into scene frame
    T_c = T.copy()
    T_c[:3, 3] *= 0.001
    pts_model_h = np.hstack([corr_model, np.ones((len(corr_model), 1))])
    pts_trans = (T_c @ pts_model_h.T).T[:, :3] 
    '''cor_model = o3d.geometry.PointCloud() 
    cor_model.points = o3d.utility.Vector3dVector(pts_trans)
    pcd_scene.paint_uniform_color([0.0, 1.0, 0.0])  # green = scene
    cor_model.paint_uniform_color([1.0, 0.0, 0.0]) 
    
    o3d.visualization.draw_geometries([cor_model, pcd_scene])'''

    # Find nearest scene point for each transformed model point
    dists, _ = tree.query(pts_trans, k=1)

    return np.mean(dists)

def compute_inliers(pts_model, T, m1, K, show=False):
    import matplotlib.pyplot as plt
    T_c = T.copy()
    T_c[:3, 3] *= 0.001
    pts_model_h = np.hstack([pts_model, np.ones((len(pts_model), 1))])
    pts_trans = (T_c @ pts_model_h.T).T[:, :3] 

    H, W = m1.shape[:2]
    zs = pts_trans[:, 2]
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    us = (pts_trans[:, 0] * fx / zs + cx).astype(np.int32)
    vs = (pts_trans[:, 1] * fy / zs + cy).astype(np.int32)

    valid = (us >= 0) & (us < W) & (vs >= 0) & (vs < H)
    us_valid, vs_valid = us[valid], vs[valid]

    # Check which fall inside the mask
    inside = np.zeros(len(pts_model), dtype=bool)
    inside[valid] = m1[vs_valid, us_valid] > 0
    ratio = inside.sum() / max(len(pts_model), 1)

    if show:
        plt.figure(figsize=(6, 6))
        plt.imshow(m1, cmap="gray")
        plt.scatter(us_valid, vs_valid, s=10, c="yellow", label="All valid projections")
        plt.scatter(us_valid[m1[vs_valid, us_valid] > 0],
                    vs_valid[m1[vs_valid, us_valid] > 0],
                    s=10, c="lime", label="Inside mask")
        plt.legend()
        plt.title(f"Projected points — {ratio*100:.2f}% inside mask")
        plt.gca()
        plt.tight_layout()
        plt.show()

    return ratio

def build_tree(depth, K, diameter, scale=0.001):
    # Backproject full depth map into 3D scene points
    ys, xs = np.nonzero(depth > 0)
    z = depth[ys, xs]* scale
    depth_clip_center=np.median(z)

    zmin, zmax = depth_clip_center - diameter, depth_clip_center + diameter
    clipped_flag = (z < zmin) | (z > zmax)

    # --- Replace outliers with median ---
    z_clipped = z.copy()
    z_clipped[clipped_flag] = depth_clip_center

    # --- Backproject all valid pixels ---
    X = (xs - K[0, 2]) * z_clipped / K[0, 0]
    Y = (ys - K[1, 2]) * z_clipped / K[1, 1]
    scene_pts = np.column_stack((X, Y, z_clipped, clipped_flag.astype(np.float32)))

    # --- KD-tree over the (possibly replaced) scene points ---
    valid_pts = scene_pts[~clipped_flag, :3]
    tree = cKDTree(valid_pts)

    return tree, scene_pts, depth_clip_center

def ransac_filtering_error(img, topk_corr, depth, K, res_utils, diameter, m1, pts_model, renderer=None, scale=0.001, n_iter=500):
    import cv2
    best_T = np.eye(4, dtype=np.float32)
    best_inliers = 0
    b_error = np.inf
    tree, scene_pts, depth_clip = build_tree(depth, K, diameter, scale)
    
    pcd_scene = o3d.geometry.PointCloud()
    pcd_scene.points = o3d.utility.Vector3dVector(scene_pts[:, :3])

    for c in topk_corr:
        #print("Num correspondences:", len(c["corr_temp"]))
        #8- Move coordinate system crop coordinates: Scene 2D -> Scene 3D
        corr_scene= project_pts(img, c["corr_scene"], depth, K, res_utils, depth_clip, diameter, scale)

        #9- Move coordinate system template -> Model
        corr_model = transform_points_inverse(c["corr_temp"], c["T"].cpu().numpy(), scale)
        #visualize_correspondences(corr_model, corr_scene, pts_model, pcd_scene)
        #10- RANSAC-Kbasch
        T, inliers, _ = ransac_pose_estimation(corr_model.astype(np.float32), corr_scene.astype(np.float32), diameter, scale=scale, n_iter=n_iter)
        #11 - Alignment error
        error = compute_alignment_error(corr_model, T, tree, pcd_scene)
        in_ratio = compute_inliers(pts_model, T,  m1, K)
        w_error = error / (in_ratio + 1e-6)
        if renderer:
            rgb = renderer.render(T[:3, :3], T[:3, 3], depth=False)
            cv2.imshow(f"ransac img error: {error}", rgb)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        #print(error)
        if w_error < b_error:
            best_T = T
            b_error = w_error
    return best_T, b_error / diameter, depth_clip, pcd_scene

def ransac_filtering(img, topk_corr, depth, K, res_utils, diameter, m1, pts_model, renderer=None, scale=0.001, n_iter=500):
    import cv2
    best_T = np.eye(4, dtype=np.float32)
    best_inliers = 0
    b_error = np.inf
    tree, scene_pts, depth_clip = build_tree(depth, K, diameter, scale)
    
    pcd_scene = o3d.geometry.PointCloud()
    pcd_scene.points = o3d.utility.Vector3dVector(scene_pts[:, :3])

    for c in topk_corr:
        #print("Num correspondences:", len(c["corr_temp"]))
        #8- Move coordinate system crop coordinates: Scene 2D -> Scene 3D
        corr_scene= project_pts(img, c["corr_scene"], depth, K, res_utils, depth_clip, diameter, scale)

        #9- Move coordinate system template -> Model
        corr_model = transform_points_inverse(c["corr_temp"], c["T"].cpu().numpy(), scale)
        #visualize_correspondences(corr_model, corr_scene, pts_model, pcd_scene)
        #10- RANSAC-Kbasch
        T, inliers, inlier_ratio = ransac_pose_estimation(corr_model.astype(np.float32), corr_scene.astype(np.float32), diameter, scale=scale, n_iter=n_iter)
        if sum(inliers) > best_inliers:
            best_T = T
            best_inliers = sum(inliers)
    return best_T, int(best_inliers), depth_clip, pcd_scene


#endregion

#region Iterative Closest Point (ICP)

def make_icp_pyramid(diameter_m, voxel_fracs=(0.10, 0.05, 0.025), min_voxel=0.001):
    """
    Generate adaptive multi-scale ICP parameters based on object size.
    """
    voxel_sizes = [max(diameter_m * f, min_voxel) for f in voxel_fracs]
    return voxel_sizes

def refine_icp_multi_scale(pcd_src_cam, pcd_tgt_cam,voxel_sizes=(0.02, 0.01, 0.005),max_iters=(40, 30, 20)):
    """
    Aligns model (pcd_src_cam) to real depth (pcd_tgt_cam), both already in the camera frame.
    Returns ΔT (4x4) such that: T_refined = ΔT @ T_coarse
    """
    assert len(max_iters) == len(voxel_sizes)
    T_delta = np.eye(4)  # init = identity because both clouds are already in the same frame
    fitness=0.0

    for lvl, (vs, it) in enumerate(zip(voxel_sizes, max_iters)):
        src = pcd_src_cam.voxel_down_sample(vs)
        tgt = pcd_tgt_cam[lvl]
        # Correspondence threshold: a bit wider than 3*voxel
        thr = 3 * vs
        if lvl == len(voxel_sizes) - 1:
            est = o3d.pipelines.registration.TransformationEstimationPointToPoint()
        else:
            loss = o3d.pipelines.registration.TukeyLoss(k=thr)
            est  = o3d.pipelines.registration.TransformationEstimationPointToPlane(loss)

        result = o3d.pipelines.registration.registration_icp(
            src, tgt, thr, T_delta, est,
            o3d.pipelines.registration.ICPConvergenceCriteria(
                max_iteration=it, relative_fitness=1e-4, relative_rmse=1e-4
            )
        )

    T_delta = result.transformation #@ T_delta
    fitness = result.fitness
    if fitness < 0.1:
        T_delta = np.eye(4)
    
    return T_delta, fitness

def icp_refine_from_zbuffer(renderer, intr, pcd_real, T_init, diameter, scale=0.001, plot=True):
    
    def plott():

        z_buffer_ref = renderer.render(T_refined[:3,:3], T_refined[:3,3], rgb=False)
        pcd_model_ref = pointcloud_from_depth(z_buffer_ref, intr, scale=1)
        pcd_real.paint_uniform_color([1, 0, 0])
        pcd_model_ref.paint_uniform_color([0, 1, 0])
        pcd_model.paint_uniform_color([0, 0, 1])
        o3d.visualization.draw_geometries([pcd_real, pcd_model_ref, pcd_model], window_name=f"Two PCDs Overlap w. fit={fitness}")

    voxel_pyramid = make_icp_pyramid(diameter)

    #Estimate normals for real pcd
    tgt_scaled = []
    for vs in voxel_pyramid:
        tgt = pcd_real.voxel_down_sample(vs)
        tgt.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=2.0*vs, max_nn=30))
        tgt.orient_normals_towards_camera_location(camera_location=np.array([0.0, 0.0, 0.0]))
        tgt_scaled.append(tgt)

    z_buffer = renderer.render(T_init[:3,:3], T_init[:3, 3], rgb=False)
    pcd_model = pointcloud_from_depth(z_buffer, intr, scale=1)

    T_delta_norm, fitness = refine_icp_multi_scale(pcd_model, tgt_scaled, voxel_sizes=voxel_pyramid)

    T_delta = T_delta_norm.copy()
    T_delta[:3, 3] /= scale
    T_refined = T_delta @ T_init

    if plot:
        plott()
    return T_refined, fitness

#endregion