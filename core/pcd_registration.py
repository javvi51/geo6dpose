import open3d as o3d
import numpy as np
import cv2
from tqdm import tqdm
from scipy.spatial.distance import pdist
from scipy.spatial import cKDTree
from scipy.cluster.hierarchy import linkage, fcluster
from collections import defaultdict

# region Utils for registration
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

def compute_chamfer(pcd1, pcd2):
    P = np.asarray(pcd1.points)
    Q = np.asarray(pcd2.points)
    kdtree_Q = cKDTree(Q)
    kdtree_P = cKDTree(P)
    dist_P= kdtree_Q.query(P)[0]
    dist_Q= kdtree_P.query(Q)[0]
    chamfer = np.mean(dist_P) + np.mean(dist_Q)
    return chamfer

# PPF Helpers
def _normalize(v):
    v = np.asarray(v, dtype=np.float64)
    n = np.linalg.norm(v)
    return (v / n, n) if n > 1e-12 else (v, 0.0)

def _canonicalize_pair(p1, n1, p2, n2):
        """
        Enforce n1 · (p2 - p1) >= 0 by swapping if necessary.
        Returns (p1c, n1c, p2c, n2c, d_vec, d_norm)
        """
        d = p2 - p1
        if np.dot(n1, d) < 0:
            p1, n1, p2, n2 = p2, n2, p1, n1
            d = -d
        du, dn = _normalize(d)
        return p1, n1, p2, n2, du, dn

def _quantize_ppf(f, angle_step_rad, distance_step):
    # floor quantization is standard and stable near bin boundaries
    return (
        int(np.floor(f[0] / angle_step_rad)),
        int(np.floor(f[1] / angle_step_rad)),
        int(np.floor(f[2] / angle_step_rad)),
        int(np.floor(f[3] / distance_step)),
    )

def _compute_alpha(n_ref, d_unit, eps=1e-9):
    """
    Compute alpha consistently for PPF (model and scene).
    - n_ref: reference normal (3,)
    - d_unit: unit vector from reference point to pair point (3,)
    Returns alpha in [0, 2π).
    """

    # Normalize input
    n_ref = n_ref / (np.linalg.norm(n_ref) + eps)
    d_unit = d_unit / (np.linalg.norm(d_unit) + eps)

    # Build rotation matrix that aligns n_ref -> X-axis
    target = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    v = np.cross(n_ref, target)
    c = np.dot(n_ref, target)
    if np.linalg.norm(v) < eps and c > 0.0:
        # already aligned
        R = np.eye(3)
    elif np.linalg.norm(v) < eps and c < 0.0:
        # opposite direction: 180° flip around Y
        R = np.array([[ -1,  0,  0],
                      [  0,  1,  0],
                      [  0,  0, -1]])
    else:
        vx = np.array([[    0, -v[2],  v[1]],
                       [ v[2],     0, -v[0]],
                       [-v[1],  v[0],    0]])
        R = np.eye(3) + vx + vx @ vx * (1.0 / (1.0 + c))

    # Transform d into this canonical frame
    d_aligned = R @ d_unit

    # α = atan2(Y, Z) in the plane orthogonal to X
    alpha = np.arctan2(d_aligned[2], d_aligned[1])
    if alpha < 0.0:
        alpha += 2.0 * np.pi

    return alpha

def _rotation_align(a, b, eps=1e-9):
    """
    Compute rotation matrix (3x3) that rotates vector a to vector b.
    Both should be 3D unit vectors.
    """
    a = a / (np.linalg.norm(a) + eps)
    b = b / (np.linalg.norm(b) + eps)

    v = np.cross(a, b)
    c = np.dot(a, b)
    if np.linalg.norm(v) < eps:
        if c > 0:  # already aligned
            return np.eye(3)
        else:  # opposite
            # pick orthogonal axis for 180° rotation
            axis = np.array([1, 0, 0])
            if abs(a[0]) > 0.9:  # avoid colinearity
                axis = np.array([0, 1, 0])
            v = np.cross(a, axis)
            v /= np.linalg.norm(v)
            K = np.array([[0, -v[2], v[1]],
                          [v[2], 0, -v[0]],
                          [-v[1], v[0], 0]])
            return -np.eye(3) + 2 * np.outer(v, v)  # 180° rotation
    vx = np.array([[0, -v[2], v[1]],
                   [v[2], 0, -v[0]],
                   [-v[1], v[0], 0]])
    R = np.eye(3) + vx + vx @ vx * (1.0 / (1.0 + c))
    return R

def _rotation_distance(Ra, Rb):
    """
    Geodesic distance between two rotations (in degrees).
    Both Ra, Rb are 3x3 rotation matrices.
    """
    R = Ra.T @ Rb
    cos_theta = (np.trace(R) - 1.0) / 2.0
    cos_theta = np.clip(cos_theta, -1.0, 1.0)
    return np.degrees(np.arccos(cos_theta))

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

    for lvl, (vs, it) in enumerate(zip(voxel_sizes, max_iters)):
        src = pcd_src_cam.voxel_down_sample(vs)
        tgt = pcd_tgt_cam.voxel_down_sample(vs)

        # Point-to-plane uses TARGET normals
        tgt.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=2.0*vs, max_nn=30))
        tgt.orient_normals_towards_camera_location(camera_location=np.array([0.0, 0.0, 0.0]))
        #tgt.orient_normals_consistent_tangent_plane(50)

        '''src.paint_uniform_color([1, 0, 0])
        tgt.paint_uniform_color([0, 1, 0])
        o3d.visualization.draw_geometries([src, tgt], window_name="Two PCDs Downsampled")'''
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
                max_iteration=it, relative_fitness=1e-6, relative_rmse=1e-6
            )
        )
        
    if result.fitness < 0.05:
        pass
    else:
        T_delta = result.transformation
    
    # compute chamfer
    src.transform(T_delta)
    chamfer = compute_chamfer(src, tgt)
    
    return T_delta, chamfer

def icp_refine_from_zbuffer(renderer, intr, mask, real_depth, topk_candidates, diameter, plot=True):
    
    def plott():
        rgb, z_buffer = renderer.render(T_refined[:3,:3], T_refined[:3,3])
        #Convert to BGR for opencv
        rgb = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        '''cv2.imshow('rendered rgb', rgb)
        cv2.waitKey(0)
        cv2.destroyAllWindows()'''
        z_buffer = replace_zeros_with_nan(z_buffer)
        o3d_z_buffer = o3d.geometry.Image(z_buffer.astype(np.float32))
        pcd_model = pointcloud_from_depth(o3d_z_buffer, intr)
        pcd_real.paint_uniform_color([1, 0, 0])
        pcd_model.paint_uniform_color([0, 1, 0])
        o3d.visualization.draw_geometries([pcd_real, pcd_model], window_name="Two PCDs Overlap")

    voxel_pyramid = make_icp_pyramid(diameter)

    masked_depth = cv2.bitwise_and(real_depth, real_depth, mask=mask)
    masked_depth = replace_zeros_with_nan(masked_depth) / 1000
    o3d_depth = o3d.geometry.Image(masked_depth.astype(np.float32))
    pcd_real  = pointcloud_from_depth(o3d_depth,  intr)
    if len(pcd_real.points) < 20:
        return False, False

    best_chamfer = np.inf

    T_refined = topk_candidates[0].copy()

    for i in range(len(topk_candidates)):
        if best_chamfer < 0.08*diameter: #Convergence
            if plot:
                plott()
            return T_refined, best_chamfer * 1000 #Chamfer distance back to mm
        T_candi = topk_candidates[i]
        z_buffer = renderer.render(T_candi[:3,:3], T_candi[:3, 3], rgb=False)
        #z_buffer = cv2.bitwise_and(z_buffer, z_buffer, mask=mask)
        z_buffer = replace_zeros_with_nan(z_buffer)

        o3d_z_buffer = o3d.geometry.Image(z_buffer.astype(np.float32))
        pcd_model = pointcloud_from_depth(o3d_z_buffer, intr)

        T_delta_norm, chamfer= refine_icp_multi_scale(pcd_model, pcd_real, voxel_sizes=voxel_pyramid)

        T_delta = T_delta_norm.copy()
        T_delta[:3, 3] *= 1000
        
        if chamfer < best_chamfer:
            best_chamfer = chamfer
            T_refined = T_delta @ T_candi

    if plot:
        plott()
    return T_refined, best_chamfer * 1000 #Chamfer distance back to mm

#endregion

#region Point Pair Features (PPF)

def get_pts_and_normals(pcd, voxel_size, nn_radius, max_points=1000):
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

def compute_ppf(i, j, pts, nrms, distance_step, angle_step_rad):
    p1, n1 = pts[i], nrms[i]
    p2, n2 = pts[j], nrms[j]
    p1c, n1c, p2c, n2c, d_unit, d_norm = _canonicalize_pair(p1, n1, p2, n2)

    # PPF feature
    f = np.array([
        np.arccos(np.clip(np.dot(n1c, d_unit), -1.0, 1.0)),
        np.arccos(np.clip(np.dot(n2c, d_unit), -1.0, 1.0)),
        np.arccos(np.clip(np.dot(n1c, n2c), -1.0, 1.0)),
        d_norm
    ], dtype=np.float32)

    # PPF Quantization
    key = _quantize_ppf(f, angle_step_rad, distance_step)

    # Alpha Computation
    alpha = _compute_alpha(n1, d_unit)
    return key, alpha

def vote_scene_point_pose(i, pts, nrms, pts_m, nrms_m, hash_table, distance_step, angle_step_rad=0.05, stride=10):
    n_model = len(pts_m)
    n_alpha_bins = int(np.ceil(2 * np.pi / angle_step_rad))
    accumulator = np.zeros((n_model, n_alpha_bins), dtype=np.int32)

    poses = []
    for j in range(0, len(pts), stride):
        if i == j:
            continue
        key, alpha = compute_ppf(i, j, pts, nrms, distance_step, angle_step_rad)
        if key not in hash_table:
            continue
        for (i_m, j_m, alpha_m) in hash_table[key]:
            # Continuous delta alpha
            d_alpha = (alpha - alpha_m + 2*np.pi) % (2*np.pi)
            alpha_disc = int(d_alpha // angle_step_rad) % n_alpha_bins
            accumulator[int(i_m), alpha_disc] += 1

    # Find accumulator peaks
    max_votes = accumulator.max()
    if max_votes == 0:
        return []

    peak_cutoff = max_votes * 0.9
    idxs_peaks = np.argwhere(accumulator > peak_cutoff)

    # Build candidate poses
    s_r = pts[i]
    s_normal = nrms[i]

    # Scene reference frame
    R_scene2glob = _rotation_align(s_normal, np.array([1, 0, 0], dtype=np.float64))
    T_scene2glob = np.eye(4)
    T_scene2glob[:3, :3] = R_scene2glob
    T_scene2glob[:3, 3] = -R_scene2glob @ s_r

    poses = []
    for m_ref, alpha_bin in idxs_peaks:
        # Model reference frame
        R_model2glob = _rotation_align(nrms_m[m_ref], np.array([1, 0, 0], dtype=np.float64))
        T_model2glob = np.eye(4)
        T_model2glob[:3, :3] = R_model2glob
        T_model2glob[:3, 3] = -R_model2glob @ pts_m[m_ref]

        # Rotation around X-axis by alpha
        ca, sa = np.cos(alpha_bin * angle_step_rad), np.sin(alpha_bin * angle_step_rad)
        R_alpha = np.array([[1, 0, 0],
                            [0, ca, -sa],
                            [0, sa, ca]])
        T_alpha = np.eye(4)
        T_alpha[:3, :3] = R_alpha

        # Model → Scene
        T_model2scene = np.linalg.inv(T_scene2glob) @ T_alpha @ T_model2glob

        poses.append((T_model2scene, m_ref, accumulator[m_ref, alpha_bin]))
    return poses
            
def cluster_poses(poses, dist_max=0.1, rot_max_deg=15, top_k=5):
    """
    Cluster poses by translation and rotation.
    Returns the top-k clusters (largest by count).
    
    Args:
        poses: list of (T_model2scene, m_ref, score)
        dist_max: max translation distance (L2)
        rot_max_deg: max rotation difference (deg)
        top_k: number of clusters to return
    """
    if not poses:
        return []
    if len(poses) == 1:
        return {"T": poses[0], "size": len(poses)}


    rots = np.array([T[:3, :3] for T, _, _ in poses])
    locs = np.array([T[:3, 3] for T, _, _ in poses])

    # --- 1) Translation clustering
    dist_dists = pdist(locs)  # Euclidean distances
    dist_dendro = linkage(dist_dists, method="centroid")
    dist_clusters = fcluster(dist_dendro, dist_max, criterion="distance")

    # --- 2) Rotation clustering
    # Build condensed distance matrix (like pdist but with rotation_distance)
    N = len(rots)
    rot_dists = np.zeros(N * (N - 1) // 2)
    k = 0
    for i in range(N):
        for j in range(i + 1, N):
            rot_dists[k] = _rotation_distance(rots[i], rots[j])
            k += 1
    rot_dendro = linkage(rot_dists, method="centroid")
    rot_clusters = fcluster(rot_dendro, rot_max_deg, criterion="distance")

    # --- 3) Combine clusters
    combined = dist_clusters.astype(np.int64) * 10**6 + rot_clusters.astype(np.int64)
    _, combined_clusters = np.unique(combined, return_inverse=True)

    # --- 4) Aggregate poses per cluster
    cluster_dict = defaultdict(list)
    for idx, cid in enumerate(combined_clusters):
        cluster_dict[cid].append(poses[idx])

    # --- 5) Sort clusters by size (or total score)
    sorted_clusters = sorted(cluster_dict.values(), key=len, reverse=True)

    # --- 6) Build representative cluster outputs
    out_clusters = []
    for cluster in sorted_clusters[:top_k]:
        ts = np.array([T[:3, 3] for T, _, _ in cluster])
        Rs = np.array([T[:3, :3] for T, _, _ in cluster])

        avg_t = np.mean(ts, axis=0)

        # Rotation averaging (simple: pick first and refine)
        R0 = Rs[0]
        R_sum = np.zeros((3, 3))
        for R in Rs:
            R_sum += R
        U, _, Vt = np.linalg.svd(R_sum)
        avg_R = U @ Vt

        out_T = np.eye(4)
        out_T[:3, :3] = avg_R
        out_T[:3, 3] = avg_t * 1000

        out_clusters.append({
            "T": out_T,
            "size": len(cluster),
        })

    return out_clusters

def precompute_ppf_hashtable(obj_path, diameter, model_scale = 0.001, voxel_size=0.005, angle_step_rad=0.05, max_points=1000):
    nn_radius = 2.5 * voxel_size
    distance_step = diameter / 20.0
    #Model Loading and Preprocessing
    mesh = o3d.io.read_triangle_mesh(obj_path)
    pcd = mesh.sample_points_uniformly(number_of_points=10000)
    pcd.scale(model_scale, center=(0,0,0))  # e.g. mm to meters
    
    # Get pts and normals
    pts, nrms = get_pts_and_normals(pcd, voxel_size=voxel_size, nn_radius=nn_radius, max_points=max_points)
    hash_table = defaultdict(list)
    for i in tqdm(range(len(pts)), desc="Building PPF Hash Table"):
        for j in range(len(pts)):
            if i == j:
                continue
            key, alpha_m = compute_ppf(i, j, pts, nrms, distance_step, angle_step_rad)
            hash_table[key].append((i, j, alpha_m))  # Store (ref_idx, alpha_m)

    meta = {
        "angle_step_rad": angle_step_rad,
        "distance_step": distance_step,
        "voxel_size": voxel_size,
        "N": len(pts),
        "nn_radius": 2.5 * voxel_size
    }
    
    return hash_table, pts, nrms, meta

def find_topk_pairs(hash_table, pts_scene, nrms_scene, pts_model, nrms_model, distance_step, angle_step_rad=0.05, stride=10, k=5):
    poses =[]
    for i in range(0, len(pts_scene), stride):
        pose = vote_scene_point_pose(i, pts_scene, nrms_scene, pts_model, nrms_model, hash_table, distance_step=distance_step, angle_step_rad=angle_step_rad, stride=stride)
        poses.extend(pose)
    clustered = cluster_poses(poses, dist_max=0.1, rot_max_deg=20, top_k=k)
    return clustered

def get_topk_poses_ppf(masked_depth, pts_model, nrms_model, hash_table, meta, intr, k=5, stride=20):
    #Build Scene PCD
    masked_depth = replace_zeros_with_nan(masked_depth) / 1000
    o3d_depth = o3d.geometry.Image(masked_depth.astype(np.float32))
    pcd_scene  = pointcloud_from_depth(o3d_depth,  intr)
    if len(pcd_scene.points) < 20:
        return [np.eye(3)]

    pts_scene, nrms_scene = get_pts_and_normals(pcd_scene, voxel_size=meta["voxel_size"], max_points=meta["N"], nn_radius=meta["nn_radius"])
    topk = find_topk_pairs(hash_table, pts_scene, nrms_scene, pts_model, nrms_model, meta["distance_step"], meta["angle_step_rad"], stride=stride, k=k)
    return [c["T"] for c in topk]

#endregion