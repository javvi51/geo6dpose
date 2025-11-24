import numpy as np
from transformers import AutoModel
from sklearn.decomposition import PCA, IncrementalPCA
import cv2, PIL
import torch
from torch.utils.data import Dataset, DataLoader
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from scipy.spatial.transform import Rotation as R

from core.utils import clean_depth, rot_angle

# region Dinov3 utils
def resize_obj(rgb, mask, depth, bbox, K, im_size= 480, margin=100):
    """
    Rescales the entire image so that the object inside bbox appears at the same
    scale as in template generation, then crops a centered region of size im_size.

    Args:
        rgb: np.ndarray (H, W, 3)
        bbox: (x0, y0, x1, y1) bounding box of the object in pixel coords
        K: (3x3) numpy intrinsics matrix
        im_size: tuple, target DINO input size (same as template rendering)
        margin: pixel margin used in template rendering (same as render_candidates)
    Returns:
        rgb_crop: PIL.Image of cropped and resized image (im_size)
        scale_factor: float (image scaling applied)
        crop_box: (x0_crop, y0_crop, x1_crop, y1_crop) in *scaled image* coords
        K_scaled: (3x3) intrinsics matrix adjusted to scaling
    """

    # 1. Compute bbox size
    x0, y0, w, h = bbox
    obj_diam = max(w, h)

    # 2. Compute target pixel diameter (same as templates)
    target_px_diam = im_size - margin
    scale_factor = target_px_diam / obj_diam

    # 3. Scale entire image
    new_w = int(rgb.shape[1] * scale_factor)
    new_h = int(rgb.shape[0] * scale_factor)
    rgb_scaled = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    mask_scaled = cv2.resize(mask, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    depth_scaled = cv2.resize(depth, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    # 4. Adjust intrinsics for scaled image
    K_scaled = K.copy()
    K_scaled[0, :] *= scale_factor
    K_scaled[1, :] *= scale_factor

    # 5. Compute new bbox in scaled coordinates
    x0_s = int(x0 * scale_factor)
    y0_s = int(y0 * scale_factor)
    w_s = int(w * scale_factor)
    h_s = int(h * scale_factor)
    cx = x0_s + w_s // 2
    cy = y0_s + h_s // 2

    # 6. Crop around object center (square im_size)
    half_w, half_h = im_size // 2, im_size // 2
    x0_crop = max(0, cx - half_w)
    y0_crop = max(0, cy - half_h)
    x1_crop = min(new_w, cx + half_w)
    y1_crop = min(new_h, cy + half_h)

    rgb_crop = rgb_scaled[y0_crop:y1_crop, x0_crop:x1_crop]
    mask_crop = mask_scaled[y0_crop:y1_crop, x0_crop:x1_crop]
    depth_crop = depth_scaled[y0_crop:y1_crop, x0_crop:x1_crop]

    res_utils = {"scale_factor":scale_factor, "K_scaled": K_scaled, "crop_xy": (x0_crop, y0_crop)}

    return rgb_crop, mask_crop, clean_depth(depth_crop), res_utils

@torch.inference_mode()
def get_patch_features(model, image, mask, image_size=480, device="cuda", layer_index=None,
                       pca_components=None, pca_mean=None):
    """
    DINO feature extractor with optional PCA dimensionality reduction.
    
    Args:
        ... (existing args) ...
        pca_components (torch.Tensor, optional): PCA components (eigenvectors) 
                                                 shape [K, D], where K=64 and D
                                                 is the original dimension.
        pca_mean (torch.Tensor, optional): Mean vector of the training data, shape [D].
    """
    def compute_center_mask(mask, patch_size):
        _, H, W = mask.shape
        H_p = H // patch_size
        W_p = W // patch_size

        # Coordinates of patch centers in original resolution
        centers_y = (torch.arange(H_p, device=mask.device) * patch_size + patch_size // 2).clamp(max=H-1)
        centers_x = (torch.arange(W_p, device=mask.device) * patch_size + patch_size // 2).clamp(max=W-1)
        grid_y, grid_x = torch.meshgrid(centers_y, centers_x, indexing='ij')

        mask_patched = mask[0, grid_y, grid_x].unsqueeze(0)
        return mask_patched

    patch_size = model.config.patch_size
    num_register = getattr(model.config, "num_register_tokens", 0)
    mean, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)

    if not isinstance(image, torch.Tensor): #They are cv2
        image = PIL.Image.fromarray(image).convert("RGB")
        img_t = TF.to_tensor(TF.resize(image, (image_size, image_size)))
    else: #During PCA training they are already tensors
        image = image.permute(2, 0, 1)
        img_t = TF.resize(image.float(), (image_size, image_size))

    if not isinstance(mask, torch.Tensor): #They are cv2
        mask = PIL.Image.fromarray(mask).convert("L")
        mask_t = TF.to_tensor(TF.resize(mask, (image_size, image_size))).to(device)
    else: #During PCA training they are already tensors
        if mask.dim() == 2:
            mask = mask.unsqueeze(0) # H x W -> 1 x H x W
        elif mask.dim() == 3 and mask.shape[2] == 1:
            mask = mask.permute(2, 0, 1) # H x W x 1 -> 1 x H x W
        
        mask_t = TF.resize(mask.float(), (image_size, image_size)).to(device)

    mask_t = compute_center_mask(mask_t, patch_size)
    img_t = TF.normalize(img_t, mean, std).unsqueeze(0).to(device, non_blocking=True)

    with torch.inference_mode():
        outputs = model(img_t, output_hidden_states=True)
    selected_hidden_state = (
        outputs.hidden_states[layer_index] if layer_index else outputs.last_hidden_state
    )

    patch_feats = selected_hidden_state[:, 1 + num_register:, :]
    h = w = int((patch_feats.shape[1]) ** 0.5)
    patch_feats = patch_feats[0].T.view(-1, h, w)
    
    # 1. First L2-normalization (as in your original code)
    patch_feats_norm = F.normalize(patch_feats, p=2, dim=0)

    # --- PCA Section ---
    if pca_components is not None and pca_mean is not None:
        
        pca_components = pca_components.to(device)
        pca_mean = pca_mean.to(device)
        
        D, H_patch, W_patch = patch_feats_norm.shape
        
        # Reshape for PCA: [D, H*W] -> [H*W, D]
        feats_flat = patch_feats_norm.view(D, -1).permute(1, 0)
        
        # 2. Apply PCA: (data - mean) @ components.T
        reduced_feats_flat = (feats_flat - pca_mean) @ pca_components.T
        
        # Reshape back: [H*W, K] -> [K, H*W] -> [K, H, W]
        final_feats = reduced_feats_flat.permute(1, 0).view(-1, H_patch, W_patch)
        
        # 3. L2-normalize *after* PCA (standard practice)
        final_feats = F.normalize(final_feats, p=2, dim=0)
        final_dim = final_feats.shape[0]
        
    else:
        # No PCA, use original normalized features
        final_feats = patch_feats_norm
        
    # --- End PCA Section ---

    return final_feats, mask_t

def load_dino(model_path="facebook/dinov3-vits16-pretrain-lvd1689m", device="cuda"):
    model = AutoModel.from_pretrained(model_path)
    model = model.to(device)
    model.eval()  # disable dropout etc.
    return model

def backproject_centers_to_pcd(depth, mask, K, patch_size):
    """
    depth: [H, W]
    mask: [H, W]
    K: (3x3)
    patch_size: int
    """
    H_p = depth.shape[0] // patch_size
    W_p = depth.shape[1] // patch_size
    points_3d = []

    for py in range(H_p):
        for px in range(W_p):
            # Patch center in full-resolution pixel coords
            u = int((px + 0.5) * patch_size)
            v = int((py + 0.5) * patch_size)
            if v >= depth.shape[0] or u >= depth.shape[1]:
                continue
            if mask[v, u] == 0:
                continue
            z = depth[v, u]
            if z <= 0:
                continue
            X = (u - K[0, 2]) * z / K[0, 0]
            Y = (v - K[1, 2]) * z / K[1, 1]
            points_3d.append((X, Y, z, py * W_p + px))

    return np.array(points_3d)

# endregion

#Dense Correspondence of templates

def rotations_to_eulers_deg(Ts):
    """
    Ts: (N,4,4) array of transforms (or (N,3,3) rotations)
    returns: (N,3) array of Euler angles [azimuth (Z), elevation (Y), roll (X)] in degrees
    """
    Ts = np.asarray(Ts)
    if Ts.ndim == 3 and Ts.shape[1:] == (4,4):
        rots = Ts[:, :3, :3]
    elif Ts.ndim == 3 and Ts.shape[1:] == (3,3):
        rots = Ts
    else:
        raise ValueError("Ts must be (N,4,4) or (N,3,3)")

    rot_objs = R.from_matrix(rots)
    # 'zyx' gives rotations as [yaw(Z), pitch(Y), roll(X)] in that order
    eulers = rot_objs.as_euler('zyx', degrees=True)  # shape (N,3)
    # ensure ranges: az in [-180,180), el in [-90,90], roll in [-180,180)
    eulers[:,0] = ((eulers[:,0] + 180) % 360) - 180
    eulers[:,1] = np.clip(eulers[:,1], -90, 90)
    eulers[:,2] = ((eulers[:,2] + 180) % 360) - 180
    # reorder to (az, el, roll)
    return eulers  # columns: [az, el, roll]

def bin_rotations(eulers, n_az=12, n_el=6, n_roll=4):
    """Divide SO(3) into sectors based on Euler angles."""
    az_edges = np.linspace(-180, 180, n_az + 1)
    el_edges = np.linspace(-90, 90, n_el + 1)
    roll_edges = np.linspace(-180, 180, n_roll + 1)

    az_bins = np.clip(np.digitize(eulers[:, 0], az_edges) - 1, 0, n_az - 1)
    el_bins = np.clip(np.digitize(eulers[:, 1], el_edges) - 1, 0, n_el - 1)
    roll_bins = np.clip(np.digitize(eulers[:, 2], roll_edges) - 1, 0, n_roll - 1)

    sector_id = az_bins + n_az * (el_bins + n_el * roll_bins)
    return sector_id

def compute_similarity_scores(p1, m1, p2s, m2s, batch_size=256, device="cuda"):
    """
    Compute dense similarity maps between a scene feature map (p1, m1)
    and multiple template embeddings (p2s, m2s).
    
    Returns:
        scores: (B,) numpy array, mean similarity per template
        sims: (B, N1, N2) torch tensor, full similarity maps
    """
    p1, m1 = p1.to(device), m1.to(device)
    dim = p1.shape[0]
    feat_1 = p1.view(dim, -1).T        # [N1, D]
    mask_1 = (m1.view(-1) > 0.5)       # [N1]

    B = len(p2s)
    scores = np.zeros(B, dtype=np.float32)
    sims_all = []                      # store sims for all batches

    for start in range(0, B, batch_size):
        end = min(start + batch_size, B)

        feat_2s = torch.stack(
            [p2s[i].reshape(dim, -1).to(device) for i in range(start, end)], dim=0
        )                              # [B_batch, D, N2]

        # Compute similarity: [B_batch, N1, N2]
        sims = torch.matmul(feat_1.unsqueeze(0), feat_2s)
        sims_all.append(sims)

        # Mean similarity for quick scoring
        patch_indices_2 = sims.argmax(dim=-1)  # [B_batch, N1]
        sims_best = sims.gather(-1, patch_indices_2.unsqueeze(-1)).squeeze(-1)

        for i in range(end - start):
            m2_flat = m2s[start + i].reshape(-1)
            mask_2 = (m2_flat[patch_indices_2[i]] > 0.5)
            fg_mask = mask_1 & mask_2
            if fg_mask.any():
                scores[start + i] = sims_best[i][fg_mask].mean().item()

        del feat_2s, sims, patch_indices_2, sims_best
        torch.cuda.empty_cache()

    # Concatenate all batches along batch dimension
    sims_all = torch.cat(sims_all, dim=0)  # [B, N1, N2]

    return scores, sims_all

def dense_filtering(
    embeddings,
    p1, m1,
    k=20,
    batch_size=256,
    sigma_deg=30.0,
    device="cuda"
):
    """
    Dense feature-based filtering stage to select top-k template candidates.

    Args:
        embeddings (dict): Template embeddings {"p2", "m2", "pose_angles", "T"}.
        p1, m1 (torch.Tensor): Scene feature map and mask.
        dim (int): Feature dimension.
        k (int): Number of top candidates to return.
        batch_size (int): Batch size for GPU processing.
        sigma_deg (float): Angular smoothing for geometric voting.
        device (str): Compute device ("cuda" or "cpu").

    Returns:
        list[int]: Indices of top-k template candidates.
    """
    p2s = [p.detach().to(device) for p in embeddings["p"]]
    m2s = [m.detach().to(device) for m in embeddings["m"]]

    if len(p2s) == 0:
        return []

    # 1️⃣ Compute dense similarity scores
    scores, _ = compute_similarity_scores(p1, m1, p2s, m2s, batch_size, device)

    # 2️⃣ Geometric voting (pose-smoothing)
    sigma = np.deg2rad(sigma_deg)
    weights = np.exp(- (embeddings["pose_dist"] ** 2) / (2 * sigma ** 2))
    voted_scores = (weights @ scores) / (weights.sum(axis=1) + 1e-8)

    # 3️⃣ Convert rotations to Euler angles
    eulers = rotations_to_eulers_deg(embeddings["T"])

    # 4️⃣ Divide SO(3) space into bins
    sector_id = bin_rotations(eulers)

    # 5️⃣ Pick top-scoring template per sector
    sector_map = {}
    for idx, sid in enumerate(sector_id):
        sector_map.setdefault(int(sid), []).append(idx)

    picked = [max(idxs, key=lambda i: voted_scores[i]) for idxs in sector_map.values()]

    # 6️⃣ Global top-k selection
    topk_idx = sorted(picked, key=lambda i: voted_scores[i], reverse=True)[:k]

    return topk_idx

#Find correspondences between top-k templates and scene
def prepare_template_batches(embeddings, topk_idx, D, device):
    """Pad and batch template points and features to the same length."""
    pts_list, feats_list, valid_mask = [], [], []
    max_Nt = max(len(embeddings["pts"][i]) for i in topk_idx)

    for i in topk_idx:
        pts_i = embeddings["pts"][i]
        if len(pts_i) == 0:
            continue
        idx = torch.as_tensor(pts_i[:, 3], dtype=torch.long, device='cpu')

        # Extract template features at valid points
        f_i = embeddings["p"][i].flatten(1).T[idx].to(device)
        p_i = torch.as_tensor(pts_i[:, :3], dtype=torch.float32, device=device)
        n = f_i.shape[0]

        # Pad to max_Nt
        pad_f = torch.zeros((max_Nt, D), device=device)
        pad_p = torch.zeros((max_Nt, 3), device=device)
        pad_mask = torch.zeros((max_Nt,), dtype=torch.bool, device=device)

        pad_f[:n] = f_i
        pad_p[:n] = p_i
        pad_mask[:n] = True

        feats_list.append(pad_f)
        pts_list.append(pad_p)
        valid_mask.append(pad_mask)

    return (
        torch.stack(feats_list),  # (B, max_Nt, D)
        torch.stack(pts_list),    # (B, max_Nt, 3)
        torch.stack(valid_mask)   # (B, max_Nt)
    )

def mutual_consistency(sim, valid_mask, sim_thres):
    """Perform mutual consistency filtering and return masks + scores."""
    sim_vals_st, sim_idx_st = sim.max(dim=2)
    sim_vals_ts, sim_idx_ts = sim.max(dim=1)
    mask = sim_vals_st > sim_thres
    B, N_s = mask.shape
    mutual_mask = torch.zeros_like(mask)

    for b in range(B):
        idx_scene = torch.nonzero(mask[b]).squeeze(1)
        if len(idx_scene) == 0:
            continue
        ts_idx = sim_idx_st[b, idx_scene]
        ts_valid = valid_mask[b, ts_idx]
        backcheck = sim_idx_ts[b, ts_idx]
        valid = (backcheck == idx_scene) & ts_valid
        mutual_mask[b, idx_scene] = valid

    return mutual_mask, sim_vals_st, sim_idx_st

def score_templates(mutual_mask, sim_vals_st, alpha):
    """Compute ranking scores for each template."""
    N_s = mutual_mask.shape[1]
    vote_ratio = mutual_mask.sum(dim=1).float() / N_s
    mean_conf = (sim_vals_st * mutual_mask).sum(dim=1) / (mutual_mask.sum(dim=1).float() + 1e-8)
    score = alpha * vote_ratio + (1 - alpha) * mean_conf
    return score

def sparse_filtering(embeddings, topk_idx, pts1, p1, device="cuda", sim_thres=0.3, alpha=0.3, k=5):
    """Find top-k candidate templates with 3D-3D correspondences."""

    #Extract scene features from patch tensor p1 using flattened indices in pts1
    pts_idx = torch.as_tensor(pts1[:, 3], dtype=torch.long, device=device)
    feats1 = p1.flatten(1).T[pts_idx].to(device)
    N_s, D = feats1.shape

    feats_temp, pts_temp, valid_mask = prepare_template_batches(embeddings, topk_idx, D, device)

    #Compute similarity
    sim = torch.einsum('sd,btd->bst', feats1, feats_temp)
    sim.masked_fill_(~valid_mask.unsqueeze(1), -1e9)

    mutual_mask, sim_vals_st, sim_idx_st = mutual_consistency(sim, valid_mask, sim_thres)
    score = score_templates(mutual_mask, sim_vals_st, alpha)

    # --- Get top-k templates ---
    topk_scores, topk_sel = torch.topk(score, k=min(k, len(score)))

    all_corrs = []
    for rank_idx, b_idx in enumerate(topk_sel):
        valid_idx = torch.nonzero(mutual_mask[b_idx]).squeeze(1)
        if len(valid_idx) == 0:
            continue

        corr_scene = pts1[:, :3][valid_idx.cpu().numpy()]
        corr_temp = pts_temp[b_idx, sim_idx_st[b_idx, valid_idx]]
        corr_conf = sim_vals_st[b_idx, valid_idx]

        all_corrs.append({
            "T": embeddings["T"][topk_idx[b_idx.item()]],
            "score": topk_scores[rank_idx].item(),
            "corr_scene": corr_scene,
            "corr_temp": corr_temp.cpu().numpy(),
            "corr_conf": corr_conf.cpu().numpy(),
        })

    return all_corrs

# Onboarding
class TemplateDataset(Dataset):
    """A PyTorch Dataset for loading RGB-D template views for PCA training."""
    def __init__(self, views):
        """
        Args:
            views (list): A list of (rgb, depth, T) tuples.
                          We only use the rgb and mask (derived from depth/T).
        """
        self.data = []
        for rgb, depth, mask, T in views:
            self.data.append((rgb, mask))
    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        # Returns (PIL_Image_RGB, PIL_Image_Mask)
        return self.data[idx]

def train_PCA(dino_model, views, K_target, batch_size=32, layer_index=None):
    '''
    Training Incremental PCA for an object given many template views
    Args:
        dino_model: pretrained DINO ViT model
        views: list of (rgb, depth, T) tuples
        K_target: PCA target dimension (e.g., 64)
        batch_size: Number of views to process per DataLoader iteration
    '''
    
    # 1. Create Dataset
    template_dataset = TemplateDataset(views)

    # 2. Create DataLoader
    train_dataloader = DataLoader(
        template_dataset, 
        batch_size=batch_size, 
        shuffle=True, 
        num_workers=4  # Use a few workers for faster loading
    )
    
    # --- PCA Training Loop ---
    pca = IncrementalPCA(n_components=K_target, batch_size=4096)
    dino_model.eval()
    total_samples = 0
    # Iterate over the batches of image/mask pairs
    for batch in train_dataloader:
        images, masks = batch
        batch_features_to_fit = []
        
        for img, msk in zip(images, masks):
            # Extract features
            patch_feats, mask_t= get_patch_features(dino_model, img, msk, layer_index=layer_index)
            
            # --- Feature selection for PCA training ---
            valid_mask = (mask_t.squeeze(0) > 0.5).bool() # Shape [H, W]
            valid_feats = patch_feats[:, valid_mask]
            
            # Move to CPU and convert to NumPy for sklearn
            valid_feats_T = valid_feats.permute(1, 0).cpu().numpy().astype(np.float32)
            
            #if valid_feats_T.shape[0] < K_target:
            #    continue # Not enough samples for a meaningful batch contribution
                
            batch_features_to_fit.append(valid_feats_T)
        
        # Combine all valid features from the current DataLoader batch
        if len(batch_features_to_fit) > 0:
            all_feats_batch = np.concatenate(batch_features_to_fit, axis=0)
            total_samples += all_feats_batch.shape[0]
            # Fit a batch
            pca.partial_fit(all_feats_batch)   

    return (torch.from_numpy(pca.components_).float(), torch.from_numpy(pca.mean_).float())

def precompute_embeddings(dino_model, views, pca_comp=None, pca_mean=None, layer_index=None, im_size=480, device="cuda"):
    embeddings = []
    for rgb, depth, mask, T in views:
        p, m = get_patch_features(dino_model, rgb, mask, device=device, image_size=im_size, 
                                     pca_components=pca_comp, pca_mean=pca_mean, layer_index=layer_index)
        
        embeddings.append((p.cpu(), m.cpu()))

    return embeddings

def gather_data(views, pose_dist, pca, embeddings, layer_index, dino_path, K, patch_size, alpha=30, delta=60):
    
    data = {
        "pca": pca,
        "pose_dist":torch.from_numpy(pose_dist),
        "layer_idx": layer_index,
        "dino_path": dino_path,
        "alpha_delta":(alpha, delta),
        "T": [],
        "p": [],
        "m": [],
        "pts": [],
    }

    for i in range(len(views)):
        data["T"].append(views[i][3])
        data["p"].append(embeddings[i][0])
        data["m"].append(embeddings[i][1])
        data["pts"].append(backproject_centers_to_pcd(views[i][1], views[i][2], K, patch_size))

    data["T"]   = [torch.from_numpy(T) for T in data["T"]]
    data["pts"] = [torch.from_numpy(pts) for pts in data["pts"]]
    return data



