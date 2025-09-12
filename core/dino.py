
import numpy as np
from transformers import AutoModel
import cv2, PIL
from tqdm import tqdm 
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF

from core.utils import sample_fibonacci_grid, depth_to_normals_fast

# region Dinov3 utils
def resize_transform(mask_image, image_size=768, patch_size=16):
    w, h = mask_image.size
    h_patches = int(image_size / patch_size)
    w_patches = int((w * image_size) / (h * patch_size))
    return TF.to_tensor(TF.resize(mask_image, (h_patches * patch_size, w_patches * patch_size)))

def embed_real_img_close_view(image, mask, bbox, dino_model, image_size=400):
    image_cv = image[bbox[1]: bbox[1] + bbox[3], bbox[0]: bbox[0] + bbox[2]]
    resize = (image_size - 100, int((image_size - 100) * image_cv.shape[0] / image_cv.shape[1]))
    image_cv = cv2.resize(image_cv, resize, interpolation=cv2.INTER_LINEAR)
    image_cv = cv2.copyMakeBorder(image_cv, 50, 50, 50, 50, cv2.BORDER_CONSTANT, value=0)
    

    mask_cv = mask[bbox[1]: bbox[1] + bbox[3], bbox[0]: bbox[0] + bbox[2]]
    mask_cv = cv2.resize(mask_cv, resize, interpolation=cv2.INTER_LINEAR)
    mask_cv = cv2.copyMakeBorder(mask_cv, 50, 50, 50, 50, cv2.BORDER_CONSTANT, value=0)

    mask_img = PIL.Image.fromarray(mask_cv)

    img = PIL.Image.fromarray(image_cv)
    p1, m1, dim = get_patch_features(dino_model,img, mask_img, image_size=image_size)

    return p1, m1, dim

def load_dinov3(model_path="facebook/dinov3-vits16-pretrain-lvd1689m", device="cuda"):
    model = AutoModel.from_pretrained(model_path)
    model = model.to(device)
    model.eval()  # disable dropout etc.
    return model

def patch_locs(p, patch_size=16):
    # compute 2D patch locations in the image
    n_patches = p.shape[1] * p.shape[2]
    patch_indices = torch.arange(n_patches)
    locs_2d = (torch.stack((patch_indices // p.shape[2],  # row
                                patch_indices % p.shape[2]), # column
                                dim=-1) + 0.5) * patch_size
    return locs_2d.to("cuda")

def get_patch_features(model, image, mask, image_size=400, device="cuda"):

    IMAGENET_MEAN = (0.485, 0.456, 0.406)
    IMAGENET_STD = (0.229, 0.224, 0.225)
    patch_size = model.config.patch_size
    # quantization filter for the given patch size
    patch_quant_filter = torch.nn.Conv2d(1, 1, patch_size, stride=patch_size, bias=False)
    patch_quant_filter.weight.data.fill_(1.0 / (patch_size * patch_size))
    """Return patch features and optional mask for foreground patches."""
    # process image
    image = image.convert('RGB')
    image_resized = resize_transform(image, image_size=image_size, patch_size=patch_size)
    image_resized = TF.normalize(image_resized, mean=IMAGENET_MEAN, std=IMAGENET_STD)
    image_resized = image_resized.unsqueeze(0)

    # forward pass
    batch_size, _, img_height, img_width = image_resized.shape
    num_patches_height, num_patches_width = img_height // patch_size, img_width // patch_size
    num_patches_flat = num_patches_height * num_patches_width

    with torch.inference_mode():
        outputs = model(image_resized.to(device))

    last_hidden_states = outputs.last_hidden_state # [1, 1 + 4 + 256, 384]
    assert last_hidden_states.shape == (batch_size, 1 + model.config.num_register_tokens + num_patches_flat, model.config.hidden_size)

    patch_features_flat = last_hidden_states[:, 1 + model.config.num_register_tokens:, :]
    patch_features = patch_features_flat.unflatten(1, (num_patches_height, num_patches_width))
    patch_features = patch_features.squeeze(0).permute(2, 0, 1)  # [D, H', W'] 
    dim = patch_features.shape[0]
    #print("Patch features shape:", patch_features.shape)  

    mask = mask.split()[-1]
    mask_resized = resize_transform(mask, image_size=image_size, patch_size=patch_size)
    #mask_quantized = patch_quant_filter(mask_resized).squeeze().view(-1).detach().cpu()
    mask_quantized = patch_quant_filter(mask_resized).squeeze().to(device)
    patch_features = F.normalize(patch_features, p=2, dim=0)
    return patch_features, mask_quantized, dim
# endregion

# region Dense Correspondence

def get_topk_poses_dense(p2s, m2s, Rs, p1, m1, dim, k=20, batch_size=256):
    """
    Batched version of get_topk_poses: processes embeddings in chunks to avoid GPU OOM.
    """
    device = p2s.device
    p1.to(device), m1.to(device)

    # Flatten features from real image
    feat_1 = p1.view(dim, -1).T  # [N1, dim]
    mask_1 = (m1.view(-1)> 0.5)  # [N1]

    scores = []

    # Process candidates in batches
    for start in range(0, len(Rs), batch_size):
        end = min(start + batch_size, len(Rs))

        # Stack features for this batch
        feat_2s = torch.stack(
            [p2s[i].reshape(dim, -1).to(device) for i in range(start, end)],
            dim=0
        ) 
        # Batched matmul: [B, N1, N2]
        heatmaps = torch.matmul(feat_1.unsqueeze(0), feat_2s)  

        # Argmax per candidate and per patch
        patch_indices_2 = heatmaps.argmax(dim=-1)  # [B, N1]
        sims = heatmaps.gather(-1, patch_indices_2.unsqueeze(-1)).squeeze(-1)  # [B, N1]

        # Loop inside the batch
        for i in range(end - start):
            m2_flat = m2s[start + i].reshape(-1)          # [N2]
            mask_2 = (m2_flat[patch_indices_2[i]] > 0.5)     # [N1]

            fg_mask = mask_1 & mask_2
            if fg_mask.any():
                score_feat = sims[i][fg_mask].mean().item()
                scores.append({'score': score_feat, 'R': Rs[start + i].cpu().numpy()})

        # Free GPU memory aggressively
        del feat_2s, heatmaps, patch_indices_2, sims
        torch.cuda.empty_cache()

    if not scores:
        return []

    # Top-k selection
    score_feats = np.array([s['score'] for s in scores])
    topk_idx = np.argsort(score_feats)[::-1][:k]
    topk_candidates = [scores[i] for i in topk_idx]

    return topk_candidates

# endregion

# region Onboarding

def compute_depth(mesh_data, K, target_px_diam):
    vertices = mesh_data[0]
    centroid = vertices.mean(axis=0)
    dists = np.linalg.norm(vertices - centroid[None, :], axis=1)
    diam = float(2.0 * dists.max())

    f = (K[0, 0] + K[1, 1]) / 2
    z = (f * diam) / target_px_diam
    return z

def precompute_embeddings(renderer, obj_id, mesh_data, K, dino_model, angle=30, roll=60, im_size=(400, 400), resize=1, mode='rgb'):
        target_px_diam = min(im_size[0], im_size[1]) - 100
        z = compute_depth(mesh_data, K, target_px_diam)

        t_init = np.array([0, 0, z * 1000])
        R_candidates, _ = sample_fibonacci_grid(angle, roll_angle=roll)

        images, depths, rotations = [], [], []
        for R in tqdm(R_candidates, desc=f"Obj [{obj_id}] Rendering"):
            if mode == 'rgb':
                rgb, depth = renderer.render(R, t_init)  # always return both
                new_size = (int(im_size[0] * resize), int(im_size[1] * resize))
                rgb, depth = cv2.resize(rgb, new_size), cv2.resize(depth, new_size)

                images.append(PIL.Image.fromarray(rgb))
                depths.append(depth)
                rotations.append(R)

            elif mode == 'normals':
                _, depth = renderer.render(R, t_init)  # get depth too
                new_size = (int(im_size[0] * resize), int(im_size[1] * resize))
                depth = cv2.resize(depth, new_size)
                normals = depth_to_normals_fast(depth, K)
                normals_img = ((normals + 1) / 2 * 255).astype(np.uint8)
                images.append(PIL.Image.fromarray(normals_img))
                depths.append(depth)
                rotations.append(R)

            elif mode == 'both':
                rgb, depth = renderer.render(R, t_init)
                new_size = (int(im_size[0] * resize), int(im_size[1] * resize))
                rgb, depth = cv2.resize(rgb, new_size), cv2.resize(depth, new_size)
                normals = depth_to_normals_fast(depth, K)
                normals_img = ((normals + 1) / 2 * 255).astype(np.uint8)

                images.append(PIL.Image.fromarray(normals_img))
                depths.append(depth)
                rotations.append(R)

                images.append(PIL.Image.fromarray(rgb))
                depths.append(depth)
                rotations.append(R)

        # ---- Embedding ----
        p2_list, m2_list = [], []
        for i in tqdm(range(len(images)), desc=f"Obj [{obj_id}] Embedding"):
            depth = depths[i]
            mask = np.zeros((images[i].height, images[i].width), dtype=np.uint8)
            mask[depth > 0] = 255
            mask_img = PIL.Image.fromarray(mask)
            

            p2, m2, _ = get_patch_features(dino_model, images[i], mask_img)

            p2_list.append(p2.cpu().numpy())  # store as numpy
            m2_list.append(m2.cpu().detach().numpy())  # store as numpy

        # ---- Pack as arrays ----
        embeddings = {
            "R": torch.from_numpy(np.stack(rotations)),           # [N, 3, 3]
            "p2": torch.from_numpy(np.stack(p2_list)),            # [N, dim, H, W]
            "m2": torch.from_numpy(np.stack(m2_list)),            # [N, H, W]
        }
        return embeddings
        
# endregion

#region Sparse Correspondence
def get_sparse_points(real_rgb, real_mask, renderer, Rs, t_init, dino_model):
    """
    Batched version of get_topk_poses: processes embeddings in chunks to avoid GPU OOM.
    """
    B = len(Rs)
    device = dino_model.device
    p1, m1, dim = get_patch_features(dino_model,real_rgb, real_mask)
    locs2d_1 = patch_locs(p1, patch_size=dino_model.config.patch_size)

    # Flatten features from real image
    feat_1 = p1.view(dim, -1).T  # [N1, dim]
    mask_1 = (m1.view(-1)> 0.5)  # [N1]

    p2s, m2s = [], []
    for R in Rs:
        rgb = renderer.render(R, t_init, depth=False)
        mask = np.zeros((renderer.height, renderer.width), dtype=np.uint8)
        mask[rgb> 0] = 255
        p2, m2, _= get_patch_features(dino_model, rgb, mask)
        p2s.append(p2), m2s.append(m2)
        
    # Stack features for this batch
    feat_2s = torch.stack(
        [p2s[i].reshape(dim, -1).to(device) for i in range(len(Rs))],
        dim=0
    ) 
    # Batched matmul: [B, N1, N2]
    heatmaps = torch.matmul(feat_1.unsqueeze(0), feat_2s)  
    

    # Argmax per candidate and per patch
    patch_indices_2 = heatmaps.argmax(dim=-1)  # [B, N1]
    rows2 = (patch_indices_2 // p2s.shape[3]).float()
    cols2 = (patch_indices_2 % p2s.shape[3]).float()
    locs2d_2s = (torch.stack((rows2, cols2), dim=-1) + 0.5) * dino_model.config.patch_size # [B, N1, 2]

    # masks
    m2s_flat = m2s.reshape(B, -1)     # [B,N2]

    results = []
    for b in range(B):
        m2_sel = m2s_flat[b][patch_indices_2[b]] > 0.5  # [N1]
        sel = mask_1 & m2_sel                          # [N1]
        if sel.any():
            results.append({
                "locs1_fg": locs2d_1[sel],       # [M,2]
                "locs2_fg": locs2d_2s[b, sel],  # [M,2]
            })
    return results
#endregion