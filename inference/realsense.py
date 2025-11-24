import pyrealsense2 as rs
import numpy as np
import cv2
import os
import pickle

from core.rendering import OffscreenRenderer, composite_renderings_on_img
from core.utils import compute_t_init
from core.dino import load_dinov3, embed_real_img_close_view, get_topk_poses_dense
from core.pcd_registration import icp_refine_from_zbuffer
from yolo.yolo_utils import load_yolo_model, perform_yolo_inference, yolo_contour_to_mask

def get_rs_K(pipe):
    frames = pipe.wait_for_frames()
    aligned_frames = align.process(frames)  # Align frames
    color_frame = aligned_frames.get_color_frame()

    intrinsics = color_frame.profile.as_video_stream_profile().get_intrinsics()
    K = np.array([
        [intrinsics.fx, 0, intrinsics.ppx],
        [0, intrinsics.fy, intrinsics.ppy],
        [0, 0, 1]
    ])
    return K

# region Onboarding objects
model3D_folder = 'bop_generation/models/objects'
obj_ids = [0, 1, 2, 3, 4]
for class_id in obj_ids:
    # Load Precomputed embeddigs of renderings from many poses
    embeddings = []
    with open(os.path.join(model3D_folder, f'embed_{class_id:02d}.pkl'), 'rb') as f:
        embeddings.append(pickle.load(f))
# endregion


pipe = rs.pipeline()
cfg = rs.config()
im_size = (640, 480)
cfg.enable_stream(rs.stream.color, im_size[0], im_size[1], rs.format.bgr8, 30)
cfg.enable_stream(rs.stream.depth, im_size[0], im_size[1], rs.format.z16, 30)

pipe.start(cfg)
align = rs.align(rs.stream.color)

# Paths to models and input
yolo_model = load_yolo_model("runs/segment/train6/weights/best.pt")
dino_model = load_dinov3()

# Get Intrinsics from first frame and load renderer
K = get_rs_K(pipe)
renderer = OffscreenRenderer(K, im_size[0], im_size[1])


while True:
    frames = pipe.wait_for_frames()
    aligned_frames = align.process(frames)  # Align frames
    depth_frame = aligned_frames.get_depth_frame()
    color_frame = aligned_frames.get_color_frame()

    depth = np.asanyarray(depth_frame.get_data())
    image = np.asanyarray(color_frame.get_data())

    composite_img = image.copy()

    # YOLO inference 
    yolo_result = perform_yolo_inference(yolo_model, image)[0]
    boxes = yolo_result.boxes.cpu().numpy()

    # region Dino Correspondence
    for i in range(len(boxes.cls)):
        obj_path = os.path.join(model3D_folder, f"obj_{i:02d}.obj")
        mesh_data = renderer.load_object(obj_path)
        diameter = ...
        yolo_mask = yolo_contour_to_mask(yolo_result.masks.xy[i], image.shape[:2])
        bbox = boxes[i].astype(int) #<-- Probably requires conversion

        # Compute t_init
        bbox_center = (int(bbox[0] + bbox[2]/ 2), int(bbox[1] + bbox[3]/ 2))
        t_init = compute_t_init(depth, bbox_center, diameter, K)

        # (Online) Embedding of the image close view
        p1, m1, dim, locs2d_1 = embed_real_img_close_view(image, yolo_mask, bbox, dino_model)

        # (Online) Find top-k similar embeddings
        topk_candidates = get_topk_poses_dense(embeddings, p1, m1, dim, k=10)

        # ICP Alignment
        masked_depth = cv2.bitwise_and(depth, depth, mask=yolo_mask)
        T_refined = icp_refine_from_zbuffer(renderer, K, masked_depth, topk_candidates, t_init)
        R_refined, t_refined = T_refined[:3,:3], T_refined[:3, 3]

        # Composite image
        composite_img = composite_renderings_on_img(composite_img, R=R_refined, t=t_refined, K=K, mesh_data=mesh_data, renderer=renderer)
    #endregion

    #cv2.imshow('rgb', color_img)
    if cv2.waitKey(1)==ord('q'):
        break

pipe.stop()