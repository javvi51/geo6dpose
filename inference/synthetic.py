#Debugging
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

#Imports
import numpy as np
import cv2
import json, pickle

from core.rendering import OffscreenRenderer, composite_renderings_on_img
from core.utils import compute_t_init
from core.dino import load_dinov3, embed_real_img_close_view, get_topk_poses_dense
from core.icp_refiner import icp_refine_from_zbuffer
from yolo.yolo_utils import load_yolo_model, perform_yolo_inference, yolo_contour_to_mask


if __name__ == "__main__":
    # region Load Input and models
    image_path = "datasets/six_dof/bop_dataset_HR/train_pbr/000000/rgb/000000.jpg"
    image = cv2.imread(image_path)
    composite_img = image.copy()

    depth_path = "datasets/six_dof/bop_dataset_HR/train_pbr/000000/depth/000000.png"
    depth = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)

    cam_gt_path = "datasets/six_dof/bop_dataset_HR/train_pbr/000000/scene_camera.json"   
    with open(cam_gt_path) as f:
        cam_data = json.load(f)
        K = cam_data['0']['cam_K']
        K = np.array(K).reshape(3, 3)

    model3D_folder = 'bop_generation/models/objects'
    renderer = OffscreenRenderer(K, image.shape[1], image.shape[0])
    dino_model = load_dinov3()
    # endregion

    # region YOLO segmentation
    yolo_model = load_yolo_model("runs/segment/train6/weights/best.pt")
    yolo_result = perform_yolo_inference(yolo_model, image)[0]
    boxes = yolo_result.boxes.cpu().numpy()
    obj_ids = set(boxes.cls)

    # endregion

    # region Onboarding objects
    for class_id in obj_ids:
        # Load Precomputed embeddigs of renderings from many poses
        embeddings = []
        with open(os.path.join(model3D_folder, f'embed_{class_id:02d}.pkl'), 'rb') as f:
            embeddings.append(pickle.load(f))
    # endregion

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
        
    cv2.imshow("Refined Prediction", composite_img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    renderer.cleanup()