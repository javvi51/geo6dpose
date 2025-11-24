import os
import glob
import numpy as np
import cv2
from tqdm import tqdm
import argparse
import json
from test_gt_prior import build_target_index

def get_gt_masks(scene_path, image_id):
    """
    Retrieve all masks corresponding to the given object in an image.
    Returns a list (even if there’s just one mask).
    """
    mask_folder = os.path.join(scene_path, "mask_visib")
    mask_paths = sorted(glob.glob(os.path.join(mask_folder, f"{image_id:06d}_*.png")))
    masks = [cv2.imread(m, cv2.IMREAD_GRAYSCALE) for m in mask_paths]

    return masks

def get_bbox(mask):
    ys, xs = np.nonzero(mask)

    if len(xs) == 0 or len(ys) == 0:
        return None  # no foreground

    xmin, xmax = xs.min(), xs.max()
    ymin, ymax = ys.min(), ys.max()

    return int(xmin), int(ymin), int(xmax - xmin), int(ymax - ymin)

def bbox_iou(boxA, boxB):
    # box = [x, y, w, h]
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[0] + boxA[2], boxB[0] + boxB[2])
    yB = min(boxA[1] + boxA[3], boxB[1] + boxB[3])

    interArea = max(0, xB - xA) * max(0, yB - yA)
    if interArea == 0:
        return 0.0

    boxAArea = boxA[2] * boxA[3]
    boxBArea = boxB[2] * boxB[3]

    iou = interArea / float(boxAArea + boxBArea - interArea)
    return iou

def filter_cnos(cnos_tgts, tgt_index, test_folder):
    filtered =[]
    for entry in tqdm(cnos_tgts):
        scene_id, image_id, obj_id = entry["scene_id"], entry["image_id"], entry["category_id"]
        key = (scene_id, image_id)
        if key not in tgt_index or obj_id not in tgt_index[key]:
            continue
        scene_path = os.path.join(test_folder, f"{scene_id:06d}")
        masks = get_gt_masks(scene_path, image_id)
        bboxes = [get_bbox(m) for m in masks]

        for bbox in bboxes:
            if bbox is None:
                continue

            elif all(v == -1 for v in bbox):
                continue  # Skip invalid bbox
            bbox = np.array(bbox)
            bbox[bbox < 0] = 0

            # Filter entry based on bbox IoU with detection
            det_bbox = entry["bbox"]
            iou = bbox_iou(bbox, det_bbox)
            if iou > 0.5:  # IoU threshold
                filtered.append(entry)
                break  # Only need one matching bbox

    return filtered

def parse_args():
    parser = argparse.ArgumentParser(
        description="Post-Processing CNOS results in BOP datasets."
    )
    parser.add_argument(
        "--dataset", type=str, required=True,
        help="Dataset name (e.g., itodd, tless, ycbv)."
    )

    return parser.parse_args()

# Debug placeholder
from types import SimpleNamespace
args = SimpleNamespace(dataset="hb")

if __name__ == "__main__":
    try:
        args = parse_args()
    except:
        pass
    dataset = args.dataset
    test_folder = f"datasets/{dataset}/test"
    if dataset in ("tless", "hb"):
        test_folder = f"datasets/{dataset}/test_primesense"

    with open(f"datasets/{dataset}/test_targets_bop19.json") as f:
        test_tgts = json.load(f)
    tgt_index = build_target_index(test_tgts)

    with open(f"datasets/{dataset}/cnos-fastsam_{dataset}-test.json") as f:
        cnos_tgts = json.load(f)
    
    filtered = filter_cnos(cnos_tgts, tgt_index, test_folder)

    with open(f"datasets/{dataset}/cnos-fastsam_{dataset}-post.json", "w") as f:
        json.dump(filtered, f)
