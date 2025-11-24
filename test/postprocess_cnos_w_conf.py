
import cv2
import argparse
import json

def filter_cnos(cnos_tgts, score):
    filtered = []
    for tgt in cnos_tgts:     
        if tgt['score'] > score:
            filtered.append(tgt)

    return filtered

def parse_args():
    parser = argparse.ArgumentParser(
        description="Post-Processing CNOS results in BOP datasets."
    )
    parser.add_argument(
        "--dataset", type=str, required=True,
        help="Dataset name (e.g., itodd, tless, ycbv)."
    )

    parser.add_argument(
        "--score", type=float, default=0.30,
        help="CNOS confidence Score threshold"
    )

    return parser.parse_args()

def plot_cnos_bboxes(image, entry, gt_bbox, color=(0, 255, 0), thickness=2):
    """
    Draw CNOS bounding boxes on the image.

    Args:
        image: HxWx3 numpy array (uint8)
        cnos_entries: list of CNOS predictions, each should have "bbox"
            Format of bbox: [x, y, w, h]
        color: tuple, box color in BGR
        thickness: int, box thickness
        show: bool, whether to display the image using plt.imshow
    Returns:
        img_drawn: image with boxes drawn
    """
    img_drawn = image.copy()


    x, y, w, h = entry["bbox"]
    x1, y1, x2, y2 = int(x), int(y), int(x + w), int(y + h)
    cv2.rectangle(img_drawn, (x1, y1), (x2, y2), color=color, thickness=thickness)
    
    # Optionally, draw object id
    obj_id = entry.get("category_id", None)
    if obj_id is not None:
        cv2.putText(img_drawn, str(obj_id), (x1, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    x, y, w, h = gt_bbox
    x1, y1, x2, y2 = int(x), int(y), int(x + w), int(y + h)
    cv2.rectangle(img_drawn, (x1, y1), (x2, y2), color=(255, 0, 0), thickness=thickness)

    # Convert BGR to RGB for matplotlib
    cv2.imshow('im_box', img_drawn)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    return img_drawn

# Debug placeholder
from types import SimpleNamespace
args = SimpleNamespace(dataset="tless", score=0.5)

if __name__ == "__main__":
    try:
        args = parse_args()
    except:
        pass
    dataset = args.dataset

    with open(f"datasets/{dataset}/cnos-fastsam_{dataset}-test.json") as f:
        cnos_tgts = json.load(f)
    
    filtered = filter_cnos(cnos_tgts, args.score)

    with open(f"datasets/{dataset}/cnos-fastsam_{dataset}-post.json", "w") as f:
        json.dump(filtered, f)
    print(f"[{args.dataset}] CNOS postprocessed successfully")
