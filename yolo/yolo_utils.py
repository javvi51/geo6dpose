import os
import yaml
import ast
import json
import shutil
import cv2
import numpy as np
from tqdm import tqdm
from ultralytics import YOLO

def generate_folder_tree(output_dir):
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'images/train'), exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'images/val'), exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'labels/train'), exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'labels_seg/train'), exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'labels/val'), exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'labels_seg/val'), exist_ok=True)

def read_classes_from_txt(txt_path, ignore_classes={}):
    """
    Reads class names from a text file and remaps indices to start from 0 after ignoring specified classes.
    
    :param txt_path: Path to the text file containing class names.
    :param ignore_classes: Set of class indices to ignore.
    :return: Dictionary mapping new class indices to class names.
    """
    class_names = {}
    with open(txt_path, "r") as file:
        for line in file:
            if ":" in line:
                index, name = line.split(":", 1)
                try:
                    index = int(index.strip())
                    name = ast.literal_eval(name.strip())[0]  # Extract string from list
                    if index not in ignore_classes:
                        class_names[index] = name
                except (ValueError, SyntaxError):
                    print(f"Skipping invalid line: {line.strip()}")
    
    return class_names

def generate_yaml(output_path, test_folder=None, class_file=None, ignore_classes={}):
    """
    Generates a YOLO dataset YAML file with remapped class indices.
    
    :param output_path: Path to save the YAML file.
    :param test_folder: Path to the test folder (optional).
    :param class_file: Path to the class file.
    :param ignore_classes: Set of class indices to ignore.
    """
    class_names = read_classes_from_txt(class_file, ignore_classes) if class_file else {}
    remapped_classes = {new_idx: class_names[old_idx] for new_idx, old_idx in enumerate(sorted(class_names.keys()))}
    data = {
        "path": '.',
        "train": "images/train",
        "val": "images/val",
        "test": test_folder if test_folder else "",
        "names": remapped_classes
    }

    # Write to YAML file
    with open(output_path, "w") as yaml_file:
        yaml.dump(data, yaml_file, default_flow_style=False, sort_keys=False)

def decode_coco_rle(size, counts, flat=True):
    """
    Decodes COCO uncompressed RLE to a binary mask.

    Args:
        size (list): [rows, cols]
        counts (list): RLE counts, alternating zeros and ones
        flat (bool): Whether to return a flat array or 2D list

    Returns:
        list: Binary mask as flat or 2D list
    """
    rows, cols = size
    pixel_position = 0

    if flat:
        binary_mask = [0] * (rows * cols)
    else:
        binary_mask = [[0 for _ in range(cols)] for _ in range(rows)]

    i = 0
    while i < len(counts):
        zeros = counts[i]
        ones = counts[i + 1] if i + 1 < len(counts) else 0
        pixel_position += zeros

        while ones > 0:
            row_index = pixel_position % rows
            col_index = (pixel_position - row_index) // rows

            if flat:
                array_index = row_index * cols + col_index
                binary_mask[array_index] = 1
            else:
                binary_mask[row_index][col_index] = 1

            pixel_position += 1
            ones -= 1

        i += 2



    return binary_mask

def convert_bop(bop_path, output_dir, train_val, ignore_classes={}):
    train_pbr_path = os.path.join(bop_path, "train_pbr")
    class_names = read_classes_from_txt('bop_generation/models/class_dict_10.txt', ignore_classes)
    remap_classes = {old_idx: new_idx for new_idx, old_idx in enumerate(sorted(class_names.keys()))}

    # Step 1: Count total annotations for global progress
    total_annotations = 0
    scene_paths = []
    for scene_folder in sorted(os.listdir(train_pbr_path)):
        scene_path = os.path.join(train_pbr_path, scene_folder)
        scene_gt_path = os.path.join(scene_path, "scene_gt_coco.json")
        if not os.path.exists(scene_gt_path):
            continue
        with open(scene_gt_path) as f:
            coco_data = json.load(f)
        total_annotations += len(coco_data["annotations"])
        scene_paths.append((scene_folder, scene_path, coco_data))

    # Step 2: Global progress bar
    with tqdm(total=total_annotations, desc=f"Converting {train_val} annotations") as pbar:
        for scene_folder, scene_path, coco_data in scene_paths:
            image_id_to_filename = {img["id"]: img["file_name"] for img in coco_data["images"]}

            for annotation in coco_data["annotations"]:
                image_id = annotation["image_id"]
                bbox = annotation["bbox"]
                segmentation = annotation["segmentation"]

                # Decode RLE to binary mask
                binary_mask = decode_coco_rle(segmentation["size"], segmentation["counts"], flat=False)
                contours, _ = cv2.findContours(np.array(binary_mask, dtype=np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if len(contours) == 0:
                    pbar.update(1)
                    continue
                contour = max(contours, key=cv2.contourArea)
                polygon = contour.reshape(-1, 2)

                category_id = annotation["category_id"]
                if category_id in remap_classes:
                    new_category_id = remap_classes[category_id]
                    image_filename = image_id_to_filename[image_id]
                    image_width = next(img["width"] for img in coco_data["images"] if img["id"] == image_id)
                    image_height = next(img["height"] for img in coco_data["images"] if img["id"] == image_id)

                    x_min, y_min, box_w, box_h = bbox
                    x_center = (x_min + box_w / 2) / image_width
                    y_center = (y_min + box_h / 2) / image_height
                    norm_width = box_w / image_width
                    norm_height = box_h / image_height

                    yolo_line = f"{new_category_id} {x_center:.6f} {y_center:.6f} {norm_width:.6f} {norm_height:.6f}\n"

                    yolo_filename = scene_folder + '_' + os.path.splitext(image_filename)[0][4:] + ".txt"
                    yolo_filepath = os.path.join(output_dir, 'labels', train_val, yolo_filename)
                    yolo_filepath_seg = os.path.join(output_dir, 'labels_seg', train_val, yolo_filename)
                    image_filename_full = os.path.join(scene_path, image_filename)
                    image_path_out = os.path.join(output_dir, 'images', train_val, scene_folder + '_' + image_filename[4:])
                    
                    shutil.copy(image_filename_full, image_path_out)

                    with open(yolo_filepath, "a") as yolo_file:
                        yolo_file.write(yolo_line)

                    with open(yolo_filepath_seg, "a") as yolo_file:
                        seg_line = " ".join(
                            [str(new_category_id)] +
                            [f"{x / image_width:.6f} {y / image_height:.6f}" for x, y in polygon]
                        ) + "\n"    
                        yolo_file.write(seg_line)

                pbar.update(1)

def load_yolo_model(yolo_weights_path):
    """Load YOLO segmentation model."""
    model = YOLO(yolo_weights_path)
    return model

def perform_yolo_inference(model, image):
    """Perform inference using YOLO segmentation model."""
    results = model.predict(image)
    return results

def yolo_contour_to_mask(points, image_shape=(480, 640)):
    """
    Convert YOLO contour points to a binary mask."""
    points = points.astype(np.int32)
    points = points.reshape((-1, 1, 2))
    mask = np.zeros(image_shape, dtype=np.uint8)
    cv2.fillPoly(mask, [points], color=1)

    return mask
