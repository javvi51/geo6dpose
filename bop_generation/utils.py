import trimesh
import numpy as np
import cv2, os
import h5py, json

def convert_3mf_to_obj(input_3mf, output_obj, rot_mat):
    # Load the 3MF file using trimesh
    mesh = trimesh.load(input_3mf)
    mesh.apply_scale(0.001)
    #Apply rot transform
    mesh.apply_transform(np.vstack([np.hstack([np.linalg.inv(rot_mat), np.zeros((3,1))]), [0, 0, 0, 1]]))

    # Move the volumetric center of the mesh to the origin
    bbox_center = mesh.bounding_box.centroid  # Or use mesh.centroid
    mesh.apply_translation(-bbox_center)

    mesh.visual = trimesh.visual.ColorVisuals()
    # Export to .obj format
    mesh.export(output_obj)
    print(f"Converted {input_3mf} → {output_obj}")

def get_normal_img(dmap):
    zx = cv2.Sobel(dmap, cv2.CV_64F, 1, 0, ksize=5)
    zy = cv2.Sobel(dmap, cv2.CV_64F, 0, 1, ksize=5)

    #dmap_smoothed = cv2.GaussianBlur(dmap, (5, 5), 0)
    # Compute the gradients
    zx = cv2.Sobel(dmap, cv2.CV_64F, 1, 0, ksize=5)
    zy = cv2.Sobel(dmap, cv2.CV_64F, 0, 1, ksize=5)

    # Clip the gradients to a reasonable range to avoid extreme values
    zx = np.clip(zx, -255, 255)
    zy = np.clip(zy, -255, 255)

    # convert to unit vectors
    normals = np.dstack((-zx, -zy, np.ones_like(dmap)))
    

    # Compute the length of the normal vectors
    length = np.linalg.norm(normals, axis=2)
    length = np.expand_dims(length, axis=2)  # Expand dimensions to match normals shape

    # Avoid division by zero
    length[length == 0] = 1

    # Normalize the normal vectors
    normals = normals / length

    # Offset and rescale values to be in the range [0, 1]
    normals = (normals + 1) / 2

    # Convert to BGR format for saving
    nmap = (normals[:, :, ::-1] * 255).astype(np.uint8)
    return nmap

def load_hdf5_as_dict(file_path):
    """Loads an HDF5 file into a nested dictionary."""
    data_dict = {}

    def recursive_load(hdf_obj, dict_obj):
        """Recursively loads groups and datasets into the dictionary."""
        for key, item in hdf_obj.items():
            if isinstance(item, h5py.Dataset):  # If it's a dataset, load the data
                dict_obj[key] = item[()]  # `item[()]` loads the dataset as NumPy array
            elif isinstance(item, h5py.Group):  # If it's a group, create a nested dictionary
                dict_obj[key] = {}
                recursive_load(item, dict_obj[key])

    with h5py.File(file_path, "r") as hdf:
        recursive_load(hdf, data_dict)

    return data_dict

def load_image(file_path, img_type = "depth"):
    """Loads a image from an HDF5 file and displays it."""
    with h5py.File(file_path, "r") as hdf:
        if img_type in hdf:
            depth_image = hdf[img_type][()]  # Load dataset as NumPy array
            return depth_image
        else:
            raise ValueError(f"Image type '{img_type}' not found in the file.")

def read_txt_as_dict(file_path):
    data_dict = {}
    
    with open(file_path, 'r') as file:
        for line in file:
            if line.strip():  # Ignore empty lines
                key, value = line.split(':')
                key = key.strip().strip("'")  # Remove extra spaces and quotes
                value = eval(value.strip())  # Convert string representation of list to an actual list
                data_dict[key] = value

    return data_dict

def convert_all_3mf_to_obj(model_folder, rot_mats, class_dict):
    """
    Convert all 3MF files in the input folder to OBJ format.
    """
    for class_id, names in class_dict.items():
        for name_id in names:
            rot_mat = rot_mats[name_id]
            rot_mat_np = np.array(rot_mat) 
            
            for filename in os.listdir(model_folder):
                if filename == name_id + ".3mf":
                    input_file = os.path.join(model_folder, filename)
                    output_file = os.path.join(model_folder, filename.replace(".3mf", ".obj"))
                    convert_3mf_to_obj(input_file, output_file, rot_mat_np)

def draw_axis(img, R, t, K, dist_coeffs):
    # Define 3D points of the coordinate axes
    axis_length = 100  # Length of the axis lines
    axis_points = np.float32([
        [axis_length, 0, 0], 
        [0, axis_length, 0], 
        [0, 0, axis_length], 
        [0, 0, 0]
    ]).reshape(-1, 3)

    # Project 3D points to image plane
    img_points, _ = cv2.projectPoints(axis_points, R, t, K, dist_coeffs)
    img_points = img_points.astype(int)

    # Draw the axes on the image
    origin = tuple(img_points[3].ravel())
    img = cv2.line(img, origin, tuple(img_points[0].ravel()), (0, 0, 255), 10)  # X-axis in red
    img = cv2.line(img, origin, tuple(img_points[1].ravel()), (0, 255, 0), 10)  # Y-axis in green
    img = cv2.line(img, origin, tuple(img_points[2].ravel()), (255, 0, 0), 10)  # Z-axis in blue
    return img

def draw_bounding_boxes(image, bbox, color=(0, 255, 0), thickness=2):
    """
    Draws bounding boxes on an image.

    Parameters:
        image (numpy.ndarray): Input image (BGR format).
        bbox_list (list): List of bounding boxes in (x, y, w, h) format.
        color (tuple): Color of the bounding box (default: green).
        thickness (int): Thickness of the bounding box lines.

    Returns:
        image_with_boxes (numpy.ndarray): Image with bounding boxes drawn.
    """
    x, y, w, h = bbox  # Extract bounding box coordinates
    cv2.rectangle(image, (x, y), (x + w, y + h), color, thickness)

    return image

def visualize_axis_and_bbox(image_path, i, DIR, axis = True, bbox = True):
    # Camera intrinsics
    with open(os.path.join(DIR, 'scene_camera.json'), 'r') as file:
        data =  json.load(file)
    a = data[str(i)]
    flattened_K = a['cam_K']
    K = np.array([
        flattened_K[0:3],
        flattened_K[3:6],
        flattened_K[6:9]
    ])

    # Distortion coefficients (assuming no distortion)
    dist_coeffs = np.zeros((4, 1))

    # Load the image
    img = cv2.imread(image_path)

    with open(os.path.join(DIR, 'scene_gt.json'), 'r') as file:
        data =  json.load(file)

    with open(os.path.join(DIR, 'scene_gt_info.json'), 'r') as file:
        data2 =  json.load(file)

    for o in range(len(data[str(i)])):
        if data[str(i)][o]["obj_id"] not in {0, 9, 10}:
            # Rotation matrix
            flattened_R = data[str(i)][o]['cam_R_m2c']
            R = np.array([
                flattened_R[0:3],
                flattened_R[3:6],
                flattened_R[6:9]
            ])

            # Translation vector
            t = np.array(data[str(i)][o]['cam_t_m2c'])

            # Convert rotation matrix to rotation vector
            rvec, _ = cv2.Rodrigues(R)

            # Draw the axis on the image
            if axis:
                img_with_axis = draw_axis(img, rvec, t, K, dist_coeffs)
            bbox = data2[str(i)][o]['bbox_visib']
            if bbox:
                img_with_axis = draw_bounding_boxes(img_with_axis, bbox)
    # Save and display the image
    #cv2.imwrite('image_with_axis.jpg', img_with_axis)
    cv2.imshow('Image with Axis', img_with_axis)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

###### Usage Examples ################################
#region Convert 3MF to OBJ:
'''models_path = 'bop_generation/models'
class_dict = read_txt_as_dict(models_path + '/class_dict_10.txt')
json_path = os.path.join(models_path, 'objects/rot_matrices.json')
with open(json_path, "r") as f:
    rot_mats = json.load(f)
convert_all_3mf_to_obj(models_path + '/objects/parts', rot_mats, class_dict)
convert_all_3mf_to_obj(models_path + '/objects/distractors', rot_mats, class_dict)
'''

#endregion

#region Load HDF5 file and extract depth and normal images
'''file_path = "test/train_pbr/000000/hdf5/000000/0.hdf5" 
depth = load_image(file_path, "depth")
normal1 = load_image(file_path, "normals")
hdf5_data = load_hdf5_as_dict(file_path)'''
#endregion

#region Visualize sample
i=0
DIR = 'datasets/six_dof/test/train_pbr/000000'
image_path = os.path.join(DIR, f'rgb/00000{i}.jpg')
visualize_axis_and_bbox(image_path, i, DIR)

#endregion
