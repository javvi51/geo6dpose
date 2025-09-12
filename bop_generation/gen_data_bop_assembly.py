import blenderproc as bproc
import numpy as np
import bpy
import random, os
import mathutils
import math
import glob
import json

# region functions ############################################
def pick_random_assemblies(dataset_folder, n_assemblies):
    """
    Randomly pick n_assemblies from the dataset_folder.
    Returns a list of (3mf_path, json_path) tuples.
    """
    # Find all .3mf files and get their base names (without extension)
    mf_files = glob.glob(os.path.join(dataset_folder, "*.3mf"))
    base_names = [os.path.splitext(os.path.basename(f))[0] for f in mf_files]
    # Shuffle and pick n_assemblies
    random.shuffle(base_names)
    selected = base_names[:n_assemblies]

    # Build full paths for both .3mf and .json
    assemblies = []
    for name in selected:
        mf_path = os.path.join(dataset_folder, f"{name}.3mf")
        json_path = os.path.join(dataset_folder, f"{name}.json")
        if os.path.exists(mf_path) and os.path.exists(json_path):
            assemblies.append((mf_path, json_path))
        else:
            print(f"Warning: Missing files for assembly {name}")

    return assemblies

def update_global_bbox(obj, min_corner, max_corner):
    """
    Update the current bounding box (min_corner, max_corner) to include the given object's global bounding box.
    """
    # Compute global coordinates for each corner of the object's local bounding box
    global_bbox = [obj.matrix_world @ mathutils.Vector(corner) for corner in obj.bound_box]
    
    for corner in global_bbox:
        min_corner.x = min(min_corner.x, corner.x)
        min_corner.y = min(min_corner.y, corner.y)
        min_corner.z = min(min_corner.z, corner.z)

        max_corner.x = max(max_corner.x, corner.x)
        max_corner.y = max(max_corner.y, corner.y)
        max_corner.z = max(max_corner.z, corner.z)
    
    return min_corner, max_corner

def aabb_collision(bbox1, bbox2):
    """
    Check if two axis-aligned bounding boxes (each given as a tuple (min_corner, max_corner)) collide.
    """
    (min1, max1) = bbox1
    (min2, max2) = bbox2
    # Overlap on all three axes means collision
    return (min1.x <= max2.x and max1.x >= min2.x and
            min1.y <= max2.y and max1.y >= min2.y and
            min1.z <= max2.z and max1.z >= min2.z)

def convert_to_bproc(obj):
    bproc_objs = bproc.object.get_all_mesh_objects()
    for b_obj in bproc_objs:
        if obj.name == b_obj.get_name():
            break
    return b_obj

def dump_3mf(mf_path, rot_mats, class_dict, mf_pos = (0, 0, 0), mf_rot= (0, 0, 0)):
    """
    Import a 3MF file, apply a translation and rotation, assign objects to collections,
    and return the overall bounding box of the imported objects along with the list of new objects.
    """
    # Record objects in scene before import
    before_objs = set(bpy.data.objects)
    
    # Import the file
    bpy.ops.import_mesh.threemf(filepath=mf_path)
    
    # Determine which objects are new
    after_objs = set(bpy.data.objects)
    new_objs = list(after_objs - before_objs)
    
    # Initialize bbox for this import
    min_corner = mathutils.Vector((float('inf'), float('inf'), float('inf')))
    max_corner = mathutils.Vector((float('-inf'), float('-inf'), float('-inf')))
    
    scene_col = bpy.context.scene.collection
    b_objs = []
    rot_mat2 = mathutils.Euler(mf_rot).to_matrix()
    for obj in new_objs:
        bpy.ops.object.select_all(action='DESELECT')
        obj.select_set(True)
        b_obj = convert_to_bproc(obj)
        b_objs.append(b_obj)

        #Adjust its rotation acc. to json
        rot_mat = np.array(rot_mats[obj.name.split('.')[0]])
        b_obj.set_rotation_mat(rot_mat)
        bpy.ops.object.transform_apply(location=False, rotation=True, scale=False)
        
        
        # Apply the random transform
        rot_mat1 = np.linalg.inv(rot_mat)
        rot_mat1 = mathutils.Matrix(rot_mat1)
        rot_mat_combined = rot_mat2 @ rot_mat1
        b_obj.set_location(mf_pos)
        b_obj.set_rotation_mat(rot_mat_combined)
        
        # Determine the collection based on the object's name
        obj_base_name = obj.name.split('-')[0]
        for class_name, instances in class_dict.items():
            if obj_base_name in instances:
                if class_name not in bpy.data.collections:
                    collection = bpy.data.collections.new(class_name)
                    scene_col.children.link(collection)
                else:
                    collection = bpy.data.collections[class_name]
                
                if obj.name not in collection.objects:
                    b_obj.set_cp("category_id", int(class_name))
                    b_obj.set_cp("instance", len(collection.objects))
                    collection.objects.link(obj)
                    scene_col.objects.unlink(obj)
                if int(class_name) < 9:
                    assign_mat(obj)
                else:
                    assign_mat(obj, metallic=True)
    
    for obj in new_objs:
        bpy.ops.object.select_all(action='DESELECT')
        obj.select_set(True)
        bpy.ops.object.origin_set(type='ORIGIN_CENTER_OF_VOLUME', center='MEDIAN')
        min_corner, max_corner = update_global_bbox(obj, min_corner, max_corner)
    return min_corner, max_corner, new_objs

def import_assemblies(mf_list, roi_dict, class_dict, max_attempts=10):
    """
    For each 3MF file (with a desired number of instances), try to place it randomly within the ROI.
    Check that its bounding box does not collide with already placed objects.
    If a collision is detected, remove the new objects and try a new random placement.
    """
    placed_bboxes = []  # List of bounding boxes (tuples of (min_corner, max_corner)) of already placed objects.
    objs = []  # List of all objects placed in the scene.
    for i in range(len(mf_list)):
        placed = False
        attempts = 0
        while not placed and attempts < max_attempts:
            attempts += 1
            # Generate a random position within the ROI using uniform (continuous) values.
            mf_pos = (
                random.uniform(roi_dict['x'][0], roi_dict['x'][1]),
                random.uniform(roi_dict['y'][0], roi_dict['y'][1]),
                random.uniform(roi_dict['z'][0], roi_dict['z'][1])
            )
            # Generate a random rotation (converted to radians)
            mf_rot = (
                math.radians(random.uniform(roi_dict['x_rot'][0], roi_dict['x_rot'][1])),
                math.radians(random.uniform(roi_dict['y_rot'][0], roi_dict['y_rot'][1])),
                math.radians(random.uniform(roi_dict['z_rot'][0], roi_dict['z_rot'][1]))
            )
            
            # Import the 3MF file and get its bounding box and the new objects list.
            mf_path, json_path = mf_list[i]
            with open(json_path, 'r') as f:
                rot_mats = json.load(f)
            new_min, new_max, new_objs = dump_3mf(mf_path, rot_mats, class_dict, mf_pos, mf_rot)
            # Check for collisions with every previously placed object's bounding box.
            collision = False
            for bbox in placed_bboxes:
                if aabb_collision((new_min, new_max), bbox):
                    collision = True
                    break
            
            if collision:
                # Remove the newly imported objects to avoid cluttering the scene.
                for obj in new_objs:
                    bpy.data.objects.remove(obj, do_unlink=True)
                # Try again with a new random transform.
            else:
                # No collision – store the new bounding box and exit the loop.
                placed_bboxes.append((new_min, new_max))
                placed = True
                objs.extend(new_objs)
        
        if not placed:
            print(f"Could not place {mf_path} instance without collision after {attempts} attempts")
    return objs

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

def select_objs(objs):
    for obj in objs:
        if obj.location.z > 0.6:
            obj.select_set(True)

def get_output_path(base_dir):
    existing_folders = sorted([f for f in os.listdir(base_dir) if f.isdigit()])
    if existing_folders:
        last_folder = existing_folders[-1]  # Get the last created folder
        folder_index = int(last_folder)
    else:
        folder_index = 0  # Start from folder 000000

    folder_path = os.path.join(base_dir, f"{folder_index:06d}", 'depth')
    last = len(os.listdir(folder_path)) - 1
    return os.path.join(os.path.join(base_dir, f"{folder_index:06d}", 'hdf5'), f"{last:06d}")

def assign_mat(o, metallic=False):
    # Ensure the object has at least one material slot
    mat = bpy.data.materials.new(name="RandomMaterial")
    #o.data.materials.append(mat)
    
    # Randomize material properties
    mat.use_nodes = True
    # Get the node tree and the Principled BSDF node
    nodes = mat.node_tree.nodes
    bsdf = nodes.get("Principled BSDF")
    if not bsdf:
        # Create a Principled BSDF node if it doesn't exist
        bsdf = nodes.new(type="ShaderNodeBsdfPrincipled")
        output = nodes.get("Material Output")
        if output:
            mat.node_tree.links.new(bsdf.outputs["BSDF"], output.inputs["Surface"])
    if metallic:
        bsdf.inputs[1].default_value = 1.0
        bsdf.inputs[2].default_value = 0.5
        bsdf.inputs[0].default_value = (0.5, 0.5, 0.5, 1.0)
    else:
        # Randomize material properties
        bsdf.inputs[0].default_value = (random.random(),  # R
                                        random.random(),  # G
                                        random.random(),  # B
                                        1.0)  # Alpha
        bsdf.inputs[1].default_value = random.random()  # Metallic
        bsdf.inputs[2].default_value = random.random()  # Roughness
    # Assign material to object
    o.data.materials.clear()
    o.data.materials.append(mat)
#endregion

# region parameters ############################################
runs = 3#x1000 (through run_loop.sh)
cwd = os.getcwd()

class_dict = read_txt_as_dict('models/class_dict_10.txt')

dataset_folder = '../datasets/assemblies/mf_dataset'
output = '../datasets/assemblies/bop_dataset'
scene_path = 'models/lab_scene.blend'
cam_fov = 69.3
#endregion

# region generate data ############################################

bproc.init()
bproc.loader.load_blend(scene_path)
#ROI
bpy.data.objects["yumi"].hide_render = True
roi_dict = {'x': [0.3, 0.6], 'y': [-0.25, 0.25], 'z': [0.7, 0.71],
            'x_rot': [-0.1, 0.1], 'y_rot': [-0.1, 0.1], 'z_rot': [0, 360]}

#Camera
bproc.camera.set_resolution(640, 480)
bproc.renderer.set_max_amount_of_samples(30)
bproc.renderer.enable_depth_output(activate_antialiasing=False)

for r in range(runs):
    bproc.utility.reset_keyframes()
    #Insert objs in scene
    n_ass = random.randint(1, 2)
    ass_list = pick_random_assemblies(dataset_folder, n_ass)
    objs= import_assemblies(ass_list, roi_dict, class_dict)

    # Camera setup
    cam = bpy.context.scene.camera
    cam.location = (0.5, 0, 1.12)
    cam.rotation_euler = (0, 0, np.pi/2)

    #Fit objects in the camera
    bpy.context.view_layer.objects.active = cam
    select_objs(objs)
    cam.data.angle = (cam_fov-5)/180 * np.pi
    bpy.ops.view3d.camera_to_view_selected()
    cam.data.angle = cam_fov/180 * np.pi #intel realsense D435i fov
    cam_pose = bproc.camera.get_camera_pose()
    bproc.camera.add_camera_pose(cam_pose)

    # Light randomization
    hdri_dir = os.path.join(cwd, 'models')
    haven_hdri_path = bproc.loader.get_random_world_background_hdr_img_path_from_haven(hdri_dir)
    bproc.world.set_world_background_hdr_img(haven_hdri_path)
    
    # enable segmentation masks (per class and per instance)
    bproc.renderer.enable_normals_output()
    bproc.renderer.enable_segmentation_output(map_by=["category_id", "instance", "name"])
    # Render the scene
    data = bproc.renderer.render()

    b_objs =[]
    for obj in objs:
        b_objs.append(convert_to_bproc(obj))

    bproc.writer.write_bop(output, depths = data["depth"], colors = data["colors"], 
                       color_file_format = "JPEG", ignore_dist_thres = 1, target_objects=b_objs)
    
    output_path = get_output_path(output+ '/train_pbr')

    # Write the rendering into an hdf5 file
    #print('\x1b[6;30;42m' + output_path + '\x1b[0m')
    bproc.writer.write_hdf5(output_path, data)
    #Remove objects to incude new ones
    bproc.object.delete_multiple(b_objs)
#endregion