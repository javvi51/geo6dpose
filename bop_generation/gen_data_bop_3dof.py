import blenderproc as bproc
import numpy as np
import bpy
import random, os

# region functions ############################################

def dump_obj(obj_path, class_dict, mf_pos = (0, 0, 0), mf_rot= (-np.pi/2, 0, 0)):
    """
    Import a obj file, apply a translation and rotation, assign objects to collections,
    and return the overall bounding box of the imported objects along with the list of new objects.
    """
    # Record objects in scene before import
    before_objs = set(bpy.data.objects)
    
    # Import the file
    bpy.ops.wm.obj_import(filepath=obj_path)
    
    # Determine which objects are new
    after_objs = set(bpy.data.objects)
    new_objs = list(after_objs - before_objs)
    
    scene_col = bpy.context.scene.collection
    bproc_objs = bproc.object.get_all_mesh_objects()

    for obj in new_objs:
        obj.select_set(True)
        
        # Determine the collection based on the object's name
        for b_obj in bproc_objs:
            if obj.name == b_obj.get_name():
                break
        # Apply the random transform
        b_obj.set_location(mf_pos)
        b_obj.persist_transformation_into_mesh()
        bpy.ops.object.origin_set(type='ORIGIN_CENTER_OF_VOLUME', center='MEDIAN')
        b_obj.set_rotation_euler(mf_rot)
        b_obj.persist_transformation_into_mesh()
        obj_base_name = obj.name.split('-')[0].split('.')[0]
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
                break
        
        # Update the bounding box to include this object
    
    return new_objs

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

def assign_mat(o):
    # Ensure the object has at least one material slot
    if not o.material_slots:
        mat = bpy.data.materials.new(name="RandomMaterial")
        o.data.materials.append(mat)
    else:
        mat = o.active_material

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

    # Randomize material properties
    bsdf.inputs[0].default_value = (random.random(),  # R
                                    random.random(),  # G
                                    random.random(),  # B
                                    1.0)  # Alpha
    bsdf.inputs[1].default_value = random.random()  # Metallic
    bsdf.inputs[2].default_value = random.random()  # Roughness

def import_random_objs(model_folder, n_objs, class_dict):
    """
    Imports n randomly chosen 3MF files from a folder, allowing duplicates.

    Args:
        model_folder (str): Path to the folder containing .3mf files.
        n_objs (int): Number of objects to import.
        class_dict (dict): Dictionary for class mappings.
        rot_mats (dict): Dictionary with rotation matrices.

    Returns:
        list: List of imported objects.
    """
    # Get all .obj files in the folder
    model_files = [f for f in os.listdir(model_folder) if f.endswith('.obj')]

    if not model_files:
        raise ValueError(f"No .obj files found in {model_folder}")

    objs = []

    for _ in range(n_objs):
        # Randomly pick a file (with replacement, allowing duplicates)
        model_file = random.choice(model_files)
        model_path = os.path.join(model_folder, model_file)

        # Import the object using dump_3mf
        imported_objs = dump_obj(model_path, class_dict)
        bproc_objs = bproc.object.get_all_mesh_objects()
        for obj in imported_objs:
            print(obj.name)
            assign_mat(obj)
            ob_p = bproc.filter.one_by_attr(bproc_objs, "name", obj.name)
            objs.append(ob_p)

    return objs

def select_objs(bproc_objs):
    objs = set(bpy.data.objects)
    for b_obj in bproc_objs:
        for obj in objs:
            if obj.name == b_obj.get_name() and obj.location.z > 0.6:
                obj.select_set(True)
                break

def sample_pose_3dof(obj: bproc.types.MeshObject):
    # Sample the spheres location above the surface
    obj.set_location(bproc.sampler.upper_region(
        objects_to_sample_on=[surface],
        min_height=1,
        max_height=10,
        use_ray_trace_check=False
    ))
    obj.set_rotation_euler((0, 0, random.uniform(0, np.pi * 2)))

def sample_pose_6dof(obj: bproc.types.MeshObject):
    # Sample the spheres location above the surface
    obj.set_location(bproc.sampler.upper_region(
        objects_to_sample_on=[surface],
        min_height=1,
        max_height=10,
        use_ray_trace_check=False
    ))
    obj.set_rotation_euler(np.random.uniform([0, 0, 0], [np.pi * 2, np.pi * 2, np.pi * 2]))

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

#endregion

# region parameters ############################################
runs = 3 #x1000 (through run_loop.sh)
cwd = os.getcwd()

class_dict = read_txt_as_dict('models/class_dict_10.txt')

model_folder = 'models/objects'
output = '../datasets/six_dof/bop_dataset_HR'
mode = '6dof'
roi_blend_name = "ROI2"
scene_path = 'models\lab_scene.blend'
cam_fov = 69.3
#endregion

# region generate data ############################################

bproc.init()
bproc.loader.load_blend(scene_path)
#ROI
other = bproc.object.get_all_mesh_objects()
surface = bproc.filter.one_by_attr(other, "name", roi_blend_name)

#Physics simulation to leave them in table:
surface.enable_rigidbody(False)
#Camera
bproc.camera.set_resolution(1280, 720)
bproc.renderer.set_max_amount_of_samples(20)
bproc.renderer.enable_depth_output(activate_antialiasing=False)

for r in range(runs):
    bproc.utility.reset_keyframes()
    #Insert objs in scene
    n_obj = random.randint(3, 7)
    objs = import_random_objs(os.path.join(model_folder, 'parts'), n_obj, class_dict)
    
    #Insert distractors (class 9 and 10)
    n_obj = random.randint(1, 4)
    objs.extend(import_random_objs(os.path.join(model_folder, 'distractors'), n_obj, class_dict)) 

    # Camera setup
    cam = bpy.context.scene.camera
    
    #Position and rotation randomization
    if mode == '3dof':
        objs = bproc.object.sample_poses_on_surface(objs, surface, sample_pose_3dof, min_distance=0.1, max_distance=1)
        cam.location = (0.5, 0, 1.12)
        cam.rotation_euler = (0, 0, np.pi/2)
    elif mode == '6dof':
        objs = bproc.object.sample_poses_on_surface(objs, surface, sample_pose_6dof, min_distance=0.2, max_distance=1)
        cam.location = (0.97, 0, 1.12)
        cam.rotation_euler = np.deg2rad((random.uniform(25, 55), 0, 90))
    
    for obj in objs:
        # Make the bin object actively participate in the physics simulation (they should fall into the bin)
        obj.enable_rigidbody(active=True)

    #Fit objects in the camera
    bpy.context.view_layer.objects.active = cam
    select_objs(objs)
    cam.data.angle = (cam_fov-5)/180 * np.pi
    bpy.ops.view3d.camera_to_view_selected()
    cam.data.angle = cam_fov/180 * np.pi #intel realsense D435i fov
    cam_pose = bproc.camera.get_camera_pose()
    bproc.camera.add_camera_pose(cam_pose)
    
    # Run the physics simulation for at most 20 seconds
    bproc.object.simulate_physics_and_fix_final_poses(min_simulation_time=2, max_simulation_time=5, check_object_interval=1)

    # Light randomization
    hdri_dir = os.path.join(cwd, 'models')
    haven_hdri_path = bproc.loader.get_random_world_background_hdr_img_path_from_haven(hdri_dir)
    bproc.world.set_world_background_hdr_img(haven_hdri_path)
    
    # enable segmentation masks (per class and per instance)
    bproc.renderer.enable_normals_output()
    bproc.renderer.enable_segmentation_output(map_by=["category_id", "instance", "name"])
    # Render the scene
    data = bproc.renderer.render()

    bproc.writer.write_bop(output, depths = data["depth"], colors = data["colors"], 
                        color_file_format = "JPEG", ignore_dist_thres = 1, target_objects=objs)
    
    output_path = get_output_path(output+ '/train_pbr')

    # Write the rendering into an hdf5 file
    #print('\x1b[6;30;42m' + output_path + '\x1b[0m')
    bproc.writer.write_hdf5(output_path, data)
    #Remove objects to incude new ones
    bproc.object.delete_multiple(objs)
#endregion