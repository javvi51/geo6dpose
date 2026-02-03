
import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from OpenGL.GL import *
import glfw
import numpy as np
import cv2
import time
import json
from plyfile import PlyData
from core.utils import sample_fibonacci_grid, clean_depth, pose_dist

#region OpenGL Mesh Setup and Rendering
class OffscreenRenderer:
    def __init__(self, K, width=640, height=480):
        self.width = width
        self.K = K
        self.height = height
        self._init_glfw()
        self.near = 0.01
        self.far = 1000
        self.fbo, self.color_tex, self.depth_rb = self._init_opengl()
        self.uvs = None
        self.texture = None

    def _init_glfw(self):
        if not glfw.init():
            raise RuntimeError("Failed to initialize GLFW")

        # Create hidden window
        glfw.window_hint(glfw.VISIBLE, glfw.FALSE)
        window = glfw.create_window(self.width, self.height, "Offscreen", None, None)
        if not window:
            time.sleep(0.2)
            window = glfw.create_window(self.width, self.height, "Offscreen", None, None)
            
            if not window:
                glfw.terminate()
                raise RuntimeError("Failed to create GLFW window")

        glfw.make_context_current(window)

    def _init_opengl(self):
        # -------- Set up FBO -------- #
        fbo = glGenFramebuffers(1)
        glBindFramebuffer(GL_FRAMEBUFFER, fbo)

        # Color texture
        color_tex = glGenTextures(1)
        glBindTexture(GL_TEXTURE_2D, color_tex)
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB, self.width, self.height, 0, GL_RGB, GL_UNSIGNED_BYTE, None)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, color_tex, 0)

        # Depth renderbuffer
        depth_rb = glGenRenderbuffers(1)
        glBindRenderbuffer(GL_RENDERBUFFER, depth_rb)
        glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH_COMPONENT, self.width, self.height)
        glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, depth_rb)

        # Check FBO
        if glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE:
            raise RuntimeError("Framebuffer not complete")

        # -------- Global GL state (set once) -------- #
        glMatrixMode(GL_PROJECTION)
        glLoadIdentity()
        self._set_projection_from_K()

        glEnable(GL_COLOR_MATERIAL)
        glColorMaterial(GL_FRONT_AND_BACK, GL_AMBIENT_AND_DIFFUSE)
        glEnable(GL_NORMALIZE)
        glClearColor(0.1, 0.1, 0.1, 1.0)
        glEnable(GL_DEPTH_TEST)
        glEnable(GL_LIGHTING)

        # Static lights (fill + back)
        glEnable(GL_LIGHT1)
        glLightfv(GL_LIGHT1, GL_POSITION, [-2.0, 1.0, 1.0, 0.0])
        glLightfv(GL_LIGHT1, GL_DIFFUSE, [0.4, 0.4, 0.4, 1.0])
        glLightfv(GL_LIGHT1, GL_SPECULAR, [0.2, 0.2, 0.2, 1.0])
        glLightfv(GL_LIGHT1, GL_AMBIENT, [0.05, 0.05, 0.05, 1.0])

        glEnable(GL_LIGHT2)
        glLightfv(GL_LIGHT2, GL_POSITION, [0.0, 2.0, -2.0, 0.0])
        glLightfv(GL_LIGHT2, GL_DIFFUSE, [0.3, 0.3, 0.3, 1.0])
        glLightfv(GL_LIGHT2, GL_SPECULAR, [0.4, 0.4, 0.4, 1.0])
        glLightfv(GL_LIGHT2, GL_AMBIENT, [0.0, 0.0, 0.0, 1.0])

        return fbo, color_tex, depth_rb

    def _set_projection_from_K(self):
        fx, fy = self.K[0, 0], self.K[1, 1]
        cx, cy = self.K[0, 2], self.K[1, 2]

        glMatrixMode(GL_PROJECTION)
        glLoadIdentity()

        # Compute OpenGL frustum params from intrinsics
        left   = -cx * self.near / fx
        right  = (self.width - cx) * self.near / fx
        bottom = -(self.height - cy) * self.near / fy
        top    = cy * self.near / fy
        glFrustum(left, right, bottom, top, self.near, self.far)

    def _set_modelview_from_RT(self, R_cv, t_cv):
        glMatrixMode(GL_MODELVIEW)
        glLoadIdentity()

        # Convert t from mm to meters
        t_cv = np.array(t_cv, dtype=np.float32) / 1000.0
        R_cv = np.array(R_cv, dtype=np.float32)

        # OpenCV uses +Z forward, +Y down
        # OpenGL uses -Z forward, +Y up

        # Define conversion matrix from OpenCV to OpenGL
        # This flips Y and Z axes
        flip = np.diag([1, -1, -1])
        R_gl = flip @ R_cv
        t_gl = flip @ t_cv

        # Build the 4x4 world-to-camera matrix
        M = np.eye(4, dtype=np.float32)
        M[:3, :3] = R_gl
        M[:3, 3] = t_gl

        glLoadMatrixf(M.T)
        return R_gl, t_gl
    
    def _draw_obj(self):
        if self.texture is not None:
            if hasattr(self, "_tex_id"):
                glDeleteTextures([self._tex_id])
                del self._tex_id

            glEnable(GL_TEXTURE_2D)
            self._tex_id = glGenTextures(1)
            glBindTexture(GL_TEXTURE_2D, self._tex_id)
            glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB, self.texture.shape[1], self.texture.shape[0], 0,
                        GL_RGB, GL_UNSIGNED_BYTE, self.texture)
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
            glBegin(GL_TRIANGLES)

            for i, face in enumerate(self.faces):
                glNormal3fv(self.normals[i])
                for idx in face:
                    u, v = self.uvs[idx]
                    glTexCoord2f(u, 1.0 - v)  # OpenGL origin is bottom-left
                    glVertex3fv(self.vertices[idx])
            glEnd()
            glDisable(GL_TEXTURE_2D)

        else:
            glBegin(GL_TRIANGLES)
            for i, face in enumerate(self.faces):
                glNormal3fv(self.normals[i])
                for idx in face:
                    if self.colors is not None:
                        # PLY colors are usually 0–255 uint8
                        glColor3ubv(self.colors[idx])
                    else:
                        # fallback to default gray
                        glColor3f(0.6, 0.6, 0.6)
                    glVertex3fv(self.vertices[idx])
            glEnd()

    def _compute_face_normals(self):
        normals = []
        for face in self.faces:
            v0, v1, v2 = self.vertices[face[0]], self.vertices[face[1]], self.vertices[face[2]]
            normal = np.cross(v1 - v0, v2 - v0)
            normal /= np.linalg.norm(normal) + 1e-8
            normals.append(normal)
        return np.array(normals, dtype=np.float32)
    
    def load_object(self, obj_path, scale=1.0):
        vertices, faces = [], []

        if obj_path.endswith(".obj"):
            # ----------- OBJ loader -----------
            with open(obj_path, 'r') as f:
                for line in f:
                    if line.startswith('v '):
                        parts = line.strip().split()
                        vertex = list(map(float, parts[1:4]))
                        vertex = [v * scale for v in vertex]
                        vertices.append(vertex)
                    elif line.startswith('f '):
                        parts = line.strip().split()
                        # OBJ indices are 1-based
                        face = [int(part.split('/')[0]) - 1 for part in parts[1:4]]
                        faces.append(face)

        elif obj_path.endswith(".ply"):
            # ----------- PLY loader -----------
            plydata = PlyData.read(obj_path)

            # Vertices
            v = plydata['vertex']
            vertices = np.stack([v['x'], v['y'], v['z']], axis=-1).astype(np.float32)
            vertices *= scale

            if all(c in v for c in ("red", "green", "blue")):
                colors = np.stack([v['red'], v['green'], v['blue']], axis=-1).astype(np.uint8)

            elif 'texture_u' in v and 'texture_v' in v:
                # UV-textured mesh
                texture_file = None
                for line in open(obj_path, 'r'):
                    if 'TextureFile' in line:
                        texture_file = line.strip().split()[-1]
                        break

                if texture_file is not None:
                    texture_path = os.path.join(os.path.dirname(obj_path), texture_file)
                    self.texture = cv2.cvtColor(cv2.imread(texture_path), cv2.COLOR_BGR2RGB)

                    # Map UV
                    self.uvs = np.stack([v['texture_u'], v['texture_v']], axis=-1).astype(np.float32)
                    colors=None

            else:
                colors = None
            self.colors = colors


            # Faces (assume triangles)
            f = plydata['face']
            faces = np.stack(f['vertex_indices'], axis=0).astype(np.int32)

        else:
            raise ValueError(f"Unsupported file format: {obj_path}")

        mesh_data = (np.array(vertices, dtype=np.float32),
                    np.array(faces, dtype=np.int32))

        self.vertices, self.faces = mesh_data[0], mesh_data[1]
        self.normals = self._compute_face_normals()
        

        return mesh_data

    def render(self, R, T, rgb=True, depth=True):
        glMatrixMode(GL_MODELVIEW)
        R_gl, t_gl = self._set_modelview_from_RT(R, T)

        # Dynamic key light update
        light_dir_cam = np.array([0, 0, -1.0])
        light_dir_world = R_gl @ light_dir_cam
        light_pos_world = t_gl + light_dir_world
        light_pos_world_gl = np.append(light_pos_world, 1.0).astype(np.float32)

        glEnable(GL_LIGHT0)
        glLightfv(GL_LIGHT0, GL_POSITION, light_pos_world_gl)
        glLightfv(GL_LIGHT0, GL_DIFFUSE,  [1.0, 1.0, 1.0, 1.0])
        glLightfv(GL_LIGHT0, GL_SPECULAR, [0.5, 0.5, 0.5, 1.0])
        glLightfv(GL_LIGHT0, GL_AMBIENT,  [0.1, 0.1, 0.1, 1.0])

        # -------- Render to FBO -------- #
        glBindFramebuffer(GL_FRAMEBUFFER, self.fbo)
        glViewport(0, 0, self.width, self.height)

        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
        self._draw_obj()

        def render_rgb():
            # -------- Read rgb image -------- #
            glPixelStorei(GL_PACK_ALIGNMENT, 1)
            data = glReadPixels(0, 0, self.width, self.height, GL_RGB, GL_UNSIGNED_BYTE)
            image = np.frombuffer(data, dtype=np.uint8).reshape((self.height, self.width, 3))
            return np.flipud(image)  # OpenGL is bottom-left origin
        
        def render_depth():
            # -------- Read Depth -------- #
            depth_data = glReadPixels(0, 0, self.width, self.height, GL_DEPTH_COMPONENT, GL_FLOAT)
            depth_image = np.frombuffer(depth_data, dtype=np.float32).reshape((self.height, self.width))
            depth_image = np.flipud(depth_image)
            
            Z = (2.0 * self.near * self.far) / (self.far + self.near  - (2.0 * depth_image - 1.0) * (self.far - self.near ))

            # Mask out background: in OpenGL, depth = 1.0 means "nothing drawn"
            Z[depth_image >= 1.0 - 1e-6] = 0.
            return Z

        if depth == False:
            image = render_rgb()
            return image

        if rgb == False:
            Z = render_depth()
            return Z
            
        image = render_rgb()
        Z = render_depth()
        return image, Z

    def cleanup(self):
        # -------- Cleanup -------- #
        glDeleteFramebuffers(1, [self.fbo])
        glDeleteTextures(1, [self.color_tex])
        glDeleteRenderbuffers(1, [self.depth_rb])
        glfw.terminate()

def composite_renderings_on_img(img, T, renderer, color=(0, 255, 0), thickness=2):
    """
    Draws the rendered object's contour in green over the input image.
    
    Args:
        img (np.ndarray): Original RGB image (H, W, 3).
        T (np.ndarray): 4x4 pose matrix.
        renderer: Renderer object with .render(R, t, depth=False) → RGB image.
        color (tuple): Contour color in BGR (default: green).
        thickness (int): Contour line thickness.
    
    Returns:
        composite_img (np.ndarray): Original image with contour overlay.
    """
    # --- 1. Render the object ---
    rgb, depth = renderer.render(T[:3, :3], T[:3, 3])
    mask = (depth > 0).astype(np.uint8) * 255

    # --- 3. Find contours ---
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # --- 4. Overlay contours on a copy of the original image ---
    composite_img = img.copy()
    cv2.drawContours(composite_img, contours, -1, color, thickness)

    return composite_img

def render_candidates(renderer, mesh_data, K, angle=30, roll=60, im_size=(480, 480)):
    
    def compute_depth(mesh_data, K, target_px_diam):
        vertices = mesh_data[0]
        centroid = vertices.mean(axis=0)
        dists = np.linalg.norm(vertices - centroid[None, :], axis=1)
        diam = float(2.0 * dists.max())

        f = (K[0, 0] + K[1, 1]) / 2
        z = (f * diam) / target_px_diam
        return z

    target_px_diam = min(im_size) - 100
    z = compute_depth(mesh_data, K, target_px_diam)
    t_init = np.array([0, 0, z * 1000])

    T_init = np.eye(4)
    T_init[:3, 3] = t_init

    R_candidates, _ = sample_fibonacci_grid(angle, roll_angle=roll)
    views = []
    for R in R_candidates:
        rgb, depth = renderer.render(R, t_init)
        '''cv2.imshow('temp', rgb[..., ::-1])
        cv2.waitKey(0)
        cv2.destroyAllWindows()'''
        depth = clean_depth(depth)
        mask = (depth > 0).astype(np.uint8) * 255
        T = T_init.copy(); T[:3, :3] = R
        views.append((rgb.copy(), depth, mask, T))
    '''cv2.imshow('temp', rgb[..., ::-1])
    cv2.waitKey(0)
    cv2.destroyAllWindows()'''
    pose_dis = pose_dist(R_candidates)
    return views, pose_dis

#endregion

if __name__ == "__main__":
    
    from core.utils import load_camera_parameters
    K, depth_scale, width, height = load_camera_parameters(f"datasets/ycbv/camera.json")
    
    with open('datasets/ycbv/test/000059/scene_gt.json') as f:
        pose_data = json.load(f)
        R = np.array(pose_data['1'][4]['cam_R_m2c']).reshape(3, 3) 
        t = np.array(pose_data['1'][4]['cam_t_m2c'])

    renderer = OffscreenRenderer(K, width, height)
    mesh_data = renderer.load_object('datasets/ycbv/models_eval/obj_000015.ply', scale=0.001)
    rgb_image, depth = renderer.render(R, t)
    renderer.cleanup()

    cv2.imshow("Rendered Image", rgb_image[..., ::-1]  )
    mask = depth > 0
    depth_norm = np.zeros_like(depth, dtype=float)
    depth_norm[mask] = (depth[mask] - depth[mask].min()) / (depth[mask].max() - depth[mask].min())

    cv2.imshow("Depth Image", depth_norm)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    '''import open3d as o3d
    depth_o3d = o3d.geometry.Image(depth.astype(np.float32))
    rgb_o3d   = o3d.geometry.Image(rgb_image.astype(np.uint8))

    rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
        color=rgb_o3d,
        depth=depth_o3d,
        convert_rgb_to_intensity=False,
        depth_scale=1.0,      # if your depth is already in meters
        depth_trunc=10.0
    )

    # --- Use a pinhole camera model ---
    from pcd_registration import intrinsics_from_K
    intr = intrinsics_from_K(K, width, height)

    # --- Create point cloud ---
    pcd = o3d.geometry.PointCloud.create_from_rgbd_image(
        rgbd,
        intr
    )

    # Flip for Open3D coordinate system (optional)
    pcd.transform([[1, 0, 0, 0],
                [0,-1, 0, 0],
                [0, 0,-1, 0],
                [0, 0, 0, 1]])
    
    pcd_down = pcd.voxel_down_sample(voxel_size=0.005)

    # --- Visualize ---
    o3d.visualization.draw_geometries([pcd_down])
    

    voxel_size = 0.005  # adjust as needed

    voxel_grid = o3d.geometry.VoxelGrid.create_from_point_cloud(
        pcd_down,       # your downsampled point cloud
        voxel_size=voxel_size
    )
    o3d.visualization.draw_geometries([voxel_grid])'''

