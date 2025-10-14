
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
from core.utils import sample_fibonacci_grid, depth_to_normals_fast
from tqdm import tqdm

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

def composite_renderings_on_img(img, R, t, mesh_data, K, renderer):
    """
    Composite the rendered images on the original image.
    
    Args:
        img (np.ndarray): Original image.
        poses (list): List of poses containing rotation and translation.
        K (np.ndarray): Camera intrinsic matrix.
        image_size (tuple): Size of the output image.
    
    Returns:
        composite_img (np.ndarray): Composite image.
    """
   
    # Render
    rgb, _= renderer.render(mesh_data, R, t, K)
    rgb = (rgb * 255).astype(np.uint8)

    # Convert to grayscale to detect brightness
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    # Create mask: object pixels are significantly brighter than background (~35)
    mask = (gray < 200).astype(np.uint8)  # Tune 45 based on testing

    # Optional: visualize mask
    '''cv2.imshow('RGB', rgb)
    cv2.imshow('Mask', mask * 255)
    cv2.waitKey(0)
    cv2.destroyAllWindows()'''
    # Blend only where object is present
    composite_img = img.copy()
    composite_img[mask == 1] = (
        0.5 * img[mask == 1] + 0.5 * rgb[mask == 1]
    ).astype(np.uint8)

    return composite_img

def render_candidates(renderer, obj_id, mesh_data, K, angle=30, roll=60, im_size=(400, 400), resize=1, mode='rgb'):
    
    def compute_depth(mesh_data, K, target_px_diam):
        vertices = mesh_data[0]
        centroid = vertices.mean(axis=0)
        dists = np.linalg.norm(vertices - centroid[None, :], axis=1)
        diam = float(2.0 * dists.max())

        f = (K[0, 0] + K[1, 1]) / 2
        z = (f * diam) / target_px_diam
        return z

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

            images.append(rgb)
            depths.append(depth)
            rotations.append(R)

        elif mode == 'normals':
            _, depth = renderer.render(R, t_init)  # get depth too
            new_size = (int(im_size[0] * resize), int(im_size[1] * resize))
            depth = cv2.resize(depth, new_size)
            normals = depth_to_normals_fast(depth, K)
            normals_img = ((normals + 1) / 2 * 255).astype(np.uint8)
            images.append(normals_img)
            depths.append(depth)
            rotations.append(R)

        elif mode == 'both':
            rgb, depth = renderer.render(R, t_init)
            new_size = (int(im_size[0] * resize), int(im_size[1] * resize))
            rgb, depth = cv2.resize(rgb, new_size), cv2.resize(depth, new_size)
            normals = depth_to_normals_fast(depth, K)
            normals_img = ((normals + 1) / 2 * 255).astype(np.uint8)

            images.append(normals_img)
            depths.append(depth)
            rotations.append(R)

            images.append(rgb)
            depths.append(depth)
            rotations.append(R)

    return images, depths, rotations

#endregion

if __name__ == "__main__":
    
    width, height = 1280, 960
    
    with open('datasets/itodd/val/000001/scene_gt.json') as f:
        pose_data = json.load(f)
        R = np.array(pose_data['3'][0]['cam_R_m2c']).reshape(3, 3) 
        t = np.array(pose_data['3'][0]['cam_t_m2c'])

    with open('datasets/itodd/val/000001/scene_camera.json') as f:
        cam_data = json.load(f)
        K = np.array(cam_data['3']['cam_K']).reshape(3, 3)
    

    renderer = OffscreenRenderer(K, width, height)
    mesh_data = renderer.load_object('datasets/itodd/models_eval/obj_000006.ply', scale=0.001)
    rgb_image, depth = renderer.render(R, t)
    renderer.cleanup()

    '''
    from bop_toolkit.bop_toolkit_lib.renderer import create_renderer
    renderer = create_renderer(width, height, renderer_type= "vispy")
    renderer.add_object(1, 'datasets/lmo/models_eval/obj_000001.ply')
    rgb_image, depth = renderer.render_object(1, R, t, K)'''

    cv2.imshow("Rendered Image", rgb_image[..., ::-1]  )
    cv2.imshow("Depth Image", depth)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
