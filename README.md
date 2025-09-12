# Geo6Dpose

A pipeline for synthetic data generation, object detection, and pose estimation using BlenderProc, YOLO, and a custom Render-and-Compare (RandC) approach.

---

## 📦 Installation

Create a conda environment and install dependencies:

```bash
conda create -n synth-eyes -y
conda activate synth-eyes
conda install pip
```

Clone the repository and install requirements:

```bash
git clone https://github.com/javvi51/synth_eyes.git
cd synth_eyes
pip install -r requirements.txt
```

Install PyTorch3D:

```bash
pip install "git+https://github.com/facebookresearch/pytorch3d.git@stable"
```

### 🛠️ BlenderProc Setup

1. Run BlenderProc quickstart to verify installation:

```bash
blenderproc quickstart
```

2. Download HDRIs (required for scene lighting):

```bash
blenderproc download haven your/path/synth_eyes/models --types hdris
```

---

## 🏗️ Data Generation

### 1. **Assemblies from CATIA v5**

- CATIA v5 is required to work with assemblies and subassemblies.
- Requires:
  - A CAD tree structure with point references.
  - A JSON file describing the assembly.
- Output:
  - A pair of `.3mf` files with assemblies and rotation matrices.
  - A set of objects, dictionary of classes and their rotation matrices

---

### 2. **BOP Dataset Generation**

- Requirements:
  - A set of objects (or assemblies) with rotation matrices (world frame).
  - A Blender scene.
  - Class dictionary (e.g. `bop_generation/models/class_dict_10.txt`).

#### Steps:

- Convert `.3mf` files to `.obj` using `utils.py`.

- Run BlenderProc to generate data:
  
```bash
blenderproc debug bop_generation/gen_data_3dof.py  # Debug mode with Blender GUI
blenderproc run bop_generation/gen_data_3dof.py    # Generate small batch (top-view camera)
./run_loop.sh                                      # Generate large datasets
```

- Visualize generated samples with `utils.py`.

---

## 🧠 YOLO Training

We use [Ultralytics YOLOv11](https://github.com/ultralytics/ultralytics) for object detection.

### Steps:

1. Convert BOP format to YOLO format:

```bash
python bop_to_yolo.py
```

2. Train the YOLO model:

```bash
python yolo_train.py
```

---

## 🧭 3DoF / 6DoF Pose Training

RandC (Render-and-Compare) training is based on the BOP dataset.

### Steps:

1. Convert BOP format to RandC pickle files:

```bash
python bop_to_RandC.py
```

2. Train a pose estimation model:

```bash
python RandC_train.py
```

---

## 🚀 Usage

The entire inference pipeline is in `cam_test.py`:

- Intel RealSense stream
- YOLO bounding box detection
- RandC pose estimation
- Refinement step

```bash
python cam_test.py
```

---