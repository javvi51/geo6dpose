from ultralytics import YOLO
import os
# Load a model
model = YOLO("models/yolo11n-seg.pt")  # load a pretrained model (recommended for training)

# Train the model
cwd = os.getcwd()
DATA_DIR = os.path.join(cwd, "yolo", "datasets_6dof", "dataset.yaml")
results = model.train(data=DATA_DIR, epochs=10, imgsz=640, device=[0])