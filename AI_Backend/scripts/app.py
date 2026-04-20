import os
import torch
import numpy as np
import nibabel as nib
import cv2
from pathlib import Path
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import FileResponse
from scipy.ndimage import gaussian_filter, label
import shutil
import sys
import os

current_dir = os.path.dirname(os.path.abspath(__file__))
root_dir = os.path.abspath(os.path.join(current_dir, '..'))
sys.path.append(root_dir)

from ai_models.unet_model import UNet
from scripts.mesh_gen import export_to_obj

app = FastAPI()

# ===== PATH =====
BASE_DIR = Path(__file__).resolve().parent.parent

UPLOAD_DIR = BASE_DIR / "uploads"
OUTPUT_DIR = BASE_DIR / "outputs"
CHECKPOINT_DIR = BASE_DIR / "checkpoints"

UPLOAD_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

LIVER_MODEL_PATH = CHECKPOINT_DIR / "liver_epoch_20.pth"
TUMOR_MODEL_PATH = CHECKPOINT_DIR / "tumor_model_final.pth"

# ===== DEVICE =====
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ===== LOAD MODEL =====
def load_model(path):
    model = UNet(in_channels=3).to(device)
    ckpt = torch.load(path, map_location=device)
    state_dict = ckpt['model_state_dict'] if isinstance(ckpt, dict) else ckpt
    model.load_state_dict(state_dict)
    model.eval()
    return model

print("🔄 Loading models...")
model_liver = load_model(LIVER_MODEL_PATH)
model_tumor = load_model(TUMOR_MODEL_PATH)
print("✅ Models loaded!")

# ===== PREPROCESS =====
def add_spatial_prior(img_norm):
    h, w = img_norm.shape
    x = np.linspace(0, 1, w)
    y = np.linspace(0, 1, h)
    x_mesh, y_mesh = np.meshgrid(x, y)
    return np.stack([img_norm, x_mesh, y_mesh], axis=0)

def preprocess(slice_img):
    img_win = np.clip(slice_img, -35, 115)
    img_res = cv2.resize(img_win, (256, 256))
    img_norm = (img_res - img_res.min()) / (img_res.max() - img_res.min() + 1e-8)
    return add_spatial_prior(img_norm)

def predict(model, input_tensor):
    with torch.no_grad():
        pred = torch.sigmoid(model(input_tensor)) > 0.5
    return pred.cpu().numpy().squeeze()

# ===== POST-PROCESS =====
def keep_largest_component(volume):
    labeled, _ = label(volume)
    sizes = np.bincount(labeled.ravel())
    sizes[0] = 0
    largest = sizes.argmax()
    return (labeled == largest).astype(np.uint8)

# ===== CORE PIPELINE =====
def run_inference(file_path):
    print(f"🔄 Running inference on: {file_path}")

    img_data = nib.load(file_path).get_fdata()

    liver_slices = []
    tumor_slices = []

    total = img_data.shape[2]

    for i in range(total):
        print(f"Slice {i+1}/{total}")

        slice_img = img_data[:, :, i]

        input_np = preprocess(slice_img)
        input_t = torch.from_numpy(input_np).unsqueeze(0).float().to(device)

        mask_l = predict(model_liver, input_t)
        mask_t = predict(model_tumor, input_t)

        liver_slices.append(mask_l)
        tumor_slices.append(mask_t)

    liver_volume = np.stack(liver_slices, axis=0)
    tumor_volume = np.stack(tumor_slices, axis=0)

    print("✅ Volume shape:", liver_volume.shape)

    # post-process
    liver_volume = keep_largest_component(liver_volume)
    liver_volume = gaussian_filter(liver_volume.astype(float), sigma=1)
    tumor_volume = gaussian_filter(tumor_volume.astype(float), sigma=1)

    # export
    liver_path = OUTPUT_DIR / "liver.obj"
    tumor_path = OUTPUT_DIR / "tumor.obj"

    export_to_obj(liver_volume, str(liver_path))
    export_to_obj(tumor_volume, str(tumor_path))

    return liver_path, tumor_path

# ===== API =====

# 1. Upload file
@app.post("/upload")
async def upload_file(file: UploadFile = File(...)):
    file_path = UPLOAD_DIR / file.filename

    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    return {"status": "uploaded", "file_name": file.filename}


# 2. Run AI
@app.post("/generate")
def generate(file_name: str):
    file_path = UPLOAD_DIR / file_name

    if not file_path.exists():
        return {"error": "File not found"}

    run_inference(file_path)

    return {"status": "done"}


# 3. Download liver
@app.get("/download/liver")
def download_liver():
    file_path = OUTPUT_DIR / "liver.obj"
    return FileResponse(file_path, filename="liver.obj")


# 4. Download tumor
@app.get("/download/tumor")
def download_tumor():
    file_path = OUTPUT_DIR / "tumor.obj"
    return FileResponse(file_path, filename="tumor.obj")


# 5. Health check
@app.get("/")
def root():
    return {"message": "AI Backend Running 🚀"}