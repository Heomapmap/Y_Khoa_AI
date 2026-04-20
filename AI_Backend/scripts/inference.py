import sys
import os
import torch
import numpy as np
import nibabel as nib
import cv2
from pathlib import Path
from scipy.ndimage import gaussian_filter, label

# ===== SETUP PATH =====
current_dir = os.path.dirname(os.path.abspath(__file__))
root_dir = os.path.abspath(os.path.join(current_dir, '..'))
sys.path.append(root_dir)

from ai_models.unet_model import UNet
from scripts.mesh_gen import export_to_obj

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ===== PATH =====
LIVER_MODEL_PATH = Path(root_dir) / "checkpoints" / "liver_epoch_20.pth"
TUMOR_MODEL_PATH = Path(root_dir) / "checkpoints" / "tumor_model_final.pth"

IMG_DIR = Path(root_dir) / "data" / "raw" / "Liver_3D_Project" / "Task03_Liver_rs" / "imagesTr"

OUTPUT_DIR = Path(root_dir) / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

# ===== LOAD MODEL =====
def load_model(path):
    model = UNet(in_channels=3).to(device)
    ckpt = torch.load(path, map_location=device)
    state_dict = ckpt['model_state_dict'] if isinstance(ckpt, dict) else ckpt
    model.load_state_dict(state_dict)
    model.eval()
    return model

model_liver = load_model(LIVER_MODEL_PATH)
model_tumor = load_model(TUMOR_MODEL_PATH)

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

# ===== INFERENCE =====
def predict(model, input_tensor):
    with torch.no_grad():
        pred = torch.sigmoid(model(input_tensor)) > 0.5
    return pred.cpu().numpy().squeeze()

# ===== REMOVE NOISE =====
def keep_largest_component(volume):
    labeled, num = label(volume)
    sizes = np.bincount(labeled.ravel())
    sizes[0] = 0
    largest = sizes.argmax()
    return (labeled == largest).astype(np.uint8)

# ===== MAIN =====
def run_full_inference():
    print("🔄 Running full volume inference...")

    file_name = os.listdir(IMG_DIR)[0]
    file_path = IMG_DIR / file_name

    img_data = nib.load(file_path).get_fdata()

    liver_slices = []
    tumor_slices = []

    total = img_data.shape[2]

    for i in range(total):
        print(f"Processing slice {i+1}/{total}")

        slice_img = img_data[:, :, i]

        input_np = preprocess(slice_img)
        input_t = torch.from_numpy(input_np).unsqueeze(0).float().to(device)

        mask_l = predict(model_liver, input_t)
        mask_t = predict(model_tumor, input_t)

        liver_slices.append(mask_l)
        tumor_slices.append(mask_t)

    # ===== STACK =====
    liver_volume = np.stack(liver_slices, axis=0)
    tumor_volume = np.stack(tumor_slices, axis=0)

    print("✅ Volume shape:", liver_volume.shape)

    # ===== FIX CHẤT LƯỢNG =====

    # 1. remove noise
    liver_volume = keep_largest_component(liver_volume)

    # 2. smooth
    liver_volume = gaussian_filter(liver_volume.astype(float), sigma=1)
    tumor_volume = gaussian_filter(tumor_volume.astype(float), sigma=1)

    # ===== EXPORT =====
    liver_path = OUTPUT_DIR / "liver.obj"
    tumor_path = OUTPUT_DIR / "tumor.obj"

    export_to_obj(liver_volume, str(liver_path))
    export_to_obj(tumor_volume, str(tumor_path))

    print("🎉 DONE!")

if __name__ == "__main__":
    run_full_inference()