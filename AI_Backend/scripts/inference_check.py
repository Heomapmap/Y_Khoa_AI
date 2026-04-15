import sys
import os
import torch
import numpy as np
import nibabel as nib
import cv2
import matplotlib.pyplot as plt
import random
from pathlib import Path

# 1. Setup Path
current_dir = os.path.dirname(os.path.abspath(__file__))
root_dir = os.path.abspath(os.path.join(current_dir, '..'))
sys.path.append(root_dir)

from ai_models.unet_model import UNet


def add_spatial_prior(img_norm):
    h, w = img_norm.shape
    x = np.linspace(0, 1, w)
    y = np.linspace(0, 1, h)
    x_mesh, y_mesh = np.meshgrid(x, y)
    return np.stack([img_norm, x_mesh, y_mesh], axis=0)


def run_full_inference():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # --- ĐƯỜNG DẪN CHECKPOINT (Thống kiểm tra lại tên file nhé) ---
    LIVER_MODEL_PATH = Path(root_dir) / "checkpoints" / "liver_epoch_20.pth"
    TUMOR_MODEL_PATH = Path(root_dir) / "checkpoints" / "tumor_model_final.pth"

    IMG_DIR = Path(root_dir) / "data" / "raw" / "Liver_3D_Project" / "Task03_Liver_rs" / "imagesTr"
    MSK_DIR = Path(root_dir) / "data" / "raw" / "Liver_3D_Project" / "Task03_Liver_rs" / "labelsTr"

    # 2. Load Models
    model_liver = UNet(in_channels=3).to(device)
    model_tumor = UNet(in_channels=3).to(device)

    def load_ckpt(model, path):
        if path.exists():
            ckpt = torch.load(path, map_location=device, weights_only=False)
            state_dict = ckpt['model_state_dict'] if isinstance(ckpt, dict) else ckpt
            model.load_state_dict(state_dict)
            model.eval()
            return True
        return False

    if not load_ckpt(model_liver, LIVER_MODEL_PATH) or not load_ckpt(model_tumor, TUMOR_MODEL_PATH):
        print("❌ Lỗi: Không tìm thấy một trong hai file checkpoint!")
        return

    # 3. Chọn ngẫu nhiên 1 file có khối u để test
    all_files = [f for f in os.listdir(IMG_DIR) if f.endswith('.nii')]
    random.shuffle(all_files)

    selected_img, selected_gt, info = None, None, ""

    for f_name in all_files:
        msk_data = nib.load(MSK_DIR / f_name).get_fdata()
        # Tìm slice có nhãn 2 (Tumor)
        tumor_slices = np.where(np.any(msk_data == 2, axis=(0, 1)))[0]
        if len(tumor_slices) > 0:
            idx = random.choice(tumor_slices)
            img_data = nib.load(IMG_DIR / f_name).get_fdata()
            selected_img = img_data[:, :, idx]
            selected_gt = msk_data[:, :, idx]
            info = f"{f_name} - Slice {idx}"
            break

    # 4. Tiền xử lý (Preprocessing)
    # Windowing cho Gan (rộng) để AI thấy bối cảnh, Windowing cho U (hẹp) sẽ do Model tự xử lý qua weights
    img_win = np.clip(selected_img, -35, 115)
    img_res = cv2.resize(img_win, (256, 256))
    img_norm = (img_res - img_res.min()) / (img_res.max() - img_res.min() + 1e-8)

    # Tạo input 3 kênh
    input_3ch = add_spatial_prior(img_norm)
    input_t = torch.from_numpy(input_3ch).unsqueeze(0).float().to(device)

    # 5. Dự đoán (Inference)
    with torch.no_grad():
        with torch.amp.autocast('cuda'):
            pred_l = torch.sigmoid(model_liver(input_t)) > 0.5
            pred_t = torch.sigmoid(model_tumor(input_t)) > 0.5

    mask_l = pred_l.cpu().numpy().squeeze()
    mask_t = pred_t.cpu().numpy().squeeze()

    # --- HIỂN THỊ KẾT QUẢ INFERENCE (BỘ 3 ẢNH) ---
    plt.figure(figsize=(18, 6))  # Tăng chiều rộng để 3 ảnh không bị móp
    plt.suptitle(f"Kết quả phân đoạn AI: {info}", fontsize=16)

    # 1. Ảnh CT Gốc
    plt.subplot(1, 3, 1)
    plt.title("1. Ảnh CT Gốc")
    plt.imshow(img_norm, cmap='gray')
    plt.axis('off')

    # 2. Chuẩn Bác sĩ (Ground Truth)
    plt.subplot(1, 3, 2)
    plt.title("2. Chuẩn Bác Sĩ (GT)")
    gt_res = cv2.resize(selected_gt, (256, 256), interpolation=cv2.INTER_NEAREST)
    plt.imshow(gt_res, cmap='jet')
    plt.axis('off')

    # 3. Kết quả dự đoán của AI (Gom Gan + Tumor trên nền đen)
    plt.subplot(1, 3, 3)
    plt.title("3. Dự Đoán AI (Gan & Khối U)")

    # Tạo nền đen hoàn toàn
    black_bg = np.zeros((256, 256, 3))
    plt.imshow(black_bg)

    # Vẽ lớp Gan: Màu xanh bạc cực nhạt (sát trắng)
    # [0.9, 1.0, 0.9] tạo cảm giác màu trắng xanh rất thanh thoát
    overlay_l = np.zeros((256, 256, 4))
    overlay_l[mask_l > 0] = [0.9, 1.0, 0.9, 0.9]

    # Vẽ lớp Khối u: Màu đỏ tươi nguyên bản
    overlay_t = np.zeros((256, 256, 4))
    overlay_t[mask_t > 0] = [1.0, 0.0, 0.0, 1.0]

    plt.imshow(overlay_l)
    plt.imshow(overlay_t)
    plt.axis('off')

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    run_full_inference()