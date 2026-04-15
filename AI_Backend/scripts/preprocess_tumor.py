import os
import numpy as np
import nibabel as nib
import cv2
from pathlib import Path
from tqdm import tqdm

# Cấu hình đường dẫn (Thống kiểm tra lại các folder này nhé)
RAW_IMG_DIR = Path(r"E:\hoc\python\Y_KHOA_AI\AI_Backend\data\raw\Liver_3D_Project\Task03_Liver_rs\imagesTr")
RAW_MSK_DIR = Path(r"E:\hoc\python\Y_KHOA_AI\AI_Backend\data\raw\Liver_3D_Project\Task03_Liver_rs\labelsTr")
PROCESSED_DIR = Path(r"E:\hoc\python\Y_KHOA_AI\AI_Backend\data\processed\tumor")
os.makedirs(PROCESSED_DIR, exist_ok=True)

TARGET_SIZE = (256, 256)


def preprocess_tumor_data():
    image_files = sorted([f for f in os.listdir(RAW_IMG_DIR) if f.endswith('.nii')])
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    final_images = []
    final_masks_tumor = []

    for f in tqdm(image_files, desc="Đang trích xuất Khối U"):
        img_data = nib.load(RAW_IMG_DIR / f).get_fdata()
        msk_data = nib.load(RAW_MSK_DIR / f).get_fdata()

        for i in range(img_data.shape[2]):
            slice_msk = msk_data[:, :, i]
            has_tumor = np.any(slice_msk == 2)
            has_liver = np.any(slice_msk == 1)

            # Lấy tất cả slice có u VÀ 10% slice chỉ có gan (để làm mẫu đối chứng)
            if has_tumor or (has_liver and np.random.random() < 0.1):
                slice_img = img_data[:, :, i]

                # 1. Windowing hẹp cho Tumor
                img_win = np.clip(slice_img, -20, 100)

                # 2. Resizing
                img_res = cv2.resize(img_win, TARGET_SIZE)

                # 3. Normalization về 0-255 để dùng CLAHE
                img_255 = ((img_res - img_res.min()) / (img_res.max() - img_res.min() + 1e-8) * 255).astype(np.uint8)
                img_enhanced = clahe.apply(img_255)  # Tăng cường tương phản vùng u

                # 4. Final Normalization về 0-1
                img_norm = img_enhanced / 255.0

                # 5. Mask chỉ chứa U (Nhãn 2)
                t_mask = (slice_msk == 2).astype(np.uint8)
                t_mask_res = cv2.resize(t_mask, TARGET_SIZE, interpolation=cv2.INTER_NEAREST)

                final_images.append(img_norm)
                final_masks_tumor.append(t_mask_res)

    # Lưu thành bộ dataset riêng cho bài toán tìm U
    np.save(PROCESSED_DIR / "tumor_images.npy", np.array(final_images).astype(np.float32))
    np.save(PROCESSED_DIR / "tumor_masks.npy", np.array(final_masks_tumor).astype(np.uint8))

    print(f"✅ Xong! Đã tạo bộ dữ liệu Săn U với {len(final_images)} ảnh chất lượng.")


if __name__ == "__main__":
    preprocess_tumor_data()