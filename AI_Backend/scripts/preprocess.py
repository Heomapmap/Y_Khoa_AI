import os
import nibabel as nib
import numpy as np
import cv2
from pathlib import Path

# 1. Cấu hình đường dẫn
BASE_DIR = Path(r'E:\hoc\python\Y_KHOA_AI\AI_Backend')
RAW_IMG_DIR = BASE_DIR / 'data' / 'raw' / 'Liver_3D_Project' / 'Task03_Liver_rs' / 'imagesTr'
RAW_MSK_DIR = BASE_DIR / 'data' / 'raw' / 'Liver_3D_Project' / 'Task03_Liver_rs' / 'labelsTr'
PROCESSED_DIR = BASE_DIR / 'data' / 'processed' / 'liver'
TARGET_SIZE = (256, 256)


def apply_liver_window(img, window_center=40, window_width=150):
    """Lọc dải Hounsfield Unit (HU) và tăng cường độ tương phản cục bộ (CLAHE)"""
    img_min = window_center - window_width // 2
    img_max = window_center + window_width // 2
    img_clipped = np.clip(img, img_min, img_max)

    # Chuẩn hóa về 8-bit để dùng CLAHE giúp nổi bật khối u
    img_8bit = cv2.normalize(img_clipped, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(img_8bit) / 255.0


def add_coordinate_channels(img_size):
    """Tạo 2 kênh tọa độ X, Y giúp mô hình nhận diện vị trí 'Góc phải dưới'"""
    xx, yy = np.meshgrid(np.linspace(0, 1, img_size[1]), np.linspace(0, 1, img_size[0]))
    return xx.astype(np.float32), yy.astype(np.float32)


def process_liver():
    print("🚀 Bắt đầu tiền xử lý NÂNG CAO (Spatial Prior + Contrast)...")
    os.makedirs(PROCESSED_DIR, exist_ok=True)

    final_images = []
    final_masks = []

    # Tạo sẵn kênh tọa độ
    coord_x, coord_y = add_coordinate_channels(TARGET_SIZE)

    files = [f for f in os.listdir(RAW_IMG_DIR) if f.endswith('.nii')]

    for f in files:
        print(f"--- Đang xử lý: {f}")
        img_obj = nib.load(str(RAW_IMG_DIR / f))
        msk_obj = nib.load(str(RAW_MSK_DIR / f))

        img_data = img_obj.get_fdata()
        msk_data = msk_obj.get_fdata()

        for i in range(img_data.shape[2]):
            slice_img = img_data[:, :, i]
            slice_msk = msk_data[:, :, i]

            if np.any(slice_msk > 0):
                # 1. Tăng cường độ tương phản màu sắc
                img_win = apply_liver_window(slice_img)

                # 2. Resize về kích thước mục tiêu
                img_res = cv2.resize(img_win, TARGET_SIZE, interpolation=cv2.INTER_LINEAR)
                msk_res = cv2.resize(slice_msk, TARGET_SIZE, interpolation=cv2.INTER_NEAREST)

                # 3. Kết hợp ảnh với kênh tọa độ (Tạo thành ảnh 3 kênh: [Gray, CoordX, CoordY])
                # Điều này giúp UNet biết pixel nào nằm ở phía dưới bên phải
                img_combined = np.stack([img_res, coord_x, coord_y], axis=-1)

                final_images.append(img_combined)
                final_masks.append(msk_res)

    # Lưu dữ liệu: X sẽ có shape (N, 256, 256, 3)
    X = np.array(final_images).astype(np.float32)
    Y = np.array(final_masks).reshape(-1, 256, 256, 1).astype(np.uint8)

    np.save(PROCESSED_DIR / "images.npy", X)
    np.save(PROCESSED_DIR / "masks.npy", Y)
    print(f"✅ Xong! Đã lưu {len(X)} slices với Spatial Channels vào {PROCESSED_DIR}")


if __name__ == "__main__":
    process_liver()