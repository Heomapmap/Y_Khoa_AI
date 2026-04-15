import os
import subprocess
from pathlib import Path

# 1. TỰ ĐỘNG XÁC ĐỊNH ĐƯỜNG DẪN DỰ ÁN
# Giả sử file này nằm trong AI_Backend/scripts/
BASE_DIR = Path(__file__).resolve().parent.parent

# Đường dẫn đến các thư mục con trong project
RAW_DATA_PATH = BASE_DIR / 'data' / 'raw'

# Cấu hình Kaggle key nằm ngay trong project
os.environ['KAGGLE_CONFIG_DIR'] = str(BASE_DIR / '.kaggle_keys')


def download_with_progress():
    # Danh sách dataset cần tải
    datasets = [
        ("prathamgrover/3d-liver-segmentation", "Liver_3D_Project")
    ]

    print("--- 📥 HỆ THỐNG TẢI DỮ LIỆU OFFLINE ---")
    print(f"📍 Vị trí dự án: {BASE_DIR}")

    for slug, folder in datasets:
        target_dir = RAW_DATA_PATH / folder

        # Tự động tạo thư mục nếu máy bạn chưa có
        target_dir.mkdir(parents=True, exist_ok=True)

        print(f"\n📦 Đang tải: {folder}")
        print(f"📂 Lưu tại: {target_dir}")

        try:
            # Lệnh Kaggle CLI chuẩn
            cmd = ["kaggle", "datasets", "download", "-d", slug, "-p", str(target_dir), "--unzip"]

            # Chạy và hiển thị tiến trình ngay trên Terminal
            subprocess.run(cmd, check=True)
            print(f"✅ Thành công: {folder}")

            # Kiểm tra xem file đã xuất hiện chưa
            files = list(target_dir.glob("*"))
            if files:
                print(f"🔍 Đã xác nhận: {len(files)} file hiện diện.")
            else:
                print("⚠️ Cảnh báo: Thư mục vẫn trống. Hãy kiểm tra lại kết nối mạng hoặc Token Kaggle.")

        except subprocess.CalledProcessError as e:
            print(f"❌ Lỗi: Không thể tải từ Kaggle. Kiểm tra file .kaggle_keys/kaggle.json")
        except FileNotFoundError:
            print("❌ Lỗi: Máy chưa cài 'kaggle'. Hãy chạy: pip install kaggle")


if __name__ == "__main__":
    download_with_progress()