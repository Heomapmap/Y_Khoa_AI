# 🧠 Y_KHOA_AI – Hệ thống phân đoạn Gan & Khối u từ ảnh CT

## 📁 1. Cấu trúc thư mục

```
Y_KHOA_AI/
├── .venv/
├── AI_Backend/
│   ├── ai_models/
│   │   └── unet_model.py
│   ├── checkpoints/
│   │   ├── liver_epoch_20.pth
│   │   └── tumor_model_final.pth
│   ├── data/
│   │   ├── meshes/
│   │   ├── processed/
│   │   └── raw/
│   └── scripts/
│       ├── app.py
│       ├── data_loader.py
│       ├── dice_loss.py
│       ├── inference_check.py
│       ├── mesh_gen.py
│       ├── preprocess.py
│       ├── preprocess_tumor.py
│       ├── train_liver.py
│       └── train_tumor.py
├── requirements.txt
└── ReadMe.txt
```

---

## ⚙️ 2. Thiết lập môi trường

### 🔹 Bước 1: Tạo môi trường ảo
- Sử dụng Python 3.12

### 🔹 Bước 2: Cài đặt thư viện

```
pip install -r requirements.txt
```

Nếu lỗi:

```
pip install numpy nibabel opencv-python matplotlib pillow tqdm colorama scipy pandas scikit-learn kaggle torch scikit-image

```

Nếu dùng GPU rtx4060 thì tải thêm, nếu không thì thôi (2.4GB):

```
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

---

## 🚀 3. Pipeline (các bước chạy)

### B1: Tải dữ liệu
```
python AI_Backend/scripts/data_download_base.py
```

### B2: Tiền xử lý
```
python AI_Backend/scripts/preprocess.py
python AI_Backend/scripts/preprocess_tumor.py
```
### B3: Training huấn luyện mô hình (bỏ qua bước này vì khá mất thời gian và t đã train rồi)
```

```
### B4: Inference (chạy để lấy dữ liệu outputs)
```
python AI_Backend/scripts/inference.py
```
### B5: Khởi động API

```
cd AI_Backend
python -m uvicorn scripts.app:app --reload
```

👉 Server chạy tại:

http://127.0.0.1:8000

👉 Test API:
http://127.0.0.1:8000/docs

---

API Usage
1. Upload file CT (.nii)
POST /upload

2. Chạy AI
POST /generate?file_name=your_file.nii

3. Download model 3D
GET /download/liver
GET /download/tumor
🎮 Sử dụng với Unity
Gọi API để generate model
Download file .obj
Import vào Unity
Gán material:
Liver → màu sáng
Tumor → màu đỏ





## ⚠️ 4. Lưu ý

- Phải có thư mục checkpoints (nhưng vì file này khá nặng khoảng 200-500mb, nên t sẽ để nó trên gg drive, ae tải thư mục này về rồi thay thế thu mục cũ)
- link drive: **https://drive.google.com/drive/folders/1lywmQQct4qdmZpdnYU967n_jC2R1EGjA?usp=drive_link**
- Phải download data trước
- Model dùng UNet (3 kênh: CT + X + Y)
- Không cần train lại (mất ~3h)

---

## ✅ 5. Mô tả

Dự án sử dụng UNet để phân đoạn:
- Gan
- Khối u gan
