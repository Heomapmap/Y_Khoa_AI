from flask import Flask, request, send_file, jsonify
import os
from scripts.inference import predict_dicom
from scripts.mesh_gen import export_to_obj

app = Flask(__name__)
UPLOAD_FOLDER = 'data/raw'
EXPORT_FOLDER = 'exports'


@app.route('/process_surgery', methods=['POST'])
def process_surgery():
    # 1. Nhận file DICOM từ Unity/Người dùng
    file = request.files['file']
    file_path = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(file_path)

    # 2. Chạy AI (Inference)
    # Lưu ý: Ở đây ta giả định nhận 1 stack ảnh hoặc 1 file mẫu
    mask = predict_dicom('checkpoints/unet_v1.pth', file_path)

    # 3. Tạo file 3D Mesh
    obj_name = file.filename.replace('.dcm', '.obj')
    obj_path = os.path.join(EXPORT_FOLDER, obj_name)

    # Giả lập volume 3D từ mask 2D (trong thực tế cần stack nhiều mask)
    volume = np.stack([mask] * 5)
    export_to_obj(volume, obj_path)

    # 4. Trả về file 3D cho Unity
    return send_file(obj_path, as_attachment=True)


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)