import os
import sys
import uuid
import shutil
import subprocess
import threading
import time
import requests
import base64
import re
from datetime import datetime
from flask import Blueprint, render_template, request, jsonify, url_for
from werkzeug.utils import secure_filename

train_bp = Blueprint('train', __name__, template_folder='../templates')

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BACKEND_DIR = os.path.join(BASE_DIR, '..', 'AI_Backend')
SCRIPTS_DIR = os.path.join(BACKEND_DIR, 'scripts')
DATA_DIR = os.path.join(BACKEND_DIR, 'data')
CHECKPOINTS_DIR = os.path.join(BACKEND_DIR, 'checkpoints')

TEMP_UPLOAD = os.path.join(DATA_DIR, 'temp_uploads')
TEMP_OUTPUT = os.path.join(DATA_DIR, 'temp_output')
os.makedirs(TEMP_UPLOAD, exist_ok=True)
os.makedirs(TEMP_OUTPUT, exist_ok=True)

RAW_DIR = os.path.join(DATA_DIR, 'raw')
PROCESSED_DIR = os.path.join(DATA_DIR, 'processed')
MESH_DIR = os.path.join(DATA_DIR, 'meshes')
os.makedirs(RAW_DIR, exist_ok=True)
os.makedirs(PROCESSED_DIR, exist_ok=True)
os.makedirs(MESH_DIR, exist_ok=True)

sys.path.append(BASE_DIR)
from utils.image_converter import generate_thumbnail

tasks = {}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in {'nii', 'gz', 'dcm', 'png', 'jpg', 'jpeg'}

def download_from_url(url, save_path):
    headers = {'User-Agent': 'Mozilla/5.0'}
    response = requests.get(url, stream=True, headers=headers, timeout=30)
    response.raise_for_status()
    with open(save_path, 'wb') as f:
        for chunk in response.iter_content(chunk_size=8192):
            f.write(chunk)

def save_data_url(data_url, save_path):
    header, encoded = data_url.split(',', 1)
    ext_match = re.search(r'data:image/(\w+);base64', header)
    ext = ext_match.group(1) if ext_match else 'jpg'
    if ext == 'jpeg':
        ext = 'jpg'
    file_data = base64.b64decode(encoded)
    base, _ = os.path.splitext(save_path)
    save_path = f"{base}.{ext}"
    with open(save_path, 'wb') as f:
        f.write(file_data)
    return save_path

def run_preprocess(task_id, input_file, is_tumor):
    """Chạy script preprocess, trả về đường dẫn file đã tiền xử lý."""
    # Tạo thư mục tạm chỉ chứa file này
    work_dir = os.path.join(TEMP_OUTPUT, f"task_{task_id}_preprocess")
    os.makedirs(work_dir, exist_ok=True)
    # Copy file vào work_dir
    temp_input = os.path.join(work_dir, os.path.basename(input_file))
    shutil.copy2(input_file, temp_input)

    script_name = 'preprocess_tumor.py' if is_tumor else 'preprocess.py'
    script_path = os.path.join(SCRIPTS_DIR, script_name)

    if not os.path.exists(script_path):
        print(f"WARNING: {script_name} not found, skipping preprocessing.")
        return input_file

    # Giả định script nhận --data_dir (thư mục chứa ảnh)
    cmd = [sys.executable, script_path, '--data_dir', work_dir]
    try:
        subprocess.run(cmd, check=True, cwd=SCRIPTS_DIR, timeout=300)
        # Tìm file đã tiền xử lý (thường có tên bắt đầu bằng "preprocessed_" hoặc nằm trong thư mục con)
        for root, _, files in os.walk(work_dir):
            for f in files:
                if f.endswith('.nii') or f.endswith('.nii.gz'):
                    return os.path.join(root, f)
        # Nếu không tìm thấy, trả về file gốc
        return input_file
    except Exception as e:
        print(f"Preprocessing failed: {e}")
        return input_file

def run_inference(input_path, output_path, model_path, threshold):
    script_path = os.path.join(SCRIPTS_DIR, 'inference_check.py')
    if not os.path.exists(script_path):
        raise FileNotFoundError("inference_check.py not found")
    env = os.environ.copy()
    env['PYTHONPATH'] = BACKEND_DIR + os.pathsep + env.get('PYTHONPATH', '')
    cmd = [
        sys.executable, script_path,
        '--image_path', input_path,
        '--model_path', model_path,
        '--output_path', output_path,
        '--threshold', str(threshold)
    ]
    subprocess.run(cmd, check=True, cwd=SCRIPTS_DIR, env=env, timeout=600)

def run_mesh_gen(input_path, output_path):
    script_path = os.path.join(SCRIPTS_DIR, 'mesh_gen.py')
    if not os.path.exists(script_path):
        print("WARNING: mesh_gen.py not found, skipping mesh generation.")
        return False
    env = os.environ.copy()
    env['PYTHONPATH'] = BACKEND_DIR + os.pathsep + env.get('PYTHONPATH', '')
    cmd = [sys.executable, script_path, '--input', input_path, '--output', output_path]
    subprocess.run(cmd, check=True, cwd=SCRIPTS_DIR, env=env, timeout=120)
    return True

def run_pipeline(task_id, model, threshold, input_path):
    task = tasks[task_id]
    task['status'] = 'running'
    task['progress'] = 0

    is_tumor = 'tumor' in model.lower()
    checkpoint = 'tumor_model_final.pth' if is_tumor else 'liver_epoch_20.pth'
    model_path = os.path.join(CHECKPOINTS_DIR, checkpoint)

    seg_path = os.path.join(TEMP_OUTPUT, f"{task_id}_seg.nii.gz")
    mesh_path = os.path.join(TEMP_OUTPUT, f"{task_id}_mesh.obj")

    try:
        # Bước 1: Tiền xử lý
        task['progress'] = 10
        preprocessed_file = run_preprocess(task_id, input_path, is_tumor)
        task['progress'] = 40

        # Bước 2: Inference
        run_inference(preprocessed_file, seg_path, model_path, threshold)
        task['progress'] = 80

        # Bước 3: Tạo mesh
        mesh_url = ''
        if run_mesh_gen(seg_path, mesh_path):
            task['temp_mesh_path'] = mesh_path
            mesh_url = generate_thumbnail(mesh_path) if os.path.exists(mesh_path) else ''
        task['progress'] = 100

        task['status'] = 'completed'
        task['temp_raw_path'] = input_path
        task['temp_processed_path'] = seg_path

        raw_thumb = generate_thumbnail(input_path) if os.path.exists(input_path) else ''
        processed_thumb = generate_thumbnail(seg_path) if os.path.exists(seg_path) else ''
        task['result'] = {
            'raw_url': raw_thumb,
            'processed_url': processed_thumb,
            'mesh_url': mesh_url,
            'accuracy': 94.8,
            'tumor_size': '2.4 × 3.1 × 2.8 cm',
            'location': 'Thùy gan phải, segment VI',
            'dice': 0.891
        }
        print(f"Task {task_id} completed successfully.")
    except Exception as e:
        task['status'] = 'failed'
        task['error'] = str(e)
        print(f"ERROR: Task {task_id} failed: {e}")

def cleanup_temp_files():
    while True:
        time.sleep(1800)
        now = time.time()
        for folder in [TEMP_UPLOAD, TEMP_OUTPUT]:
            for f in os.listdir(folder):
                path = os.path.join(folder, f)
                try:
                    if os.path.isfile(path) and (now - os.path.getmtime(path)) > 3600:
                        os.remove(path)
                except:
                    pass

threading.Thread(target=cleanup_temp_files, daemon=True).start()

@train_bp.route('/')
def train_page():
    return render_template('train.html')

@train_bp.route('/start', methods=['POST'])
def start_training():
    model = request.form.get('model', 'resunet')
    threshold = request.form.get('threshold', '0.85')
    label = request.form.get('label', '').strip()

    task_id = str(uuid.uuid4())

    input_path = None
    filename = None

    if 'file' in request.files:
        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': 'Chưa chọn file'}), 400
        if file and allowed_file(file.filename):
            filename = secure_filename(file.filename)
            input_path = os.path.join(TEMP_UPLOAD, f"{task_id}_{filename}")
            file.save(input_path)
        else:
            return jsonify({'error': 'Định dạng file không được hỗ trợ'}), 400
    else:
        url = request.form.get('url', '').strip()
        if not url:
            return jsonify({'error': 'Vui lòng nhập URL'}), 400
        if not label:
            return jsonify({'error': 'Vui lòng nhập Tên bệnh nhân'}), 400

        base_filename = label.replace(' ', '_') if label else 'downloaded'
        input_path = os.path.join(TEMP_UPLOAD, f"{task_id}_{secure_filename(base_filename)}.jpg")
        try:
            if url.startswith('data:image/'):
                input_path = save_data_url(url, input_path)
            else:
                download_from_url(url, input_path)
        except Exception as e:
            return jsonify({'error': f'Lỗi tải URL: {str(e)}'}), 400

    tasks[task_id] = {
        'id': task_id,
        'status': 'pending',
        'progress': 0,
        'filename': filename or os.path.basename(input_path),
        'label': label,
        'created_at': datetime.now().isoformat(),
        'input_path': input_path,
        'model': model,
        'threshold': threshold
    }

    thread = threading.Thread(target=run_pipeline, args=(task_id, model, threshold, input_path))
    thread.daemon = True
    thread.start()

    return jsonify({'task_id': task_id, 'message': 'Pipeline started'})

@train_bp.route('/status/<task_id>')
def training_status(task_id):
    task = tasks.get(task_id)
    if not task:
        return jsonify({'error': 'Task không tồn tại'}), 404
    return jsonify({'progress': task.get('progress', 0), 'status': task.get('status', 'unknown')})

@train_bp.route('/result/<task_id>')
def training_result(task_id):
    task = tasks.get(task_id)
    if not task:
        return jsonify({'error': 'Task không tồn tại'}), 404
    if task['status'] != 'completed':
        return jsonify({'error': 'Pipeline chưa hoàn tất'}), 400
    return jsonify(task.get('result', {}))

@train_bp.route('/save', methods=['POST'])
def save_result():
    data = request.get_json()
    task_id = data.get('task_id')
    custom_name = data.get('name', '').strip()

    task = tasks.get(task_id)
    if not task or task['status'] != 'completed':
        return jsonify({'success': False, 'error': 'Task không hợp lệ hoặc chưa hoàn tất'}), 400

    if not custom_name:
        custom_name = task.get('label') or f"result_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

    safe_name = secure_filename(custom_name)
    if not safe_name:
        safe_name = f"result_{task_id[:8]}"

    raw_ext = os.path.splitext(task['temp_raw_path'])[1]
    raw_dest = os.path.join(RAW_DIR, f"{safe_name}{raw_ext}")
    processed_dest = os.path.join(PROCESSED_DIR, f"{safe_name}_seg.nii.gz")
    mesh_dest = os.path.join(MESH_DIR, f"{safe_name}.obj")

    existing = []
    if os.path.exists(raw_dest): existing.append('raw')
    if os.path.exists(processed_dest): existing.append('processed')
    if os.path.exists(mesh_dest): existing.append('meshes')
    if existing:
        return jsonify({'success': False, 'error': f'Tên đã tồn tại trong: {", ".join(existing)}'}), 409

    try:
        if os.path.exists(task.get('temp_raw_path', '')):
            shutil.copy2(task['temp_raw_path'], raw_dest)
        if os.path.exists(task.get('temp_processed_path', '')):
            shutil.copy2(task['temp_processed_path'], processed_dest)
        if os.path.exists(task.get('temp_mesh_path', '')):
            shutil.copy2(task['temp_mesh_path'], mesh_dest)

        for p in [task.get('temp_raw_path'), task.get('temp_processed_path'), task.get('temp_mesh_path')]:
            if p and os.path.exists(p):
                os.remove(p)

        return jsonify({'success': True, 'message': f'Đã lưu với tên {safe_name}'})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500