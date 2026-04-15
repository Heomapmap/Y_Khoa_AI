import os
import sys
import shutil
import time
from datetime import datetime, timedelta
from flask import render_template, jsonify, request, url_for
from . import archive_bp

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_DIR)
from utils.image_converter import generate_thumbnail

BACKEND_DATA = os.path.join(BASE_DIR, '..', 'AI_Backend', 'data')
TRASH_DIR = os.path.join(BACKEND_DATA, '.trash')
os.makedirs(os.path.join(TRASH_DIR, 'raw'), exist_ok=True)
os.makedirs(os.path.join(TRASH_DIR, 'processed'), exist_ok=True)
os.makedirs(os.path.join(TRASH_DIR, 'meshes'), exist_ok=True)

MEDICAL_EXTS = {'.nii', '.nii.gz', '.dcm', '.dicom', '.mhd', '.mha', '.nrrd'}
MESH_EXTS = {'.obj', '.stl', '.ply', '.glb', '.gltf'}

# ------------------ CLEANUP OLD TRASH ------------------
def cleanup_old_trash():
    """Xóa file trong trash quá 30 ngày và giới hạn tổng số file tối đa 1000."""
    now = time.time()
    trash_files = []
    for root, _, files in os.walk(TRASH_DIR):
        for f in files:
            full = os.path.join(root, f)
            try:
                mtime = os.path.getmtime(full)
                trash_files.append((full, mtime))
            except:
                pass

    # Xóa file cũ hơn 30 ngày
    cutoff = now - 30 * 24 * 3600
    for path, mtime in trash_files:
        if mtime < cutoff:
            try:
                os.remove(path)
            except:
                pass

    # Giới hạn 1000 file, giữ lại file mới nhất
    trash_files = [(p, m) for p, m in trash_files if os.path.exists(p)]
    if len(trash_files) > 1000:
        trash_files.sort(key=lambda x: x[1], reverse=True)
        for path, _ in trash_files[1000:]:
            try:
                os.remove(path)
            except:
                pass

# ------------------ COUNT FUNCTIONS ------------------
def count_medical_files(path):
    total = 0
    if not os.path.exists(path):
        return 0
    for root, dirs, files in os.walk(path):
        for f in files:
            lower = f.lower()
            if any(lower.endswith(ext) for ext in MEDICAL_EXTS):
                total += 1
    return total

def get_raw_count():
    raw_path = os.path.join(BACKEND_DATA, 'raw', 'Liver_3D_Project', 'Task03_Liver_rs', 'imagesTr')
    return count_medical_files(raw_path)

def get_processed_count():
    processed_path = os.path.join(BACKEND_DATA, 'processed')
    return count_medical_files(processed_path)

def get_mesh_count():
    mesh_path = os.path.join(BACKEND_DATA, 'meshes')
    total = 0
    if not os.path.exists(mesh_path):
        return 0
    for root, dirs, files in os.walk(mesh_path):
        for f in files:
            lower = f.lower()
            if any(lower.endswith(ext) for ext in MESH_EXTS):
                total += 1
    return total

def get_trash_count():
    total = 0
    for root, _, files in os.walk(TRASH_DIR):
        total += len(files)
    return total

# ------------------ SCAN DIRECTORY ------------------
def scan_directory(subdir, extensions, type_name, sort_by='date_desc', is_trash=False):
    items = []
    root_path = os.path.join(TRASH_DIR if is_trash else BACKEND_DATA, subdir)
    if not os.path.exists(root_path):
        return items

    for root, _, files in os.walk(root_path):
        for f in files:
            lower = f.lower()
            if any(lower.endswith(ext) for ext in extensions):
                full = os.path.join(root, f)
                stat = os.stat(full)
                if is_trash:
                    rel = os.path.relpath(full, TRASH_DIR).replace('\\', '/')
                else:
                    rel = os.path.relpath(full, BACKEND_DATA).replace('\\', '/')
                url = url_for('serve_data', subpath=rel) if not is_trash else '#'

                items.append({
                    'name': f,
                    'date': stat.st_mtime,
                    'date_str': datetime.fromtimestamp(stat.st_mtime).strftime('%d/%m/%Y %H:%M'),
                    'size': f"{stat.st_size/1024/1024:.1f} MB" if stat.st_size > 1024*1024 else f"{stat.st_size/1024:.0f} KB",
                    'url': url,
                    'file_path': rel,
                    'thumb': url_for('static', filename='placeholder.png'),
                    'type': type_name,
                    'is_trash': is_trash,
                    'original_type': subdir
                })

    if sort_by == 'name_asc':
        items.sort(key=lambda x: x['name'].lower())
    elif sort_by == 'name_desc':
        items.sort(key=lambda x: x['name'].lower(), reverse=True)
    elif sort_by == 'date_asc':
        items.sort(key=lambda x: x['date'])
    else:
        items.sort(key=lambda x: x['date'], reverse=True)

    return items

# ------------------ ROUTES ------------------
@archive_bp.route('/')
def archive_page():
    sort = request.args.get('sort', 'date_desc')
    raw_items = scan_directory('raw', MEDICAL_EXTS, 'raw', sort)
    processed_items = scan_directory('processed', MEDICAL_EXTS, 'processed', sort)
    mesh_items = scan_directory('meshes', MESH_EXTS, 'mesh', sort)

    raw_count = get_raw_count()
    processed_count = get_processed_count()
    mesh_count = get_mesh_count()
    trash_count = get_trash_count()

    return render_template('archive.html',
                           raw_count=raw_count,
                           processed_count=processed_count,
                           mesh_count=mesh_count,
                           trash_count=trash_count,
                           raw_items=raw_items,
                           processed_items=processed_items,
                           mesh_items=mesh_items,
                           current_sort=sort)

@archive_bp.route('/api/thumbnail')
def api_thumbnail():
    file_path = request.args.get('file')
    if not file_path:
        return jsonify({'error': 'Missing file parameter'}), 400
    if '..' in file_path or file_path.startswith('/'):
        return jsonify({'error': 'Invalid file path'}), 400

    full = os.path.join(BACKEND_DATA, file_path)
    if not os.path.exists(full):
        full = os.path.join(TRASH_DIR, file_path)
        if not os.path.exists(full):
            return jsonify({'error': 'File not found'}), 404

    try:
        thumb_url = generate_thumbnail(full)
        return jsonify({'thumb_url': thumb_url})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@archive_bp.route('/trash/items')
def trash_items():
    sort = request.args.get('sort', 'date_desc')
    raw = scan_directory('raw', MEDICAL_EXTS, 'raw', sort, is_trash=True)
    processed = scan_directory('processed', MEDICAL_EXTS, 'processed', sort, is_trash=True)
    meshes = scan_directory('meshes', MESH_EXTS, 'mesh', sort, is_trash=True)
    all_items = raw + processed + meshes
    if sort == 'name_asc':
        all_items.sort(key=lambda x: x['name'].lower())
    elif sort == 'name_desc':
        all_items.sort(key=lambda x: x['name'].lower(), reverse=True)
    elif sort == 'date_asc':
        all_items.sort(key=lambda x: x['date'])
    else:
        all_items.sort(key=lambda x: x['date'], reverse=True)
    return jsonify(all_items)

@archive_bp.route('/delete/<type>/<path:filepath>', methods=['DELETE'])
def delete_file(type, filepath):
    if type not in ('raw', 'processed', 'meshes'):
        return jsonify({'success': False, 'error': 'Loại không hợp lệ'}), 400
    if '..' in filepath or filepath.startswith('/'):
        return jsonify({'success': False, 'error': 'Đường dẫn không an toàn'}), 400

    full_path = os.path.join(BACKEND_DATA, filepath)
    if not os.path.exists(full_path):
        return jsonify({'success': False, 'error': 'File không tồn tại'}), 404

    try:
        rel_to_type = os.path.relpath(full_path, os.path.join(BACKEND_DATA, type))
        trash_dest = os.path.join(TRASH_DIR, type, rel_to_type)
        os.makedirs(os.path.dirname(trash_dest), exist_ok=True)
        shutil.move(full_path, trash_dest)
        cleanup_old_trash()
        return jsonify({'success': True})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

@archive_bp.route('/trash/restore/<path:filepath>', methods=['POST'])
def restore_file(filepath):
    if '..' in filepath or filepath.startswith('/'):
        return jsonify({'success': False, 'error': 'Đường dẫn không an toàn'}), 400

    trash_path = os.path.join(TRASH_DIR, filepath)
    if not os.path.exists(trash_path):
        return jsonify({'success': False, 'error': 'File không tồn tại trong thùng rác'}), 404

    dest_path = os.path.join(BACKEND_DATA, filepath)
    try:
        os.makedirs(os.path.dirname(dest_path), exist_ok=True)
        shutil.move(trash_path, dest_path)
        return jsonify({'success': True})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

@archive_bp.route('/trash/permanent/<path:filepath>', methods=['DELETE'])
def permanent_delete(filepath):
    if '..' in filepath or filepath.startswith('/'):
        return jsonify({'success': False, 'error': 'Đường dẫn không an toàn'}), 400

    trash_path = os.path.join(TRASH_DIR, filepath)
    if not os.path.exists(trash_path):
        return jsonify({'success': False, 'error': 'File không tồn tại'}), 404

    try:
        os.remove(trash_path)
        return jsonify({'success': True})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500