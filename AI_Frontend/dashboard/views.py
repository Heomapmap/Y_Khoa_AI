import os
from datetime import datetime, timedelta, date
from flask import Blueprint, render_template, jsonify, request
from . import dashboard_bp

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BACKEND_DATA_DIR = os.path.join(BASE_DIR, '..', 'AI_Backend', 'data')
MEDICAL_EXTS = {'.nii', '.nii.gz', '.dcm', '.dicom'}
MESH_EXTS = {'.obj', '.stl', '.ply'}

def count_files_in_dir(path, extensions):
    if not os.path.exists(path):
        return 0
    total = 0
    for root, _, files in os.walk(path):
        for f in files:
            if any(f.lower().endswith(ext) for ext in extensions):
                total += 1
    return total

def get_daily_counts(directory, extensions, start_date, end_date):
    counts = {}
    if not os.path.exists(directory):
        return counts
    for root, _, files in os.walk(directory):
        for f in files:
            if any(f.lower().endswith(ext) for ext in extensions):
                full = os.path.join(root, f)
                mtime = datetime.fromtimestamp(os.path.getmtime(full))
                if start_date <= mtime < end_date:
                    day = mtime.strftime('%Y-%m-%d')
                    counts[day] = counts.get(day, 0) + 1
    return counts

@dashboard_bp.route('/')
def dashboard_page():
    raw_path = os.path.join(BACKEND_DATA_DIR, 'raw', 'Liver_3D_Project', 'Task03_Liver_rs', 'imagesTr')
    raw = count_files_in_dir(raw_path, MEDICAL_EXTS)
    processed = count_files_in_dir(os.path.join(BACKEND_DATA_DIR, 'processed'), MEDICAL_EXTS)
    mesh = count_files_in_dir(os.path.join(BACKEND_DATA_DIR, 'meshes'), MESH_EXTS)

    stats = {
        'raw': raw,
        'processed': processed,
        'mesh': mesh,
        'raw_delta': 12,
        'processed_delta': 8,
        'mesh_delta': 3,
        'accuracy': 94.2
    }

    # Khoảng thời gian mặc định: 7 ngày gần nhất
    end = date.today()
    start = end - timedelta(days=7)
    start_date = start.isoformat()
    end_date = end.isoformat()

    # Tạo labels cho biểu đồ mặc định (7 ngày)
    labels = []
    current = start
    while current <= end:
        labels.append(current.strftime('%m-%d'))
        current += timedelta(days=1)

    chart_data = {
        'labels': labels,
        'raw': [0] * len(labels),
        'processed': [0] * len(labels),
        'mesh': [0] * len(labels)
    }

    return render_template('dashboard.html',
                           stats=stats,
                           chart_data=chart_data,
                           start_date=start_date,
                           end_date=end_date)

@dashboard_bp.route('/api/stats/timeseries')
def api_timeseries():
    start_str = request.args.get('start')
    end_str = request.args.get('end')
    try:
        start_date = datetime.strptime(start_str, '%Y-%m-%d')
        end_date = datetime.strptime(end_str, '%Y-%m-%d') + timedelta(days=1)
    except:
        return jsonify({'error': 'Định dạng ngày không hợp lệ'}), 400

    raw_path = os.path.join(BACKEND_DATA_DIR, 'raw', 'Liver_3D_Project', 'Task03_Liver_rs', 'imagesTr')
    raw_counts = get_daily_counts(raw_path, MEDICAL_EXTS, start_date, end_date)
    proc_counts = get_daily_counts(os.path.join(BACKEND_DATA_DIR, 'processed'), MEDICAL_EXTS, start_date, end_date)
    mesh_counts = get_daily_counts(os.path.join(BACKEND_DATA_DIR, 'meshes'), MESH_EXTS, start_date, end_date)

    all_days = []
    current = start_date
    while current < end_date:
        all_days.append(current.strftime('%Y-%m-%d'))
        current += timedelta(days=1)

    raw_series = [raw_counts.get(day, 0) for day in all_days]
    proc_series = [proc_counts.get(day, 0) for day in all_days]
    mesh_series = [mesh_counts.get(day, 0) for day in all_days]

    return jsonify({
        'labels': all_days,
        'raw': raw_series,
        'processed': proc_series,
        'mesh': mesh_series,
        'total_raw': sum(raw_series),
        'total_processed': sum(proc_series),
        'total_mesh': sum(mesh_series)
    })