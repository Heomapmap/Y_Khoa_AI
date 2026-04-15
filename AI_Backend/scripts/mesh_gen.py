from skimage import measure
import numpy as np

def export_to_obj(volume, output_path):
    """
    volume: Mảng 3D (nhiều lớp mask xếp chồng)
    output_path: Đường dẫn lưu file .obj (ví dụ: 'exports/liver.obj')
    """
    # Thuật toán Marching Cubes tìm bề mặt
    verts, faces, normals, values = measure.marching_cubes(volume, level=0.5)

    with open(output_path, 'w') as f:
        f.write("# OBJ export từ hệ thống VR-AI của Thong\n")
        for v in verts:
            f.write(f"v {v[0]} {v[1]} {v[2]}\n")
        for face in faces:
            # OBJ index bắt đầu từ 1
            f.write(f"f {face[0]+1} {face[1]+1} {face[2]+1}\n")
    print(f"--- Đã xuất file 3D thành công tại: {output_path} ---")