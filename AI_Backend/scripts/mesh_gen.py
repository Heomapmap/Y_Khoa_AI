from skimage import measure
import numpy as np
import trimesh

def export_to_obj(volume, output_path):
    volume = volume.astype(np.float32)

    # marching cubes
    verts, faces, normals, values = measure.marching_cubes(volume, level=0.5)

    mesh = trimesh.Trimesh(vertices=verts, faces=faces)

    # 🔥 giảm polygon (fix đúng hàm)
    try:
        mesh = mesh.simplify_quadric_decimation(3000)
    except Exception as e:
        print("⚠️ Không giảm được polygon:", e)

    # scale cho Unity
    mesh.apply_scale(0.01)

    mesh.export(output_path)

    print(f"✅ Exported: {output_path}")