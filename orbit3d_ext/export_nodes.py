from pathlib import Path
import numpy as np
import torch
import trimesh
import folder_paths


def _save_path(filename_prefix: str, extension: str) -> Path:
    full_output_folder, filename, counter, subfolder, _ = folder_paths.get_save_image_path(
        filename_prefix, folder_paths.get_output_directory()
    )
    out = Path(full_output_folder) / f"{filename}_{counter:05}_.{extension}"
    out.parent.mkdir(parents=True, exist_ok=True)
    return out


def _reorient(vertices: np.ndarray, mode: str) -> np.ndarray:
    v = np.asarray(vertices, dtype=np.float32).copy()
    if mode == "90 degrees":
        y = v[:, 1].copy()
        z = v[:, 2].copy()
        v[:, 1] = z
        v[:, 2] = -y
    elif mode == "-90 degrees":
        y = v[:, 1].copy()
        z = v[:, 2].copy()
        v[:, 1] = -z
        v[:, 2] = y
    return v


def _export_trimesh(tm: trimesh.Trimesh, filename_prefix: str, file_format: str) -> str:
    out = _save_path(filename_prefix, file_format)
    if file_format == "obj":
        tm.export(out, file_type="obj", mtl_name=out.with_suffix(".mtl").name)
    else:
        tm.export(out, file_type=file_format)
    print(f"[Orbit3D Export] saved: {out}")
    return str(out)


def _coords_to_voxel_mesh(coords, resolution: int, reorient: str):
    if hasattr(coords, "detach"):
        c = coords.detach().cpu().numpy()
    else:
        c = np.asarray(coords)

    if c.ndim != 2:
        raise ValueError(f"COORDS must be 2D, got {c.shape}")

    if c.shape[1] >= 4:
        c = c[c[:, 0] == 0, 1:4]
    elif c.shape[1] == 3:
        c = c[:, :3]
    else:
        raise ValueError(f"Expected 3 or 4+ columns in COORDS, got {c.shape}")

    c = c.astype(np.float32, copy=False)
    res = float(resolution)
    centers = (c + 0.5) / res - 0.5
    voxel = 1.0 / res
    h = voxel * 0.5

    offsets = np.array([
        [-h, -h, -h], [ h, -h, -h], [ h,  h, -h], [-h,  h, -h],
        [-h, -h,  h], [ h, -h,  h], [ h,  h,  h], [-h,  h,  h],
    ], dtype=np.float32)

    face_template = np.array([
        [0,2,1],[0,3,2], [4,5,6],[4,6,7],
        [0,1,5],[0,5,4], [1,2,6],[1,6,5],
        [2,3,7],[2,7,6], [3,0,4],[3,4,7],
    ], dtype=np.int64)

    vertices = (centers[:, None, :] + offsets[None, :, :]).reshape(-1, 3)
    n = centers.shape[0]
    faces = (face_template[None, :, :] + (np.arange(n, dtype=np.int64)[:, None, None] * 8)).reshape(-1, 3)
    vertices = _reorient(vertices, reorient)
    return trimesh.Trimesh(vertices=vertices, faces=faces, process=False), n


class Orbit3DExportSparseVoxels:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "coords": ("COORDS",),
            "sparse_structure_resolution": ("INT", {"default": 32, "min": 1, "max": 512}),
            "filename_prefix": ("STRING", {"default": "orbit3d/ss_voxels"}),
            "file_format": (["ply", "glb", "obj"], {"default": "ply"}),
            "reorient_vertices": (["90 degrees", "None", "-90 degrees"], {"default": "90 degrees"}),
        }}

    RETURN_TYPES = ("STRING", "INT")
    RETURN_NAMES = ("path", "num_voxels")
    FUNCTION = "export"
    CATEGORY = "Orbit to 3D/Export"
    OUTPUT_NODE = True

    def export(self, coords, sparse_structure_resolution, filename_prefix, file_format, reorient_vertices):
        tm, n = _coords_to_voxel_mesh(coords, int(sparse_structure_resolution), reorient_vertices)
        path = _export_trimesh(tm, filename_prefix, file_format)
        return (path, int(n))


class Orbit3DExportRawShape:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "pipeline": ("TRELLIS2PIPELINE",),
            "shape_slat": ("SHAPE_SLAT",),
            "resolution": ("INT", {"default": 512, "min": 16, "max": 4096}),
            "filename_prefix": ("STRING", {"default": "orbit3d/raw_shape"}),
            "file_format": (["ply", "glb", "obj"], {"default": "ply"}),
            "use_tiled_decoder": ("BOOLEAN", {"default": True}),
            "reorient_vertices": (["90 degrees", "None", "-90 degrees"], {"default": "90 degrees"}),
        }}

    RETURN_TYPES = ("STRING", "INT", "INT")
    RETURN_NAMES = ("path", "vertices", "faces")
    FUNCTION = "export"
    CATEGORY = "Orbit to 3D/Export"
    OUTPUT_NODE = True

    @torch.inference_mode()
    def export(self, pipeline, shape_slat, resolution, filename_prefix, file_format, use_tiled_decoder, reorient_vertices):
        meshes, _subs = pipeline.decode_shape_slat(
            shape_slat, int(resolution), use_tiled=bool(use_tiled_decoder)
        )
        if not meshes:
            raise RuntimeError("decode_shape_slat returned no meshes")

        m = meshes[0]
        vertices = m.vertices.detach().cpu().numpy()
        faces = m.faces.detach().cpu().numpy()
        vertices = _reorient(vertices, reorient_vertices)
        tm = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
        path = _export_trimesh(tm, filename_prefix, file_format)
        print(f"[Orbit3D Export] raw shape res={resolution}: {len(vertices)} vertices, {len(faces)} faces")
        return (path, int(len(vertices)), int(len(faces)))


class Orbit3DExportMesh:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "mesh": ("MESHWITHVOXEL",),
            "filename_prefix": ("STRING", {"default": "orbit3d/decoded_mesh"}),
            "file_format": (["ply", "glb", "obj"], {"default": "ply"}),
            "reorient_vertices": (["90 degrees", "None", "-90 degrees"], {"default": "90 degrees"}),
        }}

    RETURN_TYPES = ("STRING", "INT", "INT")
    RETURN_NAMES = ("path", "vertices", "faces")
    FUNCTION = "export"
    CATEGORY = "Orbit to 3D/Export"
    OUTPUT_NODE = True

    def export(self, mesh, filename_prefix, file_format, reorient_vertices):
        vertices = mesh.vertices.detach().cpu().numpy()
        faces = mesh.faces.detach().cpu().numpy()
        vertices = _reorient(vertices, reorient_vertices)
        tm = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
        path = _export_trimesh(tm, filename_prefix, file_format)
        print(f"[Orbit3D Export] mesh: {len(vertices)} vertices, {len(faces)} faces")
        return (path, int(len(vertices)), int(len(faces)))
