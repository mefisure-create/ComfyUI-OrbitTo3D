"""Read-only SS64 structural audit for Pixal3D.

Consumes the *saved* pre-Shape SS64 Flow latent, optionally compares an
independent (or downsampled) SS32 occupancy, and exports 3D diagnostics.

The audit NEVER modifies the latent, SS occupancy, model weights, or production
nodes. In particular, coarse-supported EMPTY voxels are *not* a fill mask.
"""
from __future__ import annotations

import gc
import json
import struct
from datetime import datetime
from pathlib import Path

import numpy as np
import torch


def _resolve_latent_path(path: str) -> Path:
    if not isinstance(path, str) or not path.strip():
        raise ValueError("source_latent_path must point to result_latent.safetensors or its containing directory")
    p = Path(path.strip()).expanduser()
    if p.is_dir():
        p = p / "result_latent.safetensors"
    if not p.is_file():
        raise FileNotFoundError(f"Cannot find SS64 latent: {p}")
    return p


def _load_latent(path: str) -> tuple[torch.Tensor, Path]:
    from safetensors.torch import load_file
    p = _resolve_latent_path(path)
    tensors = load_file(str(p), device="cpu")
    if "latent" not in tensors:
        raise ValueError(f"Missing 'latent' tensor in {p}; found {list(tensors.keys())}")
    z = tensors["latent"]
    if tuple(z.shape) != (1, 8, 16, 16, 16):
        raise ValueError(f"Expected saved SS64 Flow latent [1,8,16,16,16], got {tuple(z.shape)}")
    if not bool(torch.isfinite(z).all()):
        raise ValueError("Saved SS64 Flow latent contains NaN or Inf")
    return z, p


def _volume_from_coords(coords: torch.Tensor, resolution: int = 32) -> np.ndarray:
    if not isinstance(coords, torch.Tensor) or coords.ndim != 2 or coords.shape[1] != 4:
        raise ValueError("SS32 COORDS must be an integer tensor [N,4]")
    if coords.is_floating_point() or coords.is_complex():
        raise ValueError("SS32 COORDS must have integer dtype")
    c = coords.detach().cpu().numpy().astype(np.int64, copy=False)
    if not len(c) or np.any(c[:, 0] != 0) or np.any(c[:, 1:] < 0) or np.any(c[:, 1:] >= resolution):
        raise ValueError(f"SS32 coordinates must be nonempty batch-0 coords within [0,{resolution-1}]")
    linear = np.ravel_multi_index(c[:, 1:].T, (resolution,) * 3)
    if len(np.unique(linear)) != len(linear):
        raise ValueError("Duplicate SS32 coordinates")
    volume = np.zeros((resolution,) * 3, dtype=bool)
    volume[c[:, 1], c[:, 2], c[:, 3]] = True
    return volume


def _coarse_from_64(occupancy: np.ndarray) -> np.ndarray:
    if occupancy.shape != (64, 64, 64):
        raise ValueError("Expected 64^3 occupancy")
    # Exact 2x2x2 max pool, matching the stock pipeline for resolution=32.
    return occupancy.reshape(32, 2, 32, 2, 32, 2).any(axis=(1, 3, 5))


def _expand_32(occupancy: np.ndarray) -> np.ndarray:
    if occupancy.shape != (32, 32, 32):
        raise ValueError("Expected 32^3 occupancy")
    return occupancy.repeat(2, 0).repeat(2, 1).repeat(2, 2)


def _empty_space_components(occupied: np.ndarray) -> dict:
    from scipy import ndimage as ndi
    empty = ~occupied
    s6 = ndi.generate_binary_structure(3, 1)
    s26 = np.ones((3, 3, 3), dtype=bool)
    # A void closed under 26-connectivity is the most conservative closed-cavity signal.
    # Under 6-connectivity diagonal escape paths are disallowed, so more cavities appear.
    closed6 = ndi.binary_fill_holes(occupied, structure=s6) & empty
    closed26 = ndi.binary_fill_holes(occupied, structure=s26) & empty
    six_only = closed6 & ~closed26
    exterior26 = empty & ~closed26
    return {
        "closed_6": closed6,
        "closed_26": closed26,
        "six_only": six_only,
        "exterior_26": exterior26,
        "s6": s6,
        "s26": s26,
    }


def _component_summary(mask: np.ndarray, connectivity: np.ndarray) -> dict:
    from scipy import ndimage as ndi
    labeled, num = ndi.label(mask, structure=connectivity)
    if not num:
        return {"components": 0, "voxels": 0, "largest": [], "largest_boxes": []}
    sizes = np.bincount(labeled.ravel())[1:]
    ids = np.argsort(sizes)[::-1][:10] + 1
    # Coordinates are x,y,z in SS decoder grid, inclusive bounding boxes.
    boxes = []
    for ident in ids:
        pts = np.argwhere(labeled == ident)
        boxes.append({"voxels": int(len(pts)), "min_xyz": pts.min(0).tolist(), "max_xyz": pts.max(0).tolist()})
    return {"components": int(num), "voxels": int(mask.sum()),
            "largest": [int(sizes[i - 1]) for i in ids], "largest_boxes": boxes}


def _logit_stats(logits: np.ndarray, mask: np.ndarray) -> dict:
    v = logits[mask]
    if not v.size:
        return {"voxels": 0}
    q = np.percentile(v, [5, 25, 50, 75, 95])
    return {"voxels": int(v.size), "mean": float(v.mean()),
            "p05_p25_p50_p75_p95": [float(x) for x in q],
            "fraction_near_zero_abs_le_0_25": float(np.mean(np.abs(v) <= .25)),
            "fraction_near_zero_abs_le_0_5": float(np.mean(np.abs(v) <= .5)),
            "fraction_confident_empty_le_minus_1": float(np.mean(v <= -1))}


def _audit_volumes(occ: np.ndarray, logits: np.ndarray,
                   coarse32: np.ndarray | None = None, deep_support_voxels: float = 2.0):
    from scipy import ndimage as ndi
    if occ.shape != (64,) * 3 or logits.shape != (64,) * 3:
        raise ValueError("Expect 64^3 occupancy and logits")
    if not np.array_equal(occ, logits > 0):
        raise ValueError("Occupancy/logits threshold mismatch")
    true_coarse32 = _coarse_from_64(occ)
    support32 = true_coarse32 if coarse32 is None else coarse32
    support64 = _expand_32(support32)
    voids = _empty_space_components(occ)
    coarse_supported_empty = support64 & ~occ
    # This is a *visual diagnostic only*: genuine exterior gaps can be inside
    # the coarse envelope. It must NOT be used as a repair mask by default.
    deep_external = coarse_supported_empty & voids["exterior_26"] & (
        ndi.distance_transform_edt(support64) >= deep_support_voxels
    )
    surface = occ & ~ndi.binary_erosion(occ, structure=voids["s6"], border_value=0)
    coarse_inter = int(np.count_nonzero(true_coarse32 & support32))
    coarse_union = int(np.count_nonzero(true_coarse32 | support32))
    classes = {
        "occupied_original": occ,
        "surface_original": surface,
        "closed_void_26": voids["closed_26"],
        "closed_void_6_only": voids["six_only"],
        "coarse_supported_empty": coarse_supported_empty,
        "coarse_supported_exterior_empty": coarse_supported_empty & voids["exterior_26"],
        "deep_coarse_supported_exterior_empty": deep_external,
        "original_occupied_outside_coarse_support": occ & ~support64,
        "near_threshold_empty_within_coarse_support": coarse_supported_empty & (logits >= -.5),
    }
    report = {
        "original_occupied_voxels": int(occ.sum()),
        "original_surface_voxels_6_neighbor": int(surface.sum()),
        "source_ss32": "connected_ss32_coords" if coarse32 is not None else "maxpool_of_the_same_ss64_not_independent_evidence",
        "source_ss32_voxels": int(support32.sum()),
        "ss64_downsampled_32_voxels": int(true_coarse32.sum()),
        "ss32_ss64_downsample_iou": float(coarse_inter / coarse_union) if coarse_union else 1.0,
        "ss32_only_coarse_cells": int((support32 & ~true_coarse32).sum()),
        "ss64_only_coarse_cells": int((true_coarse32 & ~support32).sum()),
        "closed_voids_6_connectivity": _component_summary(voids["closed_6"], voids["s6"]),
        "closed_voids_26_connectivity": _component_summary(voids["closed_26"], voids["s26"]),
        "six_connectivity_only_voids": _component_summary(voids["six_only"], voids["s6"]),
        "coarse_supported_exterior_empty_voxels": int(classes["coarse_supported_exterior_empty"].sum()),
        "deep_coarse_supported_exterior_empty_voxels": int(deep_external.sum()),
        "original_occupied_outside_coarse_support_voxels": int(classes["original_occupied_outside_coarse_support"].sum()),
        "logits_by_region": {
            key: _logit_stats(logits, classes[key]) for key in (
                "occupied_original", "closed_void_26", "closed_void_6_only",
                "coarse_supported_exterior_empty", "deep_coarse_supported_exterior_empty",
                "near_threshold_empty_within_coarse_support")
        },
        "interpretation_warning": (
            "Closed cavity != Shape512 hole. Empty within an occupied SS32 block does not "
            "imply it should be filled. Open cavities can connect to the external background. "
            "These masks are diagnostics, NOT repair targets."
        ),
    }
    return classes, report


def _write_ply_points(path: Path, mask: np.ndarray, rgb: tuple[int, int, int]) -> int:
    vox = np.argwhere(mask)
    out = np.empty(len(vox), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                                    ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    for i, name in enumerate(("x", "y", "z")):
        out[name] = (vox[:, i].astype(np.float32) + .5) / 64.0 - .5
    for i, name in enumerate(("red", "green", "blue")):
        out[name] = rgb[i]
    header = ("ply\nformat binary_little_endian 1.0\n"
              "comment SS64 voxel-center point cloud; XYZ = (index + 0.5)/64 - 0.5\n"
              f"element vertex {len(vox)}\n"
              "property float x\nproperty float y\nproperty float z\n"
              "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
    with path.open("wb") as f:
        f.write(header.encode("ascii"))
        f.write(out.tobytes())
    return len(vox)


def _write_overlay_ply(path: Path, classes: dict) -> int:
    # Priority: missing-space diagnostics over occupied source voxels.
    # Avoid generating huge copies; 64^3 voxels is at most 262144 points.
    palette = [
        ("occupied_original", (65, 164, 217)),
        ("deep_coarse_supported_exterior_empty", (255, 186, 58)),
        ("closed_void_6_only", (244, 138, 64)),
        ("closed_void_26", (240, 64, 70)),
        ("original_occupied_outside_coarse_support", (202, 85, 224)),
    ]
    rgb = np.zeros((64, 64, 64, 3), dtype=np.uint8)
    visible = np.zeros((64, 64, 64), dtype=bool)
    for key, color in palette:
        m = classes[key]
        rgb[m] = color
        visible |= m
    vox = np.argwhere(visible)
    dtype = [("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
             ("red", "u1"), ("green", "u1"), ("blue", "u1")]
    out = np.empty(len(vox), dtype=dtype)
    for i, name in enumerate(("x", "y", "z")):
        out[name] = (vox[:, i].astype(np.float32) + .5) / 64.0 - .5
    colors = rgb[visible]
    for i, name in enumerate(("red", "green", "blue")):
        out[name] = colors[:, i]
    header = ("ply\nformat binary_little_endian 1.0\n"
              "comment Blue=original, Red=closed26, Orange=6-only, Yellow=deep external coarse empty, Magenta=occupied outside coarse\n"
              f"element vertex {len(vox)}\n"
              "property float x\nproperty float y\nproperty float z\n"
              "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
    with path.open("wb") as f:
        f.write(header.encode("ascii"))
        f.write(out.tobytes())
    return len(vox)


def _write_montage(path: Path, classes: dict) -> None:
    from PIL import Image, ImageDraw
    # 4x4 z-planes. 4-voxel spacing, nearest-neighbor enlarged for readability.
    samples = list(range(2, 64, 4))  # z = 2,6,...,62
    tile_px, label_h = 192, 22
    result = Image.new("RGB", (tile_px * 4, (tile_px + label_h) * 4), (24, 26, 30))
    draw = ImageDraw.Draw(result)
    for idx, z in enumerate(samples):
        pix = np.full((64, 64, 3), (24, 26, 30), dtype=np.uint8)
        # x rows and y columns; colors are intentional, not geometric material.
        for key, color in (
            ("occupied_original", (65, 164, 217)),
            ("deep_coarse_supported_exterior_empty", (255, 186, 58)),
            ("closed_void_6_only", (244, 138, 64)),
            ("closed_void_26", (240, 64, 70)),
            ("original_occupied_outside_coarse_support", (202, 85, 224)),
        ):
            pix[classes[key][:, :, z]] = color
        im = Image.fromarray(pix, mode="RGB").resize((tile_px, tile_px), resample=Image.Resampling.NEAREST)
        col, row = idx % 4, idx // 4
        x0, y0 = col * tile_px, row * (tile_px + label_h)
        result.paste(im, (x0, y0 + label_h))
        draw.text((x0 + 5, y0 + 3), f"z={z:02d}  x downward  y right", fill=(235, 235, 235))
    result.save(path)


def _standalone_decoder(pipeline):
    """Load only SS Decoder (not the 5GB SS Flow). Reuse loaded instance if any."""
    if not getattr(pipeline, "isPixal3DMV", False):
        raise ValueError("Requires Pixal3D MV pipeline loaded by Orbit3DLoadModel")
    current = pipeline.models.get("sparse_structure_decoder")
    if current is not None:
        return current, False
    from ..trellis2 import models
    ckpt = pipeline._pretrained_args["models"]["sparse_structure_decoder"]
    if getattr(pipeline, "isPixal3D", False):
        ckpt = f"{pipeline.path}/{ckpt}"
    decoder = models.from_pretrained(ckpt)
    decoder.eval()
    return decoder, True


class Orbit3DSS64StructuralAuditExperimental:
    """Read-only decoder-logit and cavity topology audit (no Flow, no repair)."""
    CATEGORY = "Orbit to 3D/Experimental"
    FUNCTION = "process"
    RETURN_TYPES = ("COORDS", "INT", "TRELLIS2PIPELINE", "STRING", "STRING")
    RETURN_NAMES = ("original_ss64_coords", "ss_resolution", "pipeline", "report_json", "audit_folder")
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "pipeline": ("TRELLIS2PIPELINE",),
                "source_latent_path": ("STRING", {
                    "default": "/home/ai/ComfyUI/output/orbit3d_ss_latent_refinement/gaussian_baseline_seed1234_t1.000_r4.00/result_latent.safetensors",
                    "multiline": False,
                }),
                "output_dir": ("STRING", {"default": "", "multiline": False}),
                "deep_support_voxels": ("FLOAT", {"default": 2.0, "min": 0.5, "max": 8.0, "step": 0.5}),
                "export_ply": ("BOOLEAN", {"default": True}),
                "export_montage": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "ss32_coords": ("COORDS",),
                "ss32_resolution": ("INT", {"forceInput": True}),
            },
        }

    @torch.no_grad()
    def process(self, pipeline, source_latent_path, output_dir, deep_support_voxels,
                export_ply, export_montage, ss32_coords=None, ss32_resolution=None):
        if (ss32_coords is None) != (ss32_resolution is None):
            raise ValueError("Connect both ss32_coords and ss32_resolution, or neither")
        if ss32_coords is not None and int(ss32_resolution) != 32:
            raise ValueError("Expected ss32_resolution=32")
        z, source_path = _load_latent(source_latent_path)
        coarse32 = _volume_from_coords(ss32_coords) if ss32_coords is not None else None
        decoder, owned = _standalone_decoder(pipeline)
        initial_device = next(decoder.parameters()).device
        target_device = torch.device(pipeline.device)
        # User can leave output_dir empty; output is always a newly-created folder.
        if output_dir.strip():
            base = Path(output_dir.strip()).expanduser()
        else:
            import folder_paths
            base = Path(folder_paths.get_output_directory()) / "orbit3d_ss_structural_audit"
        base.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        audit_root = base / f"audit_ss64_{stamp}"
        audit_root.mkdir(parents=False, exist_ok=False)
        try:
            decoder.eval()
            decoder.to(target_device)
            input_dtype = next(decoder.parameters()).dtype
            decoded = decoder(z.to(device=target_device, dtype=input_dtype))
            if tuple(decoded.shape) != (1, 1, 64, 64, 64):
                raise RuntimeError(f"SS Decoder produced unexpected shape {tuple(decoded.shape)}")
            if not bool(torch.isfinite(decoded).all()):
                raise RuntimeError("SS Decoder produced non-finite logits")
            logits = decoded[0, 0].detach().float().cpu().numpy().copy()
            del decoded
        finally:
            if owned:
                decoder.cpu()
                del decoder
            else:
                decoder.to(initial_device)
            if getattr(pipeline, "low_vram", False):
                pipeline._cleanup_cuda()
            gc.collect()
        occupied = logits > 0
        classes, measurements = _audit_volumes(occupied, logits, coarse32, float(deep_support_voxels))
        report = {
            "experiment": "SS64 Structural Audit, read-only",
            "source_latent_path": str(source_path),
            "source_latent_shape": list(z.shape),
            "decoder": "Pixal3D sparse_structure_decoder, logits > 0 for original occupancy",
            "deep_support_voxels": float(deep_support_voxels),
            "volume_units": "64^3 voxels; x/y/z correspond to coords columns 1/2/3",
            "measurements": measurements,
        }
        # Checkpoints are diagnostics, never passed as suggested fill masks.
        from safetensors.torch import save_file
        save_file({"logits": torch.from_numpy(logits[None, None].copy())}, str(audit_root / "original_logits.safetensors"))
        np.savez_compressed(audit_root / "audit_masks.npz", **classes)
        idx = np.argwhere(occupied)
        coords = torch.from_numpy(np.column_stack((np.zeros(len(idx), dtype=np.int32), idx.astype(np.int32))))
        torch.save({"coords": coords}, str(audit_root / "original_ss64_coords.pt"))
        if export_ply:
            paths = {
                "original_ss64.ply": ("occupied_original", (65, 164, 217)),
                "closed_void_26.ply": ("closed_void_26", (240, 64, 70)),
                "closed_void_6_only.ply": ("closed_void_6_only", (244, 138, 64)),
                "coarse_supported_exterior_empty.ply": ("coarse_supported_exterior_empty", (255, 186, 58)),
                "deep_coarse_supported_exterior_empty.ply": ("deep_coarse_supported_exterior_empty", (255, 186, 58)),
                "occupied_outside_coarse.ply": ("original_occupied_outside_coarse_support", (202, 85, 224)),
            }
            for filename, (mask_name, color) in paths.items():
                _write_ply_points(audit_root / filename, classes[mask_name], color)
            _write_overlay_ply(audit_root / "overlay.ply", classes)
        if export_montage:
            _write_montage(audit_root / "z_slices.png", classes)
        report_text = json.dumps(report, ensure_ascii=False, indent=2)
        (audit_root / "report.json").write_text(report_text, encoding="utf-8")
        print("[Orbit3D SS Structural Audit]", str(audit_root),
              "occupied=", int(occupied.sum()),
              "closed26=", int(classes["closed_void_26"].sum()),
              "open_coarse_empty=", int(classes["coarse_supported_exterior_empty"].sum()), flush=True)
        return (coords, 64, pipeline, report_text, str(audit_root))
