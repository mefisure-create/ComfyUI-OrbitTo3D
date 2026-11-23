"""Export exact production SS conditioning; no denoising or geometry changes."""
import json
import os
from pathlib import Path
import shutil
import tempfile
import time
import torch
from safetensors.torch import save_file
from ..orbit_nodes import Orbit3DSparseGenerator, _require_pixal3d_mv


class Orbit3DExportSS64TrainingConditioning:
    CATEGORY = "Orbit to 3D/Experimental/Training"
    FUNCTION = "export"
    OUTPUT_NODE = True
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("report_path",)

    @classmethod
    def INPUT_TYPES(cls):
        src = Orbit3DSparseGenerator.INPUT_TYPES()["required"]
        return {"required": {
            "pipeline": ("TRELLIS2PIPELINE",),
            "pixal3d_mv_views": ("PIXAL3D_MV_VIEWS",),
            "object_id": ("STRING", {"default": "Item_03"}),
            "output_dir": ("STRING", {"default": "/home/ai/orbit3d-gt-dataset/training_dataset/Item_03/conditioning/views_120"}),
            "source_manifest": ("STRING", {"default": "", "tooltip": "Optional provenance: path of the Unified Cache manifest used by the upstream nodes."}),
            "expected_views": ("INT", {"default": 120, "min": 1, "max": 360}),
            "seed": ("INT", {"default": 1234, "min": 0, "max": 2147483647}),
            **{k: src[k] for k in (
                "ss_visibility_mode", "ss_occlusion_floor", "ss_occlusion_margin_voxels",
                "ss_occlusion_tau_voxels", "ss_anchor_band_voxels", "ss_anchored_floor")},
        }}

    @staticmethod
    def _tensor(t, name):
        if not torch.is_tensor(t):
            raise TypeError(f"{name} is not a tensor")
        result = t.detach().to("cpu").contiguous()
        if not result.is_floating_point() or not torch.isfinite(result).all().item():
            raise ValueError(f"Invalid conditioning tensor {name}")
        return result

    @torch.no_grad()
    def export(self, pipeline, pixal3d_mv_views, object_id, output_dir, source_manifest,
               expected_views, seed, ss_visibility_mode, ss_occlusion_floor,
               ss_occlusion_margin_voxels, ss_occlusion_tau_voxels,
               ss_anchor_band_voxels, ss_anchored_floor):
        start = time.monotonic()
        _require_pixal3d_mv(pipeline)
        if not str(output_dir).strip() or not str(object_id).strip():
            raise ValueError("object_id and output_dir must be nonempty")
        out = Path(output_dir).expanduser().resolve()
        if out.exists():
            raise FileExistsError(f"Refusing to overwrite {out}")
        source = str(source_manifest).strip()
        if source and not Path(source).expanduser().is_file():
            raise FileNotFoundError(f"Source manifest not found: {source}")
        views = dict(pixal3d_mv_views)
        transform = views["transform_matrix"]
        if transform.ndim != 4 or tuple(transform.shape[-2:]) != (4, 4):
            raise ValueError(f"Unexpected camera shape: {transform.shape}")
        B, V = map(int, transform.shape[:2])
        if B != 1 or V != int(expected_views):
            raise ValueError(f"Expected one object and {expected_views} views; got B={B}, V={V}")
        names = list(views.get("view_names", [f"view{i:02d}" for i in range(V)]))
        if len(names) != V:
            raise ValueError("Invalid view_names length")
        mode = str(ss_visibility_mode).strip().lower()
        if mode not in ("all_views", "soft_occlusion", "anchored_soft_occlusion"):
            raise ValueError(f"Invalid SS visibility mode: {mode}")
        params = dict(floor=float(ss_occlusion_floor), margin_voxels=float(ss_occlusion_margin_voxels),
                      tau_voxels=float(ss_occlusion_tau_voxels), anchor_band_voxels=float(ss_anchor_band_voxels),
                      anchored_floor=float(ss_anchored_floor))
        if not (0 < params["floor"] <= 1 and 0 < params["anchored_floor"] <= 1 and
                params["margin_voxels"] >= 0 and params["tau_voxels"] > 0 and params["anchor_band_voxels"] > 0):
            raise ValueError("Invalid SS occlusion parameters")
        if mode != "all_views" and views.get("ss_geometry") is None:
            raise ValueError("Production MoGe ss_geometry is missing")
        views["ss_visibility_mode"] = mode
        views["ss_soft_occlusion_params"] = params
        model_ref = str(pipeline._pretrained_args["models"]["sparse_structure_flow_model"])
        if "ss_flow_img_dit_1_3B_64_bf16_mv" not in model_ref:
            raise ValueError(f"Expected SS64 MV checkpoint; got {model_ref}")
        # Same seed setup and conditioning call as Trellis2SparseGenerator.process.
        Orbit3DSparseGenerator().seed_all(int(seed))
        extractor = pipeline.load_pixal3d_mv_image_cond_ss()
        try:
            fusion = str(getattr(extractor, "multiview_fusion", ""))
            if fusion != "weighted_average":
                raise ValueError(f"Expected production weighted_average, got {fusion}")
            grid = int(extractor.grid_resolution)
            image_size = int(extractor.image_size)
            result = pipeline.get_proj_cond_ss_mv(views, image_cond_model=extractor)
            if mode != "all_views":
                state = getattr(pipeline, "_ss_moge_diag_state", None)
                required = ("points", "mask", "alphas", "calc_mat", "camera_angle_x", "mesh_scale", "view_names", "cond_res")
                if state is None or any(state.get(k) is None for k in required):
                    raise RuntimeError("SS geometry state incomplete; refusing possible all-ones fallback")
            cond = result["cond"]
            tensors = {k: self._tensor(cond[k], k) for k in ("global", "proj")}
            if tensors["global"].ndim != 3 or tensors["proj"].ndim != 3 or any(t.shape[0] != B for t in tensors.values()):
                raise ValueError(f"Unexpected conditioning shapes: {[(k, tuple(v.shape)) for k,v in tensors.items()]}")
            if tensors["proj"].shape[1] != grid ** 3:
                raise ValueError("Projected conditioning does not match extractor grid")
            for k, t in tensors.items():
                neg = result["neg_cond"][k]
                if neg.shape != t.shape or torch.count_nonzero(neg).item():
                    raise ValueError(f"Unexpected nonzero or incompatible negative conditioning {k}")
            del result, cond
        finally:
            if not pipeline.keep_models_loaded:
                # Drop local reference before releasing pipeline-owned extractor.
                del extractor
                pipeline.unload_pixal3d_mv_image_cond_ss()
        out.parent.mkdir(parents=True, exist_ok=True)
        size = sum(t.numel() * t.element_size() for t in tensors.values())
        if shutil.disk_usage(out.parent).free < size + 64 * 1024**2:
            raise OSError("Insufficient free disk space for conditioning export")
        temp = Path(tempfile.mkdtemp(prefix=f".{out.name}.tmp-", dir=out.parent))
        try:
            payload = temp / "conditioning.safetensors"
            save_file(tensors, str(payload))
            cameras = {}
            for k in ("transform_matrix", "camera_angle_x", "camera_distance", "mesh_scale"):
                cameras[k] = torch.as_tensor(views[k]).detach().cpu().tolist()
            report = {
                "format": "orbit3d_ss_training_conditioning_v1", "object_id": str(object_id),
                "source_manifest": source or None, "view_count": V, "view_names": names,
                "camera_parameters": cameras, "sparse_structure_resolution": 64,
                "flow_checkpoint": model_ref, "pipeline_path": str(getattr(pipeline, "path", "")),
                "fusion": fusion, "ss_visibility_mode": mode, "ss_soft_occlusion_params": params,
                "extractor_grid_resolution": grid, "extractor_image_size": image_size,
                "seed": int(seed), "negative_conditioning": "zeros_like", "dtype_policy": "preserve_original",
                "tensors": {k: {"shape": list(t.shape), "dtype": str(t.dtype), "bytes": t.numel()*t.element_size()} for k,t in tensors.items()},
                "tensor_bytes": size, "file_bytes": payload.stat().st_size,
                "conditioning_seconds": time.monotonic() - start,
                "payload": "conditioning.safetensors",
            }
            (temp / "manifest.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)+"\n", encoding="utf-8")
            if out.exists():
                raise FileExistsError(f"Refusing to overwrite {out}")
            os.rename(temp, out)
        except BaseException:
            shutil.rmtree(temp, ignore_errors=True)
            raise
        print(f"[Orbit SS training export] {object_id}: {V} views, {size/1024**2:.3f} MiB, {out}", flush=True)
        return (str(out / "manifest.json"),)
