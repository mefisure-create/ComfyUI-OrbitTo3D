"""Isolated Pixal3D SS latent-recycling and SS32->SS64 re-encoding experiments.

No monkeypatches and no changes to production samplers or pipeline methods.
The SS32 occupancy route is *not* a trained conditional 32->64 model.
"""
from __future__ import annotations

import gc
import json
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F


def _finite(t: torch.Tensor, label: str) -> torch.Tensor:
    if not bool(torch.isfinite(t).all()):
        raise FloatingPointError(f"{label} contains NaN/Inf")
    return t


def _stats(t: torch.Tensor) -> dict:
    v = _finite(t.detach().float(), "statistics input")
    return {
        "shape": list(t.shape), "dtype": str(t.dtype),
        "mean": float(v.mean().item()), "std": float(v.std().item()),
        "min": float(v.min().item()), "max": float(v.max().item()),
        "rms": float(v.square().mean().sqrt().item()),
    }


def _coords_to_64(coords: torch.Tensor) -> torch.Tensor:
    if not isinstance(coords, torch.Tensor) or coords.ndim != 2 or coords.shape[1] != 4:
        raise ValueError("SS32 coords must be a [N,4] tensor")
    if coords.is_floating_point() or coords.is_complex() or len(coords) == 0:
        raise ValueError("SS32 coords must be nonempty integer occupancy")
    c = coords.detach().cpu().long()
    if bool((c[:, 0] != 0).any()) or bool((c[:, 1:] < 0).any()) or bool((c[:, 1:] >= 32).any()):
        raise ValueError("SS32 coordinates must be batch 0 and in [0,31]^3")
    if torch.unique(c, dim=0).shape[0] != c.shape[0]:
        raise ValueError("SS32 coordinates contain duplicates")
    occupancy = torch.zeros((1, 1, 32, 32, 32), dtype=torch.float32)
    occupancy[0, 0, c[:, 1], c[:, 2], c[:, 3]] = 1.0
    return F.interpolate(occupancy, size=(64, 64, 64), mode="nearest")


def _decode_logits(decoder, latent: torch.Tensor) -> torch.Tensor:
    return _finite(decoder(latent), "SS decoder output")


def _coords_from_logits(logits: torch.Tensor) -> torch.Tensor:
    if logits.shape != (1, 1, 64, 64, 64):
        raise ValueError(f"Expected SS decoder output [1,1,64,64,64], got {tuple(logits.shape)}")
    coords = torch.argwhere(logits > 0)[:, [0, 2, 3, 4]].int().cpu()
    if coords.shape[0] == 0:
        raise RuntimeError("SS decoder produced empty occupancy")
    return coords


def _warped_schedule(start_t: float, steps: int, rescale_t: float) -> list:
    """Physical Flow t -> inverse official warp -> uniform parameter -> warp.

    The affine corruption formula uses physical start_t, not unwarped time.
    """
    if not (0.0 < start_t <= 1.0):
        raise ValueError("start_t must be in (0,1]")
    if steps < 1 or rescale_t <= 0:
        raise ValueError("steps and rescale_t must be strictly positive")
    u_start = start_t / (rescale_t - (rescale_t - 1.0) * start_t)
    u = np.linspace(u_start, 0.0, steps + 1, dtype=np.float64)
    t = rescale_t * u / (1.0 + (rescale_t - 1.0) * u)
    t[0], t[-1] = start_t, 0.0
    seq = t.tolist()
    if not all(seq[i] > seq[i + 1] for i in range(len(seq) - 1)):
        raise ValueError("Nondecreasing physical timestep schedule")
    return seq


def _corrupt(x0: torch.Tensor, eps: torch.Tensor, t: float, sigma_min: float) -> torch.Tensor:
    return _finite((1.0 - t) * x0 + (sigma_min + (1.0 - sigma_min) * t) * eps, "x_t")


@torch.no_grad()
def _integrate(model, sampler, x_t, cond, steps, start_t, rescale_t,
               guidance_strength, guidance_rescale, guidance_interval, verbose=False):
    """Use stock sample_once (including CFG/interval/rescale) but change start time.

    This intentionally does not enable custom DINO lock or alternate solvers.
    """
    seq = _warped_schedule(float(start_t), int(steps), float(rescale_t))
    x = x_t
    for idx, (t, t_next) in enumerate(zip(seq, seq[1:])):
        out = sampler.sample_once(
            model, x, t, t_next, cond=cond["cond"], neg_cond=cond["neg_cond"],
            guidance_strength=float(guidance_strength),
            guidance_rescale=float(guidance_rescale),
            guidance_interval=tuple(guidance_interval),
        )
        x = _finite(out.pred_x_prev, f"Flow step {idx} output")
        if verbose:
            print(f"[Orbit3D SS Latent] step {idx+1}/{steps}: physical t={t:.6f} -> {t_next:.6f}", flush=True)
    return x


def _seeded_noise(shape, device, seed: int) -> torch.Tensor:
    # A local RNG avoids depending on global torch/random/NumPy seeds.
    gen = torch.Generator(device=device).manual_seed(int(seed))
    return torch.randn(tuple(shape), generator=gen, device=device, dtype=torch.float32)


def _get_encoder(pipeline, checkpoint: str):
    from ..trellis2 import models
    import folder_paths
    ckpt = checkpoint.strip()
    if not ckpt:
        local = Path(folder_paths.models_dir) / "microsoft/TRELLIS-image-large/ckpts/ss_enc_conv3d_16l8_fp16"
        if local.with_suffix(".json").is_file() and local.with_suffix(".safetensors").is_file():
            ckpt = str(local)
        else:
            raise FileNotFoundError(
                "SS Encoder not found locally. Download microsoft/TRELLIS-image-large "
                "ckpts/ss_enc_conv3d_16l8_fp16.json and .safetensors into "
                f"{local.parent}, or set encoder_checkpoint explicitly."
            )
    if (ckpt.startswith("/") or ckpt.startswith(".")) and not (
        Path(ckpt + ".json").is_file() and Path(ckpt + ".safetensors").is_file()
    ):
        raise FileNotFoundError(f"Encoder checkpoint requires .json and .safetensors: {ckpt}")
    encoder = models.from_pretrained(ckpt)
    if encoder.__class__.__name__ != "SparseStructureEncoder":
        raise TypeError(f"Expected SparseStructureEncoder, got {encoder.__class__.__name__}")
    if getattr(encoder, "in_channels", None) != 1 or getattr(encoder, "latent_channels", None) != 8:
        raise ValueError("Encoder must accept 1-channel occupancy and output 8 latent channels")
    encoder.eval()
    return encoder, ckpt


def _save_state(root: Path, key: str, tensor: torch.Tensor):
    from safetensors.torch import save_file
    save_file({"latent": _finite(tensor.detach().float().cpu().contiguous(), key)}, str(root / f"{key}.safetensors"))


def _load_state(path: str) -> torch.Tensor:
    from safetensors.torch import load_file
    if not path.strip():
        raise ValueError("source_latent_path must be set for saved_ss64_latent")
    data = load_file(str(Path(path).expanduser()), device="cpu")
    if "latent" not in data:
        raise ValueError("Saved latent file must contain 'latent' tensor")
    return _finite(data["latent"], "saved latent")


class Orbit3DSS32SS64LatentRefinementExperimental:
    DEPRECATED = True
    CATEGORY = "Orbit to 3D/Experimental"
    FUNCTION = "process"
    RETURN_TYPES = ("COORDS", "INT", "TRELLIS2PIPELINE", "COORDS", "INT", "STRING", "STRING")
    RETURN_NAMES = ("ss64_coords", "ss_resolution", "pipeline", "base_ss64_coords", "base_voxel_count", "report_json", "checkpoint_folder")
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "pipeline": ("TRELLIS2PIPELINE",),
                "pixal3d_mv_views": ("PIXAL3D_MV_VIEWS",),
                "source_mode": (["reencode_ss32", "recycle_flow64", "saved_ss64_latent", "gaussian_baseline"], {"default": "reencode_ss32"}),
                "start_t": ("FLOAT", {"default": 0.5, "min": 0.01, "max": 1.0, "step": 0.01}),
                "steps": ("INT", {"default": 12, "min": 1, "max": 100}),
                "base_steps": ("INT", {"default": 12, "min": 1, "max": 100}),
                "seed": ("INT", {"default": 1234, "min": 0, "max": 2147483647}),
                "guidance_strength": ("FLOAT", {"default": 6.5, "min": 0.0, "max": 99.99, "step": 0.01}),
                "guidance_rescale": ("FLOAT", {"default": 0.05, "min": 0.0, "max": 1.0, "step": 0.01}),
                "guidance_interval_start": ("FLOAT", {"default": 0.1, "min": 0.0, "max": 1.0, "step": 0.01}),
                "guidance_interval_end": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01}),
                "rescale_t": ("FLOAT", {"default": 4.0, "min": 0.01, "max": 9.99, "step": 0.01}),
                "encoder_checkpoint": ("STRING", {"default": "", "multiline": False}),
                "source_latent_path": ("STRING", {"default": "", "multiline": False}),
                "min_encoder_roundtrip_iou": ("FLOAT", {"default": 0.35, "min": 0.0, "max": 1.0, "step": 0.05}),
                "save_checkpoints": ("BOOLEAN", {"default": True}),
                "checkpoint_dir": ("STRING", {"default": "", "multiline": False}),
                "ss_visibility_mode": (["all_views", "soft_occlusion", "anchored_soft_occlusion"], {"default": "anchored_soft_occlusion"}),
                "ss_occlusion_floor": ("FLOAT", {"default": 0.35, "min": 0.05, "max": 1.0, "step": 0.05}),
                "ss_occlusion_margin_voxels": ("FLOAT", {"default": 1.5, "min": 0.0, "max": 6.0, "step": 0.25}),
                "ss_occlusion_tau_voxels": ("FLOAT", {"default": 1.5, "min": 0.25, "max": 8.0, "step": 0.25}),
                "ss_anchor_band_voxels": ("FLOAT", {"default": 1.5, "min": 0.25, "max": 4.0, "step": 0.25}),
                "ss_anchored_floor": ("FLOAT", {"default": 0.5, "min": 0.1, "max": 1.0, "step": 0.05}),
                "verbose": ("BOOLEAN", {"default": False}),
            },
            "optional": {
                "ss32_coords": ("COORDS",),
                "ss32_resolution": ("INT", {"forceInput": True}),
            },
        }

    @torch.no_grad()
    def process(self, pipeline, pixal3d_mv_views, source_mode, start_t, steps, base_steps,
                seed, guidance_strength, guidance_rescale, guidance_interval_start,
                guidance_interval_end, rescale_t, encoder_checkpoint, source_latent_path,
                min_encoder_roundtrip_iou, save_checkpoints, checkpoint_dir,
                ss_visibility_mode, ss_occlusion_floor, ss_occlusion_margin_voxels,
                ss_occlusion_tau_voxels, ss_anchor_band_voxels, ss_anchored_floor, verbose,
                ss32_coords=None, ss32_resolution=None):
        if not getattr(pipeline, "isPixal3DMV", False):
            raise ValueError("Requires Pixal3D MultiView pipeline")
        if not isinstance(pixal3d_mv_views, dict):
            raise ValueError("pixal3d_mv_views must be the existing MultiView Config output")
        if source_mode == "reencode_ss32" and (ss32_coords is None or int(ss32_resolution or 0) != 32):
            raise ValueError("reencode_ss32 requires connected SS32 COORDS and resolution=32")
        if float(guidance_interval_start) > float(guidance_interval_end):
            raise ValueError("guidance_interval_start cannot exceed guidance_interval_end")
        if source_mode == "gaussian_baseline" and abs(float(start_t) - 1.0) > 1e-8:
            raise ValueError("gaussian_baseline must use start_t=1; no coarse latent is used")
        if source_mode not in ("reencode_ss32", "recycle_flow64", "saved_ss64_latent", "gaussian_baseline"):
            raise ValueError(f"Invalid source_mode={source_mode!r}")
        _warped_schedule(float(start_t), int(steps), float(rescale_t))
        if ss_visibility_mode != "all_views" and pixal3d_mv_views.get("ss_geometry") is None:
            raise ValueError("ss_visibility_mode requires MoGe ss_geometry in MultiView Config")
        for label, value, lower, upper in (
            ("ss_occlusion_floor", ss_occlusion_floor, 0.0, 1.0),
            ("ss_occlusion_margin_voxels", ss_occlusion_margin_voxels, -0.001, 6.0),
            ("ss_occlusion_tau_voxels", ss_occlusion_tau_voxels, 0.0, 8.0),
            ("ss_anchor_band_voxels", ss_anchor_band_voxels, 0.0, 4.0),
            ("ss_anchored_floor", ss_anchored_floor, 0.0, 1.0),
        ):
            if not lower < float(value) <= upper:
                raise ValueError(f"{label} outside valid range")
        views = dict(pixal3d_mv_views)
        views["ss_visibility_mode"] = ss_visibility_mode
        views["ss_soft_occlusion_params"] = {
            "floor": float(ss_occlusion_floor), "margin_voxels": float(ss_occlusion_margin_voxels),
            "tau_voxels": float(ss_occlusion_tau_voxels), "anchor_band_voxels": float(ss_anchor_band_voxels),
            "anchored_floor": float(ss_anchored_floor),
        }
        from ..trellis2.pipelines import samplers
        device = torch.device(pipeline.device)
        interval = (float(guidance_interval_start), float(guidance_interval_end))
        sigma_min = float(pipeline._pretrained_args["sparse_structure_sampler"]["args"]["sigma_min"])
        sampler = samplers.FlowEulerGuidanceIntervalSampler(sigma_min=sigma_min)
        root: Optional[Path] = None
        report = {
            "experiment": "untrained SS64 Flow latent refinement", "mode": source_mode,
            "seed": int(seed), "start_t_physical": float(start_t), "steps": int(steps),
            "base_steps": int(base_steps), "sigma_min": sigma_min,
            "rescale_t": float(rescale_t), "guidance_strength": float(guidance_strength),
            "guidance_rescale": float(guidance_rescale), "guidance_interval": interval,
            "warning": "Occupancy IoU measures agreement, not surface quality. No trained 32->64 conditioning. No force fill.",
            "ss_visibility_mode": ss_visibility_mode, "ss_soft_occlusion_params": views["ss_soft_occlusion_params"],
        }
        if save_checkpoints:
            if checkpoint_dir.strip():
                base = Path(checkpoint_dir).expanduser()
            else:
                import folder_paths
                base = Path(folder_paths.get_output_directory()) / "orbit3d_ss_latent_refinement"
            root = base / f"{source_mode}_seed{int(seed)}_t{float(start_t):.3f}_r{float(rescale_t):.2f}"
            root.mkdir(parents=True, exist_ok=True)
        encoder = None
        cond = None
        flow_model = None
        decoder = None
        first_ss_coords = torch.empty((0, 4), dtype=torch.int32)
        try:
            # Reuse the same multi-view SS conditioning and image geometry logic.
            cond_model = pipeline.load_pixal3d_mv_image_cond_ss()
            try:
                cond = pipeline.get_proj_cond_ss_mv(views, image_cond_model=cond_model)
            finally:
                if not pipeline.keep_models_loaded:
                    pipeline.unload_pixal3d_mv_image_cond_ss()
            if pipeline.low_vram:
                cond = pipeline._cond_to(cond, pipeline.device)

            pipeline.load_sparse_structure_model()
            flow_model = pipeline.models["sparse_structure_flow_model"]
            decoder = pipeline.models["sparse_structure_decoder"]
            original_flow_device = next(flow_model.parameters()).device
            original_decoder_device = next(decoder.parameters()).device
            flow_model.to(device)
            flow_model.eval()
            if (int(flow_model.in_channels), int(flow_model.resolution)) != (8, 16):
                raise RuntimeError("Expected SS64 Flow latent [1,8,16,16,16]")
            shape = (1, 8, 16, 16, 16)
            # Separate deterministic streams: same initial noise, different corruption noise.
            base_noise = _seeded_noise(shape, device, int(seed))
            refine_noise = _seeded_noise(shape, device, int(seed) + 1)
            report["base_noise"] = _stats(base_noise)
            if source_mode == "gaussian_baseline":
                source = None
                x_t = base_noise
            elif source_mode == "saved_ss64_latent":
                source = _load_state(source_latent_path).to(device)
                report["source_latent_path"] = str(Path(source_latent_path).expanduser())
            elif source_mode == "recycle_flow64":
                source = _integrate(
                    flow_model, sampler, base_noise, cond, base_steps, 1.0, rescale_t,
                    guidance_strength, guidance_rescale, interval, verbose,
                )
                report["first_stage"] = "Full SS64 Flow from noise. This is NOT an independent SS32 generator."
            else:
                volume = _coords_to_64(ss32_coords)
                report["ss32_voxels"] = int(len(ss32_coords))
                report["ss32_source"] = "Input occupancy expanded 32->64. No SS32 Flow weights are used here."
                encoder, encoder_path = _get_encoder(pipeline, encoder_checkpoint)
                report["encoder_checkpoint"] = encoder_path
                # Offload the 5GB flow while running the separate 119MB encoder.
                flow_model.cpu()
                if pipeline.low_vram:
                    pipeline._cleanup_cuda()
                encoder.to(device)
                encoder_input = volume.to(device)
                source = _finite(encoder(encoder_input, sample_posterior=False).float(), "encoded SS32")
                report["encoder_source_stats"] = _stats(source)
                report["encoder_channel_mean"] = [float(v) for v in source.float().mean(dim=(0,2,3,4)).cpu().tolist()[0:8]]
                report["encoder_channel_std"] = [float(v) for v in source.float().std(dim=(0,2,3,4)).cpu().tolist()[0:8]]
                if source_latent_path.strip():
                    comparison = _load_state(source_latent_path).float()
                    if tuple(comparison.shape) != (1, 8, 16, 16, 16):
                        raise ValueError("Reference latent has wrong shape")
                    ref_mean = comparison.mean(dim=(0,2,3,4))
                    ref_std = comparison.std(dim=(0,2,3,4))
                    enc_mean = source.float().cpu().mean(dim=(0,2,3,4))
                    enc_std = source.float().cpu().std(dim=(0,2,3,4))
                    report["reference_latent_stats"] = _stats(comparison)
                    report["reference_channel_mean"] = ref_mean.tolist()
                    report["reference_channel_std"] = ref_std.tolist()
                    report["channel_std_ratio_encoded_to_flow"] = (enc_std / ref_std.clamp_min(1e-6)).tolist()
                    report["channel_mean_diff_encoded_minus_flow"] = (enc_mean - ref_mean).tolist()
                    del comparison
                encoder.cpu()
                del encoder
                encoder = None
                if pipeline.low_vram:
                    pipeline._cleanup_cuda()
                # Round-trip through the exact Pixal3D decoder being used for inference.
                decoder.to(device)
                reconstructed = _decode_logits(decoder, source.to(next(decoder.parameters()).dtype)) > 0
                original = (encoder_input > 0)
                intersection = int((original & reconstructed).sum().item())
                union = int((original | reconstructed).sum().item())
                iou = intersection / union if union else 0.0
                report["encoder_decoder_roundtrip_iou"] = round(iou, 6)
                report["reencoded_occupied_voxels"] = int(reconstructed.sum().item())
                report["expanded_input_occupied_voxels"] = int(original.sum().item())
                report["encoder_decoder_compatible_by_threshold"] = bool(iou >= float(min_encoder_roundtrip_iou))
                del reconstructed, original, encoder_input, volume
                decoder.cpu()
                if pipeline.low_vram:
                    pipeline._cleanup_cuda()
                if iou < float(min_encoder_roundtrip_iou):
                    raise RuntimeError(
                        f"Encoder->Pixal decoder occupancy IoU={iou:.4f} below required "
                        f"{min_encoder_roundtrip_iou}. This is an incompatible or low-fidelity "
                        "latent bridge. No Flow refinement has been run."
                    )
                flow_model.to(device)

            if source_mode != "gaussian_baseline":
                if tuple(source.shape) != shape:
                    raise RuntimeError(f"Source latent must have shape {shape}, got {tuple(source.shape)}")
                source = _finite(source.float(), "base latent")
                report["base_latent"] = _stats(source)
                x_t = _corrupt(source, refine_noise, float(start_t), sigma_min)
                report["noise"] = _stats(refine_noise)
            report["x_t"] = _stats(x_t)
            if root is not None:
                if source_mode != "gaussian_baseline":
                    _save_state(root, "base_latent", source)
                    _save_state(root, "refine_noise", refine_noise)
                _save_state(root, "x_t", x_t)
            # Flow model is needed only for integration. Decoder can be run after offload.
            final = _integrate(
                flow_model, sampler, x_t, cond, steps, start_t, rescale_t,
                guidance_strength, guidance_rescale, interval, verbose,
            )
            report["result_latent"] = _stats(final)
            if root is not None:
                _save_state(root, "result_latent", final)
            flow_model.cpu()
            if pipeline.low_vram:
                pipeline._cleanup_cuda()
            decoder.to(device)
            result_coords = _coords_from_logits(_decode_logits(decoder, final.to(next(decoder.parameters()).dtype)))
            report["result_voxels"] = int(len(result_coords))
            if source_mode != "gaussian_baseline":
                first_ss_coords = _coords_from_logits(_decode_logits(decoder, source.to(next(decoder.parameters()).dtype)))
                report["base_voxels"] = int(len(first_ss_coords))
                # Occupancy sets are small; do not infer mesh quality from this metric.
                flat_a = result_coords[:, 1].long() * 4096 + result_coords[:, 2].long() * 64 + result_coords[:, 3].long()
                flat_b = first_ss_coords[:, 1].long() * 4096 + first_ss_coords[:, 2].long() * 64 + first_ss_coords[:, 3].long()
                union_n = int(torch.unique(torch.cat((flat_a, flat_b))).numel())
                inter_n = int(len(flat_a) + len(flat_b) - union_n)
                report["occupancy_intersection"] = inter_n
                report["occupancy_iou_to_base"] = float(inter_n / union_n) if union_n else 0.0
            if root is not None:
                torch.save({"coords": result_coords}, str(root / "result_coords.pt"))
                if len(first_ss_coords):
                    torch.save({"coords": first_ss_coords}, str(root / "base_coords.pt"))
            report_text = json.dumps(report, ensure_ascii=False, indent=2)
            if root is not None:
                (root / "report.json").write_text(report_text, encoding="utf-8")
            print(f"[Orbit3D SS Latent Refinement] {source_mode}: "
                  f"base={len(first_ss_coords)}, refined={len(result_coords)}, "
                  f"t={start_t}, path={root or '[not saved]'}", flush=True)
            return (result_coords, 64, pipeline, first_ss_coords, len(first_ss_coords), report_text, str(root or ""))
        except Exception as exc:
            report["error"] = f"{type(exc).__name__}: {exc}"
            if root is not None:
                (root / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
            raise
        finally:
            if encoder is not None:
                encoder.cpu()
                del encoder
            if flow_model is not None and pipeline.low_vram:
                flow_model.cpu()
            if decoder is not None and pipeline.low_vram:
                decoder.cpu()
            if cond is not None and pipeline.low_vram:
                pipeline._cond_cpu(cond)
            # SS conditioning can leave diagnostics for stock S4; do not leak them to later calls.
            if hasattr(pipeline, "_ss_moge_diag_state"):
                pipeline._ss_moge_diag_state = None
            if not pipeline.keep_models_loaded and flow_model is not None:
                pipeline.unload_sparse_structure_model()
            elif flow_model is not None and not pipeline.low_vram:
                # Preserve device placement for subsequent production invocations.
                flow_model.to(original_flow_device)
                decoder.to(original_decoder_device)
            elif pipeline.low_vram:
                pipeline._cleanup_cuda()
            gc.collect()
