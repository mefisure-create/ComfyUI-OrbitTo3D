"""Orbit3D Sparse Flow LoRA adapter loader (FT6/FT35/FT100/FTG families).

Public node: Orbit3D - Load Sparse LoRA
Contract: TRELLIS2PIPELINE -> TRELLIS2PIPELINE.  Uses an isolated shallow
pipeline copy and applies adapters only to the Sparse Flow model at its lazy
load boundary.  Upstream base weights and Shape Flow are never modified.

Checkpoint format is the native Orbit3D training format:
  {module_name}.A and {module_name}.B, float32, with safetensors metadata
  rank, alpha, flow_checkpoint.  This is intentionally not a general SD-LoRA
loader; incompatible formats fail closed instead of silently doing nothing.
"""
from __future__ import annotations

import copy
import math
from pathlib import Path
from types import MethodType

import torch
from torch import nn
from torch.nn import functional as F


_LOADER_ID = "ORBIT3D_SPARSE_LORA_V1"
_FLOW_MODEL_KEY = "sparse_structure_flow_model"


def _target_linears(flow: nn.Module) -> dict[str, nn.Linear]:
    """Exactly the same module-selection predicate as Orbit3D FT trainers."""
    return {
        name: layer
        for name, layer in flow.named_modules()
        if isinstance(layer, nn.Linear)
        and name.startswith("blocks.")
        and any(tag in name for tag in (".self_attn.", ".cross_attn.", ".mlp."))
    }


class _SparseLoRALinear(nn.Module):
    """Native trainer's FP32-master A/B matmuls; never merges base weights."""

    def __init__(self, base: nn.Linear, A: torch.Tensor, B: torch.Tensor, scale: float):
        super().__init__()
        self.base = base
        # Floating master tensors, just as in the FT / FTG training wrappers.
        # Buffers are device-aware when the host moves/offloads the Flow.
        self.register_buffer("A", A.contiguous(), persistent=False)
        self.register_buffer("B", B.contiguous(), persistent=False)
        self.scale = float(scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base(x)
        # Cast to the activation's dtype, as in Orbit3D's LoRA training code.
        z = F.linear(F.linear(x, self.A.to(dtype=x.dtype)), self.B.to(dtype=x.dtype))
        return y + z * self.scale


def _read_header(path: Path, expected_flow: str) -> tuple[int, float, set[str]]:
    from safetensors import safe_open

    with safe_open(str(path), framework="pt", device="cpu") as f:
        metadata = f.metadata() or {}
        for name in ("rank", "alpha", "flow_checkpoint"):
            if not metadata.get(name):
                raise ValueError(
                    f"Sparse LoRA: {path} lacks metadata {name!r}. "
                    "Use an Orbit3D FT/FTG adapter_*.safetensors checkpoint."
                )
        try:
            rank = int(metadata["rank"])
            alpha = float(metadata["alpha"])
        except (ValueError, TypeError) as exc:
            raise ValueError("Sparse LoRA: invalid rank/alpha metadata") from exc
        if rank <= 0 or not math.isfinite(alpha) or alpha <= 0:
            raise ValueError(f"Sparse LoRA: invalid rank={rank}, alpha={alpha}")
        if metadata["flow_checkpoint"].replace("\\", "/").lstrip("./") != expected_flow.replace("\\", "/").lstrip("./"):
            raise ValueError(
                "Sparse LoRA checkpoint is for another Sparse Flow model: "
                f"{metadata['flow_checkpoint']!r} != {expected_flow!r}"
            )
        keys = set(f.keys())
        a_names = {x[:-2] for x in keys if x.endswith(".A")}
        b_names = {x[:-2] for x in keys if x.endswith(".B")}
        if not keys or a_names != b_names or len(keys) != 2 * len(a_names):
            raise ValueError("Sparse LoRA: expected matching *.A and *.B tensors only")
        for name in a_names:
            a_slice = f.get_slice(name + ".A")
            b_slice = f.get_slice(name + ".B")
            ashape = a_slice.get_shape()
            bshape = b_slice.get_shape()
            if len(ashape) != 2 or len(bshape) != 2 or ashape[0] != rank or bshape[1] != rank:
                raise ValueError(f"Sparse LoRA: incorrect adapter rank for {name}: {ashape} / {bshape}")
            if a_slice.get_dtype() != "F32" or b_slice.get_dtype() != "F32":
                raise ValueError(f"Sparse LoRA: {name} tensors must be FP32, matching FT/FTG")
        return rank, alpha, a_names


def _resolve_file(lora_name: str, lora_path: str) -> Path | None:
    if lora_path.strip():
        candidate = Path(lora_path.strip()).expanduser()
        if not candidate.is_absolute():
            raise ValueError("Sparse LoRA: lora_path must be absolute (or ~/...) when specified")
    elif lora_name and lora_name != "None":
        import folder_paths

        full = folder_paths.get_full_path("loras", lora_name)
        if full is None:
            raise FileNotFoundError(f"Sparse LoRA: no such ComfyUI lora: {lora_name}")
        candidate = Path(full)
    else:
        return None
    if not candidate.is_file() or candidate.suffix.lower() != ".safetensors":
        raise FileNotFoundError(f"Sparse LoRA: not a .safetensors file: {candidate}")
    return candidate.resolve(strict=True)


def _install_into_sparse_flow(flow: nn.Module, path: Path, rank: int, scale: float, expected_names: set[str]) -> int:
    """Validate every tensor before mutating any layer; fail closed."""
    from safetensors import safe_open

    targets = _target_linears(flow)
    if not targets:
        raise RuntimeError("Sparse LoRA: no FT/FTG Linear targets found in Sparse Flow")
    names = set(targets)
    if names != expected_names:
        missing = sorted(names - expected_names)
        extra = sorted(expected_names - names)
        raise ValueError(
            "Sparse LoRA: adapter/model target module mismatch. "
            f"missing_in_adapter={missing[:8]} (total {len(missing)}), "
            f"unexpected_in_adapter={extra[:8]} (total {len(extra)})"
        )
    prepared: list[tuple[str, _SparseLoRALinear]] = []
    with safe_open(str(path), framework="pt", device="cpu") as f:
        for name, base in targets.items():
            A = f.get_tensor(name + ".A")
            B = f.get_tensor(name + ".B")
            if tuple(A.shape) != (rank, base.in_features) or tuple(B.shape) != (base.out_features, rank):
                raise ValueError(f"Sparse LoRA: wrong shape at {name}: A={tuple(A.shape)} B={tuple(B.shape)}")
            if A.dtype != torch.float32 or B.dtype != torch.float32 or not torch.isfinite(A).all() or not torch.isfinite(B).all():
                raise ValueError(f"Sparse LoRA: invalid dtype or non-finite tensor at {name}")
            # Match native trainer: FP32 master adapter on the base layer's device.
            dev = base.weight.device
            wrapper = _SparseLoRALinear(base, A.to(device=dev), B.to(device=dev), scale)
            prepared.append((name, wrapper))
    for name, wrapper in prepared:
        parent, attr = name.rsplit(".", 1)
        setattr(flow.get_submodule(parent), attr, wrapper)
    return len(prepared)


class Orbit3DLoadSparseLoRA:
    """Non-mutating, lazy-loading adapter node for Orbit3D's Sparse Generator."""

    @classmethod
    def INPUT_TYPES(cls):
        choices = ["None"]
        try:
            import folder_paths

            choices.extend(sorted(
                name for name in folder_paths.get_filename_list("loras")
                if name.lower().endswith(".safetensors")
            ))
        except (ImportError, KeyError, FileNotFoundError):
            pass
        return {
            "required": {
                "pipeline": ("TRELLIS2PIPELINE",),
                "enabled": ("BOOLEAN", {"default": True}),
                "lora_name": (choices, {"default": "None"}),
                "strength": ("FLOAT", {"default": 1.0, "min": -2.0, "max": 2.0, "step": 0.05}),
                "lora_path": ("STRING", {
                    "default": "",
                    "tooltip": "Absolute adapter_*.safetensors path. Overrides lora_name; useful for FT/FTG results."
                }),
            }
        }

    RETURN_TYPES = ("TRELLIS2PIPELINE",)
    RETURN_NAMES = ("pipeline",)
    FUNCTION = "process"
    CATEGORY = "Orbit to 3D/Pixal3D"

    @classmethod
    def IS_CHANGED(cls, pipeline, enabled, lora_name, strength, lora_path):
        if not enabled or float(strength) == 0:
            return ("off", _LOADER_ID)
        try:
            path = _resolve_file(lora_name, lora_path)
            if path is None:
                return ("none", _LOADER_ID)
            st = path.stat()
            return (str(path), st.st_size, st.st_mtime_ns, float(strength))
        except (ValueError, FileNotFoundError, ImportError):
            # Let process() raise an actionable exception rather than hide it.
            return (lora_name, lora_path, strength)

    def process(self, pipeline, enabled=True, lora_name="None", strength=1.0, lora_path=""):
        if not enabled or float(strength) == 0:
            print("[Orbit3D Sparse LoRA] disabled: base pipeline unchanged", flush=True)
            return (pipeline,)
        path = _resolve_file(str(lora_name), str(lora_path))
        if path is None:
            print("[Orbit3D Sparse LoRA] no adapter selected: base pipeline unchanged", flush=True)
            return (pipeline,)
        if not getattr(pipeline, "isPixal3D", False) or not getattr(pipeline, "isPixal3DMV", False):
            raise ValueError("Sparse LoRA: connect a Pixal3D MultiView Orbit3D - Load Model pipeline")
        models = getattr(pipeline, "models", None)
        args = getattr(pipeline, "_pretrained_args", None)
        if not isinstance(models, dict) or not isinstance(args, dict):
            raise TypeError("Sparse LoRA: unexpected TRELLIS2PIPELINE object")
        expected_flow = args.get("models", {}).get(_FLOW_MODEL_KEY, "")
        if not expected_flow:
            raise ValueError("Sparse LoRA: no sparse_structure_flow_model in pipeline")
        rank, alpha, names = _read_header(path, expected_flow)
        scale = float(strength) * alpha / rank

        # Critical: do not mutate the cached, shared upstream pipeline.
        # The shallow copy carries ordinary configuration; a separate models
        # dictionary and independently loaded Sparse Flow isolate this branch.
        patched = copy.copy(pipeline)
        patched.models = dict(pipeline.models)
        patched.models[_FLOW_MODEL_KEY] = None  # never patch a shared preloaded Flow
        original_load = patched.load_sparse_structure_model

        def load_sparse_with_lora(self):
            original_load()
            flow = self.models.get(_FLOW_MODEL_KEY)
            if flow is None:
                raise RuntimeError("Sparse LoRA: sparse model did not load")
            if getattr(flow, "_orbit3d_lora_token", None) == _LOADER_ID:
                return  # same Flow was already adapted, no double application
            n = _install_into_sparse_flow(flow, path, rank, scale, names)
            setattr(flow, "_orbit3d_lora_token", _LOADER_ID)
            print(f"[Orbit3D Sparse LoRA] applied {path.name}: {n} Linear layers, "
                  f"rank={rank}, alpha={alpha:g}, strength={strength:g}, effective_scale={scale:g}", flush=True)

        patched.load_sparse_structure_model = MethodType(load_sparse_with_lora, patched)
        print(f"[Orbit3D Sparse LoRA] configured: {path} (lazy apply at Sparse Generator load)", flush=True)
        return (patched,)
