# Pixal3D SS32 → SS64 latent refinement (experimental)

Target: ComfyUI-OrbitTo3D `resolution_test` at GitHub commit `2bafb563dde580aec89e99d9fa7731331b5f0ca6` (2026-11-10). The patch only registers **Orbit3DSS32SS64LatentRefinementExperimental** and adds a new experimental module, CPU-only math tests, and a 4-node workflow fragment. No production nodes, samplers or checkpoint weights are modified.

## Modes and limitations

- `gaussian_baseline`, `start_t=1`: the same raw SS64 FlowEuler sampling schedule, without Force Fill, shell extraction, or post-SS S4. This is the control for other modes. It is not necessarily identical to production `Orbit3DSparseGenerator` with cleanup/S4 enabled.
- `reencode_ss32`: take `COORDS` at resolution 32, expand occupancy to 64 by nearest-neighbor, run the Microsoft TRELLIS SS Encoder, then run Pixal3D SS64 Flow from the partially noised latent. The expansion is only a **bridge to the encoder**; output geometry is entirely neural Flow + decoder. No union/fusion occurs. This is not a model trained explicitly on SS32 as conditional input.
- `recycle_flow64`: internally run a full SS64 Flow pass, retain the continuous x0, corrupt it and run the **same** SS64 Flow again from `start_t`. This tests latent correction but **does not** instantiate an SS32 network.
- `saved_ss64_latent`: run refinement from a previously saved `base_latent.safetensors` or `result_latent.safetensors` (key `latent`). Saves the costly first pass. Useful for testing the same original state with t=0.30, 0.50, 0.70.

The released TencentARC/Pixal3D model package contains SS64 Flow weights and an SS Decoder; the separate SS32 Flow from the training recipe is not part of the published inference weights. A true trained conditional SS32→SS64 cascade would require both the corresponding 32-model weights and explicit latent/conditioning mapping or additional training. This patch does NOT claim to implement such an absent model.

## Encoder checkpoint

Download both files from the Microsoft TRELLIS-image-large model:

- `ckpts/ss_enc_conv3d_16l8_fp16.json`
- `ckpts/ss_enc_conv3d_16l8_fp16.safetensors`

Put them in `$ComfyUI/models/microsoft/TRELLIS-image-large/ckpts/` or enter an absolute **prefix** (without `.json` or `.safetensors`) in `encoder_checkpoint`. The module does **not** silently download weights. The original training data toolkit encodes 0/1 occupancy as float `[B,1,64,64,64]`.

**Mandatory calibration**: `reencode_ss32` reports input/round-trip occupancy IoU, before any Flow refinement. If it falls below `min_encoder_roundtrip_iou` (default 0.35), the node raises. The threshold is a coarse sanity gate, not proof of latent compatibility. To compare channel distributions, supply in `source_latent_path` a baseline `result_latent.safetensors` from `gaussian_baseline`; the report records per-channel mean/std and std-ratios. Do not interpret these metrics as proof of mesh quality.

## How to use the workflow fragment

1. Back up your working `resolution_test` and existing ComfyUI workflow.
2. Install the patch, restart ComfyUI, then load `example_workflows/SS32_SS64_Latent_Refinement_Comparison.json`. The fragment contains four **unwired** experimental SS nodes and a note. Copy them into your existing turntable workflow. It does not replace the 58-node production graph.
3. Connect the existing **Load Model** pipeline output and **MultiView Config** `pixal3d_mv_views` to each experimental node; set `ss_visibility_mode` and its parameters to match the current baseline. Run branches one by one to limit VRAM.
4. For B/C/D, attach your existing SS32 occupancy (from the same views) and `sparse_structure_resolution=32` to the two optional input sockets. Alternatively, first run `gaussian_baseline` with checkpoints and point `saved_ss64_latent` to the saved result to test exact-latent recycling at multiple start times.
5. Connect an experimental `ss64_coords`, `ss_resolution=64` and `pipeline` to **Orbit3D - SS64 to Shape512 Weights [Experimental]** (using the same shape conditioning, shape seed, and other parameters). Keep **Force Fill OFF**.
6. Compare dress/hair/leg/hand/staff visual geometry. Do not compare independently generated HR scaffold coordinates as a quality metric.

All A-D branches use `seed=1234`. `gaussian_baseline` produces `result_latent.safetensors` in its checkpoint directory. For strict same-base experiments (rather than independently reencoded SS32), set all B/C/D `source_mode=saved_ss64_latent` and point them to that single result. A-D preserve the same base RNG stream and stage-specific corruption RNG stream (`seed+1`).

## What the patches verify

- Local `tests/test_ss_latent_math.py` tests the exact Euler `rescale_t` schedule at `start_t=1`, truncated physical-time scheduling, Flow Matching corruption, 32→64 coordinate mapping, and NaN/Inf guards.
- ComfyUI load and GPU end-to-end execution require the user's environment and pretrained weights; neither the completed 4090 run nor the encoder/decoder compatibility has been validated remotely.
- A checkpoint `report.json` and `*.safetensors` are written under `ComfyUI/output/orbit3d_ss_latent_refinement/<mode>_<seed>_<t>` unless an explicit `checkpoint_dir` is set. Each path is deterministic and the same configuration overwrites its own prior checkpoints.

## Patch application

```bash
cd /home/ai/ComfyUI/custom_nodes/ComfyUI-OrbitTo3D
git switch resolution_test
git status --short
git apply --check /path/to/orbit_ss_latent_refinement.patch
git apply /path/to/orbit_ss_latent_refinement.patch
python -m py_compile orbit3d_ext/experimental_ss_latent_refinement_nodes.py
python -m pytest -q tests/test_ss_latent_math.py
```

Do **not** use `git reset --hard` to discard working changes. A clean tree on the target commit is recommended, but not required if the context lines still match.
