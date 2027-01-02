# ORBIT3D_PUBLIC_MV_ONLY_V1
"""
Public Pixal3D multi-view API wrappers for ComfyUI-OrbitTo3D.

This module deliberately does NOT modify the copied Trellis2/Pixal3D generation
implementation. It only:
  * restores the upstream modelname selector with Pixal3D as the safe default,
  * moves SS visibility controls to Sparse,
  * moves Shape512 geometry controls to Shape,
  * keeps ShapeHR geometry controls on Cascade,
  * validates that Orbit reconstruction nodes receive a Pixal3D MV pipeline,
  * exposes only the Pixal3D multi-view generator path (no legacy single-image or camera-config generator sockets);
  * uses native MOGE_GEOMETRY on MultiView;
  * standardizes public angle-string defaults as comma+space lists;
  * preserves all remaining Trellis2-compatible socket type names.
"""

from __future__ import annotations

from . import nodes as _trellis
from .orbit3d_ext.moge_cache_nodes import attach_moge_cache_to_views
from .orbit3d_ext.unified_cache_nodes import (
    make_marigold_lazy_tensors,
    make_view_lazy_tensors,
)


_PUBLIC_API = "ORBIT3D_PUBLIC_MV_ONLY_V1"


def _base_required(cls):
    return dict(cls.INPUT_TYPES().get("required", {}))


def _base_optional(cls):
    return dict(cls.INPUT_TYPES().get("optional", {}))


def _require_pixal3d_mv(pipeline):
    if not getattr(pipeline, "isPixal3D", False):
        raise ValueError(
            "Orbit3D requires a TencentARC/Pixal3D TRELLIS2PIPELINE; "
            "the connected pipeline is not Pixal3D."
        )
    if not getattr(pipeline, "isPixal3DMV", False):
        raise ValueError(
            "Orbit3D requires Pixal3D multi-view weights "
            "(pipeline_mv.json / *_mv checkpoints). "
            "Load TencentARC/Pixal3D with pixal3d_multiview=True, "
            "or use Orbit3D - Load Model with TencentARC/Pixal3D."
        )


def _normalize_mode(value, label):
    value = str(value).strip().lower()
    if value not in ("off", "normal", "depth", "normal+depth"):
        raise ValueError(f"invalid {label}={value!r}")
    return value


def _normalize_source(value, label):
    value = str(value).strip().lower()
    if value not in ("marigold", "moge"):
        raise ValueError(f"invalid {label}={value!r}")
    return value


def _require_geometry_sources(views, mode, normal_source, depth_source, label):
    if views is None:
        raise ValueError(f"{label} requires pixal3d_mv_views")

    if mode in ("normal", "normal+depth"):
        key = (
            "geometry_confidence"
            if normal_source == "marigold"
            else "moge_geometry_confidence"
        )
        if views.get(key) is None:
            raise ValueError(
                f"{label} normal source {normal_source!r} requires "
                f"{key!r} in PIXAL3D_MV_VIEWS. "
                "Connect the corresponding Marigold/MoGe geometry to "
                "Orbit3D - MultiView Config."
            )

    if mode in ("depth", "normal+depth"):
        key = (
            "marigold_depth_native"
            if depth_source == "marigold"
            else "moge_depth_native"
        )
        if views.get(key) is None:
            raise ValueError(
                f"{label} depth source {depth_source!r} requires "
                f"{key!r} in PIXAL3D_MV_VIEWS. "
                "Connect the corresponding Marigold/MoGe geometry to "
                "Orbit3D - MultiView Config."
            )


class Orbit3DLoadModel(_trellis.Trellis2LoadModel):
    @classmethod
    def INPUT_TYPES(cls):
        required = _base_required(_trellis.Trellis2LoadModel)

        # Preserve the exact upstream model choices, but make the tested
        # TencentARC/Pixal3D MV path the safe/default Orbit choice.
        model_choices, model_options = required["modelname"]
        model_options = dict(model_options)
        model_options["default"] = "TencentARC/Pixal3D"
        required["modelname"] = (list(model_choices), model_options)

        keep = (
            "modelname",
            "backend",
            "device",
            "low_vram",
            "keep_models_loaded",
            "conv_backend",
            "sparse_backend",
        )
        return {"required": {name: required[name] for name in keep}}

    CATEGORY = "Orbit to 3D/Pixal3D"

    def process(
        self,
        modelname,
        backend,
        device,
        low_vram,
        keep_models_loaded,
        conv_backend,
        sparse_backend,
    ):
        # The current TencentARC/Pixal3D model is loaded with its multi-view
        # denoisers; other upstream choices
        # are allowed to load normally and will be rejected by Orbit generators
        # unless they expose a compatible isPixal3D/isPixal3DMV pipeline.
        return super().process(
            modelname=modelname,
            backend=backend,
            device=device,
            low_vram=low_vram,
            keep_models_loaded=keep_models_loaded,
            conv_backend=conv_backend,
            sparse_backend=sparse_backend,
            pixal3d_multiview=(modelname == "TencentARC/Pixal3D"),
        )


class Orbit3DMultiViewConfig(_trellis.Trellis2Pixal3DMultiViewConfig):
    # Keep process() and its two-result contract for existing Python callers.
    FUNCTION = "configure"
    RETURN_TYPES = ("PIXAL3D_MV_VIEWS", "IMAGE", "FLOAT")
    RETURN_NAMES = ("pixal3d_mv_views", "preview", "camera_distance")
    OUTPUT_TOOLTIPS = (
        "Multiview packet used by Sparse and Shape.",
        "Preview of the prepared views.",
        "Effective camera radius of the first view, after framing and mask fitting.",
    )

    def configure(self, **inputs):
        views, preview = self.process(**inputs)
        # Use the exact value consumed by the projection code. Do not refit masks.
        radius = float(views["camera_distance"][0, 0])
        print(f"[Orbit3D MultiView Config] effective camera_distance={radius:.8f}", flush=True)
        return views, preview, radius

    @classmethod
    def INPUT_TYPES(cls):
        base = _trellis.Trellis2Pixal3DMultiViewConfig.INPUT_TYPES()
        required = dict(base["required"])
        optional = dict(base.get("optional", {}))

        for name in (
            "marigold_shape512_mode",
            "shape512_normals_source",
            "shape512_depth_source",
            "ss_visibility_mode",
            "ss_occlusion_floor",
            "ss_occlusion_margin_voxels",
            "ss_occlusion_tau_voxels",
            "ss_anchor_band_voxels",
            "ss_anchored_floor",
        ):
            required.pop(name, None)

        # Keep the angle-entry convention aligned with VGGT: plain
        # comma-separated values with a space after each comma.
        required["azimuths"] = ("STRING", {"default": "0, 90, 180, 270"})
        required["elevations"] = ("STRING", {"default": "0, 0, 0, 0"})

        # Preserve the standard MOGE_GEOMETRY path and add the disk-backed
        # Patch 3.2 path as a separate optional socket.
        optional["moge_cache"] = ("ORBIT3D_MOGE_CACHE",)
        optional["marigold_cache"] = ("ORBIT3D_MARIGOLD_CACHE",)
        required.pop("images", None)
        optional["images"] = ("IMAGE",)
        optional["view_cache"] = ("ORBIT3D_VIEW_CACHE",)
        return {"required": required, "optional": optional}

    CATEGORY = "Orbit to 3D/Pixal3D"

    def process(
        self,
        azimuths,
        elevations,
        fov,
        fov_unit,
        mesh_scale,
        distance,
        remove_background,
        invert_mask,
        framing="auto",
        images=None,
        masks=None,
        normal_maps=None,
        depth_maps=None,
        moge_geometry=None,
        moge_cache=None,
        marigold_cache=None,
        view_cache=None,
        cleanup_before_pixal3d=True,
    ):
        if view_cache is not None:
            if images is not None or masks is not None:
                raise ValueError(
                    "Orbit3D MultiView Config accepts either images/masks "
                    "or view_cache, not both."
                )
            # ORBIT3D PATCH 3.6.12: fail-closed disk-backed integrity gate
            if moge_cache is None or marigold_cache is None:
                raise RuntimeError(
                    "Orbit3D MultiView integrity requires view_cache + moge_cache + "
                    "marigold_cache together; refusing partial disk-backed payload."
                )
            _az_integrity = _trellis.Trellis2ImagesToViewConfigs()._parse_angles(azimuths)
            _el_integrity = _trellis.Trellis2ImagesToViewConfigs()._parse_angles(elevations)
            if len(_az_integrity) != len(_el_integrity):
                raise RuntimeError(
                    f"Orbit3D MultiView integrity: azimuth/elevation count mismatch "
                    f"{len(_az_integrity)} != {len(_el_integrity)}"
                )
            from .orbit3d_ext.unified_cache_nodes import validate_unified_cache_integrity
            _integrity_report = validate_unified_cache_integrity(
                view_cache=view_cache,
                moge_cache=moge_cache,
                marigold_cache=marigold_cache,
                expected_views=len(_az_integrity),
            )
            print(f"[Orbit3D MultiView Config] integrity={_integrity_report}", flush=True)
            images, masks = make_view_lazy_tensors(view_cache)
        elif images is None:
            raise ValueError(
                "Orbit3D MultiView Config needs either images or view_cache."
            )

        if moge_geometry is not None and moge_cache is not None:
            raise ValueError(
                "Orbit3D MultiView Config accepts either moge_geometry or "
                "moge_cache, not both."
            )

        if marigold_cache is not None:
            if normal_maps is not None or depth_maps is not None:
                raise ValueError(
                    "Orbit3D MultiView Config accepts either normal_maps/depth_maps "
                    "or marigold_cache, not both."
                )
            normal_maps, depth_maps = make_marigold_lazy_tensors(marigold_cache)

        # The standard MOGE_GEOMETRY path is left unchanged. For the disk
        # cache path, build all non-MoGe view state first, then attach
        # one-view-at-a-time lazy tensor proxies.
        result = super().process(
            images=images,
            azimuths=azimuths,
            elevations=elevations,
            fov=fov,
            fov_unit=fov_unit,
            mesh_scale=mesh_scale,
            distance=distance,
            remove_background=remove_background,
            invert_mask=invert_mask,
            framing=framing,
            marigold_shape512_mode="off",
            shape512_normals_source="Marigold",
            shape512_depth_source="Marigold",
            ss_visibility_mode="all_views",
            ss_occlusion_floor=1.0,
            ss_occlusion_margin_voxels=1.50,
            ss_occlusion_tau_voxels=1.50,
            ss_anchor_band_voxels=1.50,
            ss_anchored_floor=1.0,
            masks=masks,
            normal_maps=normal_maps,
            depth_maps=depth_maps,
            moge_geometry=moge_geometry,
            cleanup_before_pixal3d=cleanup_before_pixal3d,
        )

        views, preview = result
        if moge_cache is not None:
            attach_moge_cache_to_views(views, moge_cache)
        return (views, preview)


class Orbit3DSparseGenerator(_trellis.Trellis2SparseGenerator):
    @classmethod
    def INPUT_TYPES(cls):
        base = _trellis.Trellis2SparseGenerator.INPUT_TYPES()
        required = dict(base["required"])
        optional = {
            "pixal3d_mv_views": base.get("optional", {})["pixal3d_mv_views"],
        }
        required.update(
            {
                "ss_visibility_mode": (
                    ["all_views", "soft_occlusion", "anchored_soft_occlusion"],
                    {"default": "anchored_soft_occlusion"},
                ),
                "ss_occlusion_floor": (
                    "FLOAT",
                    {"default": 0.35, "min": 0.05, "max": 1.00, "step": 0.05},
                ),
                "ss_occlusion_margin_voxels": (
                    "FLOAT",
                    {"default": 1.50, "min": 0.00, "max": 6.00, "step": 0.25},
                ),
                "ss_occlusion_tau_voxels": (
                    "FLOAT",
                    {"default": 1.50, "min": 0.25, "max": 8.00, "step": 0.25},
                ),
                "ss_anchor_band_voxels": (
                    "FLOAT",
                    {"default": 1.50, "min": 0.25, "max": 4.00, "step": 0.25},
                ),
                "ss_anchored_floor": (
                    "FLOAT",
                    {"default": 0.50, "min": 0.10, "max": 1.00, "step": 0.05},
                ),
            }
        )
        return {"required": required, "optional": optional}

    CATEGORY = "Orbit to 3D/Pixal3D"

    def process(
        self,
        pipeline,
        seed,
        sparse_structure_steps,
        sparse_structure_guidance_strength,
        sparse_structure_guidance_rescale,
        sparse_structure_rescale_t,
        sparse_structure_sampler,
        sparse_structure_resolution,
        sparse_structure_guidance_interval_start,
        sparse_structure_guidance_interval_end,
        fill_holes,
        hole_iterations,
        verbose,
        dino_lock,
        dino_substeps,
        hole_fill_algorithm,
        dino_foundation_cap,
        keep_only_shell,
        ss_visibility_mode="anchored_soft_occlusion",
        ss_occlusion_floor=0.35,
        ss_occlusion_margin_voxels=1.50,
        ss_occlusion_tau_voxels=1.50,
        ss_anchor_band_voxels=1.50,
        ss_anchored_floor=0.50,
        pixal3d_mv_views=None,
    ):
        _require_pixal3d_mv(pipeline)
        if pixal3d_mv_views is None:
            raise ValueError("Orbit3D Sparse Generator requires pixal3d_mv_views")

        mode = str(ss_visibility_mode).strip().lower()
        if mode not in ("all_views", "soft_occlusion", "anchored_soft_occlusion"):
            raise ValueError(f"invalid ss_visibility_mode={mode!r}")

        floor = float(ss_occlusion_floor)
        margin = float(ss_occlusion_margin_voxels)
        tau = float(ss_occlusion_tau_voxels)
        anchor_band = float(ss_anchor_band_voxels)
        anchored_floor = float(ss_anchored_floor)

        if not (0.0 < floor <= 1.0):
            raise ValueError("ss_occlusion_floor must be in (0,1]")
        if margin < 0.0:
            raise ValueError("ss_occlusion_margin_voxels must be >= 0")
        if tau <= 0.0:
            raise ValueError("ss_occlusion_tau_voxels must be > 0")
        if anchor_band <= 0.0:
            raise ValueError("ss_anchor_band_voxels must be > 0")
        if not (0.0 < anchored_floor <= 1.0):
            raise ValueError("ss_anchored_floor must be in (0,1]")

        if mode != "all_views" and pixal3d_mv_views.get("ss_geometry") is None:
            raise ValueError(
                f"ss_visibility_mode={mode!r} requires MoGe geometry in "
                "PIXAL3D_MV_VIEWS"
            )

        views = dict(pixal3d_mv_views)
        views["ss_visibility_mode"] = mode
        views["ss_soft_occlusion_params"] = {
            "floor": floor,
            "margin_voxels": margin,
            "tau_voxels": tau,
            "anchor_band_voxels": anchor_band,
            "anchored_floor": anchored_floor,
        }

        print(
            f"[Orbit3D Sparse config] mode={mode}; "
            f"soft_floor={floor:.3f}, anchored_floor={anchored_floor:.3f}, "
            f"anchor_band={anchor_band:.2f} vox, margin={margin:.2f} vox, "
            f"tau={tau:.2f} vox"
        )

        return super().process(
            pipeline=pipeline,
            seed=seed,
            sparse_structure_steps=sparse_structure_steps,
            sparse_structure_guidance_strength=sparse_structure_guidance_strength,
            sparse_structure_guidance_rescale=sparse_structure_guidance_rescale,
            sparse_structure_rescale_t=sparse_structure_rescale_t,
            sparse_structure_sampler=sparse_structure_sampler,
            sparse_structure_resolution=sparse_structure_resolution,
            sparse_structure_guidance_interval_start=sparse_structure_guidance_interval_start,
            sparse_structure_guidance_interval_end=sparse_structure_guidance_interval_end,
            fill_holes=fill_holes,
            hole_iterations=hole_iterations,
            verbose=verbose,
            dino_lock=dino_lock,
            dino_substeps=dino_substeps,
            hole_fill_algorithm=hole_fill_algorithm,
            dino_foundation_cap=dino_foundation_cap,
            keep_only_shell=keep_only_shell,
            pixal3d_mv_views=views,
        )


class Orbit3DShapeGenerator(_trellis.Trellis2ShapeGenerator):
    """Dispatch by native sparse grid. Keep process() for legacy Python callers."""
    FUNCTION = "generate"
    RETURN_TYPES = ("SHAPE_SLAT", "INT", "TRELLIS2PIPELINE", "INT", "INT", "INT")
    RETURN_NAMES = (
        "shape_slat", "resolution", "pipeline", "decode_resolution",
        "sparse_structure_resolution", "num_tokens",
    )
    OUTPUT_TOOLTIPS = (
        "Native Shape SLat.",
        "Connect to Cascade.from_resolution. Always 512.",
        "Pipeline for the next stage.",
        "For direct Decode Latents only. SS32 gives 512, SS64 gives 1024.",
        "Connect to Cascade.sparse_structure_resolution. Native grid size 32 or 64.",
        "Active input token count.",
    )

    @classmethod
    def INPUT_TYPES(cls):
        base = _trellis.Trellis2ShapeGenerator.INPUT_TYPES()
        required = dict(base["required"])
        # Keep the original widget position. This node always uses 512 weights.
        required["resolution"] = ([512], {"default": 512})
        optional = {
            "pixal3d_mv_views": base.get("optional", {})["pixal3d_mv_views"],
            "sparse_structure_resolution": (
                "INT", {"forceInput": True, "tooltip":
                    "Connect Sparse or PGT64 grid size. Unconnected legacy workflows use SS32."},
            ),
            "ss64_max_tokens": (
                "INT", {"default": 16001, "min": 1, "max": 999999, "tooltip":
                    "SS64 safety limit before conditioning. No cropping or resampling."},
            ),
        }
        required.update(
            {
                "shape512_mode": (
                    ["off", "normal", "depth", "normal+depth"],
                    {"default": "normal"},
                ),
                "shape512_normals_source": (
                    ["Marigold", "MoGe"],
                    {"default": "Marigold"},
                ),
                "shape512_depth_source": (
                    ["Marigold", "MoGe"],
                    {"default": "Marigold"},
                ),
                "detail_tile_grid": (
                    "INT", {"default": 3, "min": 3, "max": 5, "step": 1,
                            "tooltip": "Native DINO crop grid per axis: 3 preserves baseline; 4/5 use smaller overlapping crops."},
                ),
                "detail_cond_mode": (
                    ["blend", "full_only", "tiles_only"],
                    {"default": "blend", "tooltip":
                        "Shape512 DINO ablation: blend=current 3x3 mix; "
                        "full_only=disable native detail crops; "
                        "tiles_only=zero full-frame spatial LR contribution "
                        "(global DINO and NAF still active)."},
                ),
            }
        )
        return {"required": required, "optional": optional}

    CATEGORY = "Orbit to 3D/Pixal3D"

    def generate(
        self, pipeline, coords, resolution, sparse_structure_resolution=32,
        ss64_max_tokens=16001, **settings,
    ):
        import torch

        grid = sparse_structure_resolution
        if grid not in (32, 64) or resolution != 512:
            raise ValueError("Shape512 expects resolution=512 and sparse_structure_resolution=32 or 64")
        if (not isinstance(coords, torch.Tensor) or coords.ndim != 2
                or coords.shape[1] != 4 or not len(coords)
                or coords.dtype not in (torch.int32, torch.int64)):
            raise ValueError("Expected nonempty int32/int64 COORDS [N,4]")
        if grid == 32:
            # Native SS64 cannot be inferred from a bounding box contained in SS32.
            xyz = coords[:, 1:].detach().cpu()
            if int(xyz.min()) < 0 or int(xyz.max()) >= 32:
                raise ValueError(
                    "Shape512 received coordinates outside SS32. Connect the "
                    "sparse_structure_resolution output from the source of COORDS."
                )
            slat, _, pipeline = self.process(
                pipeline=pipeline, coords=coords, resolution=resolution, **settings
            )
        else:
            # Lazy import avoids a cycle with the shared validation helpers above.
            from .orbit3d_ext.experimental_resolution_nodes import Orbit3DSS64Shape512Experimental
            settings.setdefault("shape512_mode", "normal")
            settings.setdefault("shape512_depth_source", "Marigold")
            slat, _, pipeline, _ = Orbit3DSS64Shape512Experimental().process(
                pipeline=pipeline, coords=coords, sparse_structure_resolution=64,
                max_num_tokens=ss64_max_tokens, geometry_world_scale_mode="world_matched",
                rope_coordinate_mode="native", **settings,
            )
        return slat, 512, pipeline, grid * 16, grid, len(coords)

    def process(
        self,
        pipeline,
        coords,
        resolution,
        shape_steps,
        shape_guidance_strength,
        shape_guidance_rescale,
        shape_rescale_t,
        shape_sampler,
        shape_guidance_interval_start,
        shape_guidance_interval_end,
        verbose,
        dino_lock,
        dino_substeps,
        dino_foundation_cap,
        shape512_mode="normal",
        shape512_normals_source="Marigold",
        shape512_depth_source="Marigold",
        detail_tile_grid=3,
        detail_cond_mode="blend",
        shape_seed_mode="inherit",
        shape_seed=0,
        pixal3d_mv_views=None,
    ):
        _require_pixal3d_mv(pipeline)
        if int(resolution) != 512:
            raise ValueError(
                "Orbit3D Shape Generator is the Shape512 stage and requires resolution=512"
            )

        mode = _normalize_mode(shape512_mode, "shape512_mode")
        normal_source = _normalize_source(
            shape512_normals_source, "shape512_normals_source"
        )
        depth_source = _normalize_source(
            shape512_depth_source, "shape512_depth_source"
        )
        _require_geometry_sources(
            pixal3d_mv_views, mode, normal_source, depth_source, "Shape512"
        )

        views = dict(pixal3d_mv_views)
        # Keep the internal legacy key untouched: the generation pipeline already
        # consumes it and changing it here would alter tested math.
        views["marigold_shape512_mode"] = mode
        views["shape512_normals_source"] = normal_source
        views["shape512_depth_source"] = depth_source
        views["shape512_detail_tile_grid"] = int(detail_tile_grid)
        detail_cond_mode = str(detail_cond_mode).strip().lower()
        if detail_cond_mode not in ("blend", "full_only", "tiles_only"):
            raise ValueError(f"invalid Shape512 detail_cond_mode={detail_cond_mode!r}")
        views["shape512_detail_cond_mode"] = detail_cond_mode

        print(
            f"[Orbit3D Shape512 config] mode={mode}; "
            f"normal={normal_source}; depth={depth_source}"
        )

        return super().process(
            pipeline=pipeline,
            coords=coords,
            resolution=resolution,
            shape_steps=shape_steps,
            shape_guidance_strength=shape_guidance_strength,
            shape_guidance_rescale=shape_guidance_rescale,
            shape_rescale_t=shape_rescale_t,
            shape_sampler=shape_sampler,
            shape_guidance_interval_start=shape_guidance_interval_start,
            shape_guidance_interval_end=shape_guidance_interval_end,
            verbose=verbose,
            dino_lock=dino_lock,
            dino_substeps=dino_substeps,
            dino_foundation_cap=dino_foundation_cap,
            shape_seed_mode=shape_seed_mode,
            shape_seed=shape_seed,
            pixal3d_mv_views=views,
        )


class Orbit3DShapeCascadeGenerator(_trellis.Trellis2ShapeCascadeGenerator):
    @classmethod
    def INPUT_TYPES(cls):
        base = _trellis.Trellis2ShapeCascadeGenerator.INPUT_TYPES()
        required = dict(base["required"])
        optional = {
            "pixal3d_mv_views": base.get("optional", {})["pixal3d_mv_views"],
        }
        required["detail_tile_grid"] = (
            "INT", {"default": 3, "min": 3, "max": 5, "step": 1,
                    "tooltip": "Native DINO crop grid per axis for ShapeHR; independent of Shape512."},
        )
        return {"required": required, "optional": optional}

    CATEGORY = "Orbit to 3D/Pixal3D"

    def process(
        self,
        pipeline,
        shape_slat,
        from_resolution,
        to_resolution,
        sparse_structure_resolution,
        max_num_tokens,
        shape_steps,
        shape_guidance_strength,
        shape_guidance_rescale,
        shape_rescale_t,
        shape_sampler,
        shape_guidance_interval_start,
        shape_guidance_interval_end,
        verbose,
        dino_lock,
        dino_substeps,
        dino_foundation_cap,
        shape_hr_mode="off",
        shape_hr_normals_source="Marigold",
        shape_hr_depth_source="Marigold",
        detail_tile_grid=3,
        shape_hr_seed_mode="inherit",
        shape_hr_seed=0,
        shape_hr_noise_cache_mode="off",
        shape_hr_noise_cache_path="",
        pixal3d_mv_views=None,
    ):
        _require_pixal3d_mv(pipeline)
        mode = _normalize_mode(shape_hr_mode, "shape_hr_mode")
        normal_source = _normalize_source(
            shape_hr_normals_source, "shape_hr_normals_source"
        )
        depth_source = _normalize_source(
            shape_hr_depth_source, "shape_hr_depth_source"
        )
        _require_geometry_sources(
            pixal3d_mv_views, mode, normal_source, depth_source, "ShapeHR"
        )

        views = dict(pixal3d_mv_views)
        views["shape_hr_detail_tile_grid"] = int(detail_tile_grid)

        return super().process(
            pipeline=pipeline,
            shape_slat=shape_slat,
            from_resolution=from_resolution,
            to_resolution=to_resolution,
            sparse_structure_resolution=sparse_structure_resolution,
            max_num_tokens=max_num_tokens,
            shape_steps=shape_steps,
            shape_guidance_strength=shape_guidance_strength,
            shape_guidance_rescale=shape_guidance_rescale,
            shape_rescale_t=shape_rescale_t,
            shape_sampler=shape_sampler,
            shape_guidance_interval_start=shape_guidance_interval_start,
            shape_guidance_interval_end=shape_guidance_interval_end,
            verbose=verbose,
            dino_lock=dino_lock,
            dino_substeps=dino_substeps,
            dino_foundation_cap=dino_foundation_cap,
            shape_hr_mode=mode,
            shape_hr_normals_source=normal_source,
            shape_hr_depth_source=depth_source,
            shape_hr_seed_mode=shape_hr_seed_mode,
            shape_hr_seed=shape_hr_seed,
            shape_hr_noise_cache_mode=shape_hr_noise_cache_mode,
            shape_hr_noise_cache_path=shape_hr_noise_cache_path,
            pixal3d_mv_views=views,
        )
