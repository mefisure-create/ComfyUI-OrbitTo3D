"""Experimental coarse SS32 scaffold with MV-confirmed SS64 free-space carving.

This is NOT a trained SS32 -> SS64 cascade and does NOT modify any Flow model.
The unmodified native SS64 occupancy is always preserved. Absence in native
SS64 is NOT used as negative evidence. Only independently observed silhouette
background and optional calibrated foreground depth can carve a coarse cell.
Unknown remains *unknown* (and is retained in the proposal, for diagnosis).
"""
from __future__ import annotations

import gc
import json
import math
import uuid
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from .experimental_ss_structural_audit_nodes import (
    _coarse_from_64, _expand_32, _load_latent, _standalone_decoder,
    _volume_from_coords, _write_ply_points,
)
from .experimental_hr_free_space_nodes import (
    _angular_agree, _apply_axis_x_offset, _cell_corners, _fit_depth,
    _footprint_mask_hit, _getmap, _project_corners, _sample,
)
from ..trellis2.trainers.flow_matching.mixins.image_conditioned_proj import (
    ProjGrid, compute_relative_calc_mat, project_points_to_image_batch,
)


def _grid_to_coords(a: np.ndarray) -> torch.Tensor:
    xyz = np.argwhere(a)
    rows = np.zeros((len(xyz), 4), dtype=np.int32)
    rows[:, 1:] = xyz.astype(np.int32)
    return torch.from_numpy(rows)


def _candidate_grids(coarse32: np.ndarray, raw64: np.ndarray) -> dict:
    coarse = _expand_32(coarse32)
    if raw64.shape != (64,64,64):
        raise ValueError("Native SS64 occupancy must have shape 64³")
    candidates = coarse & ~raw64
    return dict(coarse=coarse, raw=raw64, candidates=candidates)


def _compose(coarse64: np.ndarray, raw64: np.ndarray, confirmed_free: np.ndarray,
             enabled: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not (coarse64.shape == raw64.shape == confirmed_free.shape == (64,64,64)):
        raise ValueError("Expected three 64³ boolean grids")
    # This is the important invariant: never remove any source SS64 voxel,
    # even when bad camera projections vote it free. Never add confirmed free.
    removed_coarse = coarse64 & ~raw64 & confirmed_free
    retained_coarse = coarse64 & ~raw64 & ~confirmed_free
    proposal = raw64 | retained_coarse
    result = proposal if enabled else raw64.copy()
    assert not np.any(raw64 & ~result)
    assert not np.any(removed_coarse & result)
    return result, retained_coarse, removed_coarse


def _color_overlay(path: Path, raw: np.ndarray, retain: np.ndarray,
                   removed: np.ndarray) -> None:
    # All point coordinates are in the same voxel-index convention as the
    # previous Structural Audit PLY; no renderer/camera-space transforms.
    masks = [(raw, (80,160,240)), (retain, (240,177,45)), (removed, (235,65,65))]
    verts = []
    colors = []
    for m,c in masks:
        v=np.argwhere(m)
        if len(v):
            verts.append((v.astype(np.float32)+0.5)/64.-0.5)
            colors.append(np.tile(np.array(c,dtype=np.uint8)[None],(len(v),1)))
    pos=np.concatenate(verts,axis=0) if verts else np.zeros((0,3),np.float32)
    rgb=np.concatenate(colors,axis=0) if colors else np.zeros((0,3),np.uint8)
    dtype=[('x','<f4'),('y','<f4'),('z','<f4'),('red','u1'),('green','u1'),('blue','u1')]
    data=np.empty(len(pos),dtype=dtype)
    for j,k in enumerate(('x','y','z')):data[k]=pos[:,j]
    for j,k in enumerate(('red','green','blue')):data[k]=rgb[:,j]
    header=('ply\nformat binary_little_endian 1.0\n'
            'comment BLUE=original SS64 YELLOW=coarse retained RED=carved coarse\n'
            f'element vertex {len(pos)}\n'
            'property float x\nproperty float y\nproperty float z\n'
            'property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n')
    with path.open('wb') as f:f.write(header.encode('ascii'));f.write(data.tobytes())


class Orbit3DSS32MVConfirmedCarveExperimental:
    """SS32 upsampled to 64³, with *only confirmed free-space* removed.

    Explicit limitation: because there is no trained coarse-to-fine conditioning,
    this occupancy-only experiment can still bridge true natural gaps hidden in
    *all* views. Audit-only is the default and NEVER sends additions to Shape512.
    """
    DEPRECATED = True
    CATEGORY = 'Orbit to 3D/Experimental'
    FUNCTION = 'process'
    OUTPUT_NODE = True
    RETURN_TYPES = ('COORDS','INT','TRELLIS2PIPELINE','COORDS','COORDS','COORDS','STRING','STRING')
    RETURN_NAMES = ('selected_ss64_coords','ss_resolution','pipeline',
                    'raw_ss64_coords','coarse_retained_coords','coarse_carved_coords',
                    'report_json','report_folder')

    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {
            'pipeline': ('TRELLIS2PIPELINE',),
            'pixal3d_mv_views': ('PIXAL3D_MV_VIEWS',),
            'ss32_coords': ('COORDS',),
            'ss32_resolution': ('INT', {'forceInput': True}),
            'source_latent_path': ('STRING', {'default': '/home/ai/ComfyUI/output/orbit3d_ss_latent_refinement/gaussian_baseline_seed1234_t1.000_r4.00/result_latent.safetensors', 'multiline':False}),
            'mode': (['audit_only','carve_confirmed'], {'default':'audit_only', 'tooltip':'audit_only exports proposals but outputs original SS64; carve_confirmed outputs raw + uncarved coarse.'}),
            'free_space_sources': (['mask_only','mask_and_moge','mask_and_both'],{'default':'mask_only','tooltip':'Mask: entire projected voxel footprint lies outside foreground. Optional depth: candidate is reliably in front of observed surface.'}),
            'min_independent_views': ('INT', {'default':2,'min':2,'max':4}),
            'min_view_angle_deg': ('FLOAT', {'default':20.0,'min':1.,'max':90.,'step':1.}),
            'mask_guard_pixels': ('INT', {'default':3,'min':0,'max':12}),
            'depth_front_margin_voxels': ('FLOAT', {'default':3.,'min':1.,'max':15.,'step':.5}),
            'depth_min_confidence': ('FLOAT', {'default':.60,'min':.5,'max':1.,'step':.05}),
            'axis_x_source_px': ('FLOAT', {'default':1243.5,'min':0.,'max':10000.,'step':.25}),
            'source_image_width_px': ('INT', {'default':2432,'min':32,'max':16384}),
            'min_view_alignment_fraction': ('FLOAT', {'default':.65,'min':0.,'max':1.,'step':.05}),
            'max_added_voxels': ('INT', {'default':6000,'min':0,'max':50000,'step':100}),
            'min_ss32_vs_raw32_iou': ('FLOAT', {'default':.80,'min':0.,'max':1.,'step':.05}),
            'export_ply': ('BOOLEAN', {'default':True}),
            'output_dir': ('STRING', {'default':'','multiline':False}),
        }}

    @torch.no_grad()
    def process(self,pipeline,pixal3d_mv_views,ss32_coords,ss32_resolution,
                source_latent_path,mode='audit_only',free_space_sources='mask_only',
                min_independent_views=2,min_view_angle_deg=20.,mask_guard_pixels=3,
                depth_front_margin_voxels=3.,depth_min_confidence=.6,
                axis_x_source_px=1243.5,source_image_width_px=2432,
                min_view_alignment_fraction=.65,max_added_voxels=6000,
                min_ss32_vs_raw32_iou=.80,export_ply=True,output_dir=''):
        if not getattr(pipeline,'isPixal3DMV',False):
            raise ValueError('Requires Pixal3D MV pipeline')
        if int(ss32_resolution)!=32:
            raise ValueError('Expected SS32 coordinates and ss32_resolution=32')
        if not isinstance(pixal3d_mv_views,dict):
            raise TypeError('pixal3d_mv_views required: use existing MultiView Config output')
        views=pixal3d_mv_views
        if views.get('alphas') is None:
            raise ValueError('No foreground alphas in pixal3d_mv_views; cannot prove free space')
        if mode not in ('audit_only','carve_confirmed'):
            raise ValueError('Unknown mode')
        if free_space_sources not in ('mask_only','mask_and_moge','mask_and_both'):
            raise ValueError('Unknown free_space_sources')
        if not (0 <= mask_guard_pixels <= 12):raise ValueError('Invalid mask guard')
        coarse32=_volume_from_coords(ss32_coords,32)
        z,source_path=_load_latent(source_latent_path)
        decoder,standalone=_standalone_decoder(pipeline)
        original_device=next(decoder.parameters()).device
        device=torch.device(pipeline.device)
        try:
            decoder.eval().to(device)
            logits=decoder(z.to(device=device,dtype=next(decoder.parameters()).dtype))
            if tuple(logits.shape)!=(1,1,64,64,64):
                raise RuntimeError(f'Unexpected decoder shape {tuple(logits.shape)}')
            if not bool(torch.isfinite(logits).all()):raise ValueError('Nonfinite SS64 logits')
            raw64=(logits[0,0]>0).cpu().numpy()
        finally:
            if standalone:
                decoder.cpu();del decoder
            else:
                decoder.to(original_device)
            if pipeline.low_vram:
                pipeline._cleanup_cuda()
        cg=_candidate_grids(coarse32,raw64)
        candidate=cg['candidates']
        true32=_coarse_from_64(raw64)
        inter=int(np.count_nonzero(coarse32 & true32))
        union=int(np.count_nonzero(coarse32 | true32))
        iou=inter/union if union else 1.
        if iou<float(min_ss32_vs_raw32_iou):
            raise RuntimeError(f'SS32-vs-A downsample IoU={iou:.4f} < min={min_ss32_vs_raw32_iou:.4f}; likely mismatched checkpoints')
        xyz=np.argwhere(candidate).astype(np.int64)
        original_xyz=np.argwhere(raw64).astype(np.int64)
        n=len(xyz)
        if n==0:
            raise RuntimeError('No coarse additions to audit')
        if n>50000:
            raise RuntimeError('Excessive coarse expansion (>50000 candidates)')
        cam=views['transform_matrix'].to(device=device,dtype=torch.float32)
        fov=views['camera_angle_x'].to(device=device,dtype=torch.float32)
        dist=views['camera_distance'].to(device=device,dtype=torch.float32)
        if cam.ndim!=4 or cam.shape[0]!=1:
            raise ValueError('Expected [1,V,4,4] camera transforms')
        V=int(cam.shape[1])
        if V < int(min_independent_views):
            raise ValueError('Insufficient camera views')
        scale=float(torch.as_tensor(views['mesh_scale']).flatten()[0].item())
        if scale<=0 or not math.isfinite(scale):raise ValueError('Invalid mesh scale')
        image_width=int(source_image_width_px)
        if not (0<=float(axis_x_source_px)<image_width):raise ValueError('Invalid axis X calibration')
        dx=(float(axis_x_source_px)-image_width/2.)*(512./image_width)
        unit=1./(63.*scale)
        pj=ProjGrid(grid_resolution=64,image_resolution=512).to(device)
        cm=compute_relative_calc_mat(cam,dist,pj.front_view_transform_matrix)
        base=pj.grid_points
        def world(rows):
            flat=rows[:,0]*4096+rows[:,1]*64+rows[:,2]
            return (base[torch.as_tensor(flat,device=device,dtype=torch.long)]/scale/2.)[None]
        points=world(xyz)
        anchors=world(original_xyz)
        corner_points=_cell_corners(points,unit)
        dirs=cam[0,:,:3,2].detach().cpu().numpy().astype(np.float64)
        dirs/=np.maximum(np.linalg.norm(dirs,axis=1,keepdims=True),1e-12)
        mask_votes=np.zeros((V,n),dtype=bool)
        depth_votes=np.zeros((V,n),dtype=bool)
        eligible_views=[]
        detail=[]
        requested=({'mask_only':[], 'mask_and_moge':['moge'],
                    'mask_and_both':['moge','marigold']})[free_space_sources]
        avail=[k for k in requested if views.get(k+'_depth_native') is not None
               and views.get(k+'_alpha_native') is not None]
        if requested and not avail:
            raise ValueError('Requested depth source(s) unavailable; switch to mask_only')
        for v in range(V):
            alph=_getmap(views,'alphas',v)
            if alph is None:raise ValueError('Missing mask view')
            # Check alignment against the native SS64 as an independent safety
            # gate. Bad views cannot produce evidence of free space.
            ap,ad,aval=project_points_to_image_batch(anchors,cm[0:1,v],fov[0:1,v],512)
            apcpu=ap[0].detach().cpu().float();adcpu=ad[0].detach().cpu().float()
            apx,ok=_apply_axis_x_offset(apcpu,adcpu,dx)
            av=(ok & (_sample(alph,apx)>.5))
            ratio=float(av.sum()/max(int(ok.sum()),1))
            is_usable=int(ok.sum())>=max(25,int(.10*len(original_xyz))) and ratio>=float(min_view_alignment_fraction)
            rd={'view':int(v),'usable':bool(is_usable),'anchor_inside_alpha_fraction':ratio,
                'mask_evidence':0,'depth_evidence':0,'depth_fits':{}}
            if not is_usable:
                detail.append(rd);continue
            eligible_views.append(v)
            cxy,cok=_project_corners(corner_points,cm[0:1,v],fov[0:1,v],dx,n)
            _,bg,_=_footprint_mask_hit(alph.numpy(),cxy,cok,guard=int(mask_guard_pixels))
            mask_votes[v]=bg
            rd['mask_evidence']=int(bg.sum())
            if avail:
                p,d,pvalid=project_points_to_image_batch(points,cm[0:1,v],fov[0:1,v],512)
                pxc,dok=_apply_axis_x_offset(p[0].detach().cpu().float(),
                                              d[0].detach().cpu().float(),dx)
                depth=d[0].detach().cpu().float().numpy()
                adp=adcpu.numpy()
                ax=apx[:,0].round().long().clamp(0,511).numpy()
                ay=apx[:,1].round().long().clamp(0,511).numpy()
                aid=ay*512+ax
                zbuffer=np.full(512*512,np.inf,dtype=np.float32)
                np.minimum.at(zbuffer,aid[ok],adp[ok])
                anchored=ok&(adp<=zbuffer[aid]+1.5*unit)&(_sample(alph,apx)>.8)
                obs_alpha=_sample(alph,pxc)
                for key in avail:
                    dm=_getmap(views,key+'_depth_native',v)
                    am=_getmap(views,key+'_alpha_native',v)
                    confidence=_getmap(views,'moge_geometry_confidence' if key=='moge' else 'geometry_confidence',v)
                    aok=_sample(am,apx)>.8
                    if confidence is not None:
                        aok &= _sample(confidence,apx)>=float(depth_min_confidence)
                    fit=_fit_depth(_sample(dm,apx),adp,anchored&aok,unit)
                    rd['depth_fits'][key]=fit
                    if not fit['usable']:
                        continue
                    obs=_sample(dm,pxc)
                    vmask=_sample(am,pxc)>.8
                    confident=(_sample(confidence,pxc)>=float(depth_min_confidence)
                               if confidence is not None else np.ones(n,dtype=bool))
                    margin=max(float(depth_front_margin_voxels),2*fit['p90_error_vox'])*unit
                    predicted=fit['a']*obs+fit['b']
                    is_front=(dok&(obs_alpha>.8)&vmask&confident&np.isfinite(obs)
                              &(depth < predicted-margin))
                    depth_votes[v]|=is_front
                rd['depth_evidence']=int(depth_votes[v].sum())
            detail.append(rd)
        if len(eligible_views)<int(min_independent_views):
            raise RuntimeError(f'Only {len(eligible_views)} view(s) passed SS64/mask alignment QA; '
                               f'best fractions={sorted((round(d["anchor_inside_alpha_fraction"],3) for d in detail), reverse=True)[:8]}. '
                               'Cannot safely carve. Check axis offset, camera/framing, mask alignment.')
        confirmed=_angular_agree(mask_votes|depth_votes,dirs,int(min_independent_views),
                                  float(min_view_angle_deg))
        confirmed_grid=np.zeros((64,64,64),dtype=bool)
        confirmed_grid[xyz[:,0],xyz[:,1],xyz[:,2]]=confirmed
        result,retained,removed=_compose(cg['coarse'],raw64,confirmed_grid,enabled=(mode=='carve_confirmed'))
        added=int(retained.sum())
        if added>int(max_added_voxels):
            raise RuntimeError(f'Would add {added} voxels (>max_added_voxels={max_added_voxels}); '
                               'no output generated. Investigate the candidate mask first.')
        import folder_paths
        base_dir=(Path(output_dir).expanduser() if str(output_dir).strip()
                  else Path(folder_paths.get_output_directory())/'orbit3d_ss32_mv_carve')
        root=base_dir/(datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:8])
        root.mkdir(parents=True,exist_ok=False)
        if export_ply:
            _color_overlay(root/'carve_overlay.ply',raw64,retained,removed)
            _write_ply_points(root/'original_ss64.ply',raw64,(55,165,240))
            _write_ply_points(root/'coarse_retained.ply',retained,(245,183,40))
            _write_ply_points(root/'coarse_carved.ply',removed,(245,70,60))
        np.savez_compressed(root/'classification.npz',
             native_ss64=raw64,source_ss32=coarse32,coarse_candidate=candidate,
             carve_confirmed=confirmed_grid,coarse_retained=retained,
             mask_votes=mask_votes.sum(axis=0).astype(np.uint16),
             depth_votes=depth_votes.sum(axis=0).astype(np.uint16),
             candidate_xyz=xyz.astype(np.uint8))
        report={'experiment':'SS32 MV negative-space carving, NOT trained cascade',
                'mode':mode,'source_latent_path':str(source_path),
                'input_ss32_voxels':int(coarse32.sum()),'native_ss64_voxels':int(raw64.sum()),
                'raw_ss64_outside_ss32_voxels':int((raw64&~cg['coarse']).sum()),
                'ss32_vs_native_ss64_downsample_iou':float(iou),
                'candidate_coarse_only_voxels':int(candidate.sum()),
                'confirmed_free_voxels':int(removed.sum()),
                'coarse_retained_voxels':added,'output_voxels':int(result.sum()),
                'eligible_views':len(eligible_views),'total_views':V,
                'silhouette_evidence_count':int(np.any(mask_votes,axis=0).sum()),
                'depth_evidence_count':int(np.any(depth_votes,axis=0).sum()),
                'multi_angular_confirmed':int(confirmed.sum()),
                'free_space_sources':free_space_sources,'mask_guard_pixels':int(mask_guard_pixels),
                'min_independent_views':int(min_independent_views),'min_view_angle_deg':float(min_view_angle_deg),
                'axis_shift_512_px':float(dx),'original_ss64_invariant_preserved':True,
                'warnings':['UNOBSERVED COARSE voxels are retained, not proven filled.',
                  'Natural empty gaps behind surfaces may remain; a coarse-to-fine trained model is needed to disambiguate.',
                  'Even carve_confirmed may produce Shape512 artifacts. Inspect carve_overlay.ply before generating Shape512.',
                  'Mask/depth alignment is checked against original SS64; if camera axis correction is already baked in, recheck axis_x_source_px.'],
                'per_view':detail}
        (root/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
        print('[Orbit3D SS32 MV Carve] '+json.dumps({k:v for k,v in report.items() if k not in ('per_view','warnings')},ensure_ascii=False),flush=True)
        return (_grid_to_coords(result),64,pipeline,_grid_to_coords(raw64),
                _grid_to_coords(retained),_grid_to_coords(removed),
                json.dumps({k:v for k,v in report.items() if k!='per_view'},ensure_ascii=False,indent=2),str(root))
