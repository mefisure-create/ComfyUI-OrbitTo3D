"""Experimental, instance-scoped Shape512 input capture for OrbitTo3D.
Install in orbit3d_ext and register Orbit3DSS64Shape512InputAudit in __init__.py.
Native mode does not alter conditioning, sampler, noise, coords or weights.
Reference mode replaces initial noise on matching coordinates only.
"""
from __future__ import annotations
from contextlib import contextmanager
from pathlib import Path
import hashlib
import inspect
import json
import os
import tempfile
import torch
from safetensors.torch import save_file
from safetensors import safe_open
from .experimental_resolution_nodes import Orbit3DSS64Shape512Experimental

FORMAT = 'orbit3d_shape_input_audit_v1'


def cpu(t):
    return t.detach().to('cpu').contiguous().clone()


def check_coords(c, name):
    if c.ndim != 2 or c.shape[1] != 4 or c.is_floating_point() or c.is_complex() or c.shape[0] == 0:
        raise ValueError(f'{name}: expected nonempty integer [N,4] coordinates')
    if not bool((c[:, 0] == 0).all()) or int(c[:,1:].min()) < 0 or int(c[:,1:].max()) >= 64:
        raise ValueError(f'{name}: expected batch 0, R64')
    if len(torch.unique(c, dim=0)) != len(c):
        raise ValueError(f'{name}: duplicate coordinates')


def packed(c):
    c = c.to(device='cpu', dtype=torch.int64)
    return c[:,1]*4096 + c[:,2]*64 + c[:,3]


def align(ref, target):
    """Return target row and matching ref row, without changing either order."""
    a, b = packed(ref), packed(target)
    vals, order = torch.sort(a)
    idx = torch.searchsorted(vals, b)
    safe = idx.clamp(max=len(vals)-1)
    ok = (idx < len(vals)) & (vals[safe] == b)
    return torch.nonzero(ok, as_tuple=False).flatten(), order[safe[ok]]


def fingerprint(views):
    h = hashlib.sha256()
    for key in ('transform_matrix','camera_angle_x','camera_distance','mesh_scale'):
        t = torch.as_tensor(views[key]).detach().to(device='cpu', dtype=torch.float32).contiguous()
        h.update(key.encode()); h.update(str(tuple(t.shape)).encode()); h.update(t.numpy().tobytes())
    return h.hexdigest()


@contextmanager
def override_instance(obj, name, fn):
    # Do not modify class, model weights, or any other pipeline instance.
    old = vars(obj).get(name)
    had = name in vars(obj)
    setattr(obj, name, fn)
    try:
        yield
    finally:
        if had:
            setattr(obj, name, old)
        else:
            delattr(obj, name)


def gather_weights(w, coords, name):
    if w is None:
        return None
    if w.ndim != 4 or w.shape[0] != 1 or w.shape[2] != 64**3 or w.shape[3] != 1:
        raise ValueError(f'{name}: expected [1,V,64^3,1], got {tuple(w.shape)}')
    flat = packed(coords).to(w.device)
    # Slice only occupied tokens. Never copy the entire dense weight tensor to CPU.
    return cpu(w[0,:,:,0].index_select(1,flat).transpose(0,1))


def fresh_save(root, tensors, meta):
    if root.exists():
        raise FileExistsError(f'Refusing to overwrite audit: {root}')
    root.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.shape_input_audit_', dir=root.parent) as td:
        p = Path(td)/'stage'; p.mkdir()
        save_file({k:v.contiguous() for k,v in tensors.items()}, str(p/'tensors.safetensors'))
        (p/'manifest.json').write_text(json.dumps(meta, indent=2, allow_nan=False)+'\n')
        if root.exists(): raise FileExistsError(root)
        p.rename(root)


class Orbit3DSS64Shape512InputAudit(Orbit3DSS64Shape512Experimental):
    """Capture the actual native Shape512 inputs and output, optionally align noise."""
    @classmethod
    def INPUT_TYPES(cls):
        base = super().INPUT_TYPES()
        required = dict(base['required'])
        required.update({
            'audit_path': ('STRING', {'default':'/home/ai/orbit3d-gt-dataset/results/Item_03_Persistent_Core_Audit/shape_input_audit/G_native','multiline':False}),
            'audit_noise_mode': (['native','match_reference'], {'default':'native'}),
            'audit_noise_reference': ('STRING', {'default':'','multiline':False}),
        })
        return {'required':required,'optional':dict(base.get('optional',{}))}

    def process(self, pipeline, coords, *args, audit_path, audit_noise_mode='native', audit_noise_reference='', **kwargs):
        root = Path(audit_path).expanduser().resolve()
        if root.exists(): raise FileExistsError(f'Audit path already exists: {root}')
        if audit_noise_mode not in ('native','match_reference'): raise ValueError(audit_noise_mode)
        bound = inspect.signature(Orbit3DSS64Shape512Experimental.process).bind(self,pipeline,coords,*args,**kwargs)
        bound.apply_defaults()
        settings = {k:v for k,v in bound.arguments.items() if k not in ('self','pipeline','coords','pixal3d_mv_views')}
        if int(settings['sparse_structure_resolution']) != 64: raise ValueError('This audit is R64 only')
        views = bound.arguments['pixal3d_mv_views']
        if views is None: raise ValueError('Missing pixal3d_mv_views')
        c = cpu(coords); check_coords(c,'input')
        data = {'coords':c}
        meta = {'format':FORMAT,'settings':settings,'num_tokens':len(c),'noise_mode':audit_noise_mode,
                'camera_sha256':fingerprint(views), 'view_names':list(views.get('view_names',[])),
                'noise_reference':None,'noise_common_count':None,'visibility_captured':False,
                'depth_captured':False,'extractor_weights_captured':False}
        ref_coords = ref_noise = None
        if audit_noise_mode == 'match_reference':
            if not str(audit_noise_reference).strip(): raise ValueError('Set audit_noise_reference')
            ref = Path(audit_noise_reference).expanduser().resolve()
            if ref.is_dir(): ref = ref/'tensors.safetensors'
            manifest = json.loads((ref.parent/'manifest.json').read_text())
            if manifest.get('format')!=FORMAT: raise ValueError('Wrong noise reference format')
            with safe_open(str(ref),framework='pt',device='cpu') as f:
                ref_coords=f.get_tensor('coords'); ref_noise=f.get_tensor('noise')
            check_coords(ref_coords,'reference');
            if ref_noise.ndim!=2 or ref_noise.shape[0]!=len(ref_coords) or not torch.isfinite(ref_noise).all():
                raise ValueError('Bad noise reference')
            meta['noise_reference']=str(ref)
        old_vis=pipeline._build_sparse_mv_visibility
        old_depth=pipeline._shape512_marigold_diagnostics
        old_extract=pipeline._run_mv_extractor
        old_sample=pipeline.sample_shape_slat
        def capture_weights(key,w,flag):
            if w is None: return
            if key in data: raise RuntimeError(f'Unexpected second capture of {key}')
            data[key]=gather_weights(w,c,key);meta[flag]=True
        def vis(*a,**kw):
            w=old_vis(*a,**kw);capture_weights('visibility',w,'visibility_captured');return w
        def depth(*a,**kw):
            w=old_depth(*a,**kw);capture_weights('depth_weights',w,'depth_captured');return w
        def extract(*a,**kw):
            params=inspect.signature(old_extract).bind(*a,**kw);params.apply_defaults()
            w=params.arguments['visibility_weights']
            capture_weights('extractor_weights',w,'extractor_weights_captured')
            # View names in the extractor may be synthesized if the input lacks them.
            vv=params.arguments['views']; names=list(vv.get('view_names',[]))
            if names: meta['view_names']=names
            return old_extract(*a,**kw)
        def sample(cond,flow_model,coords_,*a,**kw):
            if 'proj' in data: raise RuntimeError('Unexpected second Shape Flow call')
            if not torch.equal(cpu(coords_),c): raise RuntimeError('Unexpected Shape Flow coordinate order')
            positive=cond['cond']; proj=positive['proj']; glob=positive['global']
            pc=cpu(proj.coords)
            if not torch.equal(pc,c): raise RuntimeError('Projected conditioning coordinate order differs')
            data['proj']=cpu(proj.feats); data['global']=cpu(glob)
            negative=cond.get('neg_cond',{})
            if 'proj' in negative:
                neg=negative['proj']
                if not torch.equal(cpu(neg.coords),c): raise RuntimeError('Negative conditioning coordinate order differs')
                data['neg_proj']=cpu(neg.feats)
            if 'global' in negative: data['neg_global']=cpu(negative['global'])
            sampler=pipeline.shape_slat_sampler
            old_sampler=sampler.sample
            def sampler_capture(model,noise,*sa,**sk):
                if 'noise' in data: raise RuntimeError('Unexpected second sampler call')
                if not torch.equal(cpu(noise.coords),c): raise RuntimeError('Noise coordinate order differs')
                if ref_coords is not None:
                    ii,jj=align(ref_coords,c)
                    if len(ii)==0 or ref_noise.shape[1:]!=noise.feats.shape[1:] or ref_noise.dtype!=noise.feats.dtype:
                        raise ValueError('Reference noise incompatible or no common tokens')
                    # Keep the native draw on new coordinates. Replace only matched rows.
                    f=noise.feats.clone(); f[ii.to(f.device)]=ref_noise[jj].to(f.device)
                    noise=noise.replace(f);meta['noise_common_count']=int(len(ii))
                data['noise']=cpu(noise.feats)
                return old_sampler(model,noise,*sa,**sk)
            with override_instance(sampler,'sample',sampler_capture):
                return old_sample(cond,flow_model,coords_,*a,**kw)
        with override_instance(pipeline,'_build_sparse_mv_visibility',vis), \
             override_instance(pipeline,'_shape512_marigold_diagnostics',depth), \
             override_instance(pipeline,'_run_mv_extractor',extract), \
             override_instance(pipeline,'sample_shape_slat',sample):
            result=super().process(pipeline,coords,*args,**kwargs)
        slat=result[0]; sc=cpu(slat.coords); check_coords(sc,'output')
        if not torch.equal(torch.sort(packed(sc)).values,torch.sort(packed(c)).values):
            raise RuntimeError('Output SLat support differs from input')
        data['slat_coords']=sc;data['slat_feats']=cpu(slat.feats)
        for key in ('proj','global','noise','slat_feats'):
            if key not in data or not torch.isfinite(data[key]).all(): raise RuntimeError(f'Missing/nonfinite {key}')
        meta['tensors']={k:{'shape':list(v.shape),'dtype':str(v.dtype)} for k,v in data.items()}
        fresh_save(root,data,meta)
        print(f'[Orbit3D Shape Input Audit] saved {root}; noise={audit_noise_mode}; matched={meta["noise_common_count"]}; tensors={list(data)}',flush=True)
        return result
