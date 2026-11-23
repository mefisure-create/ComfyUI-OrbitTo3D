"""Replay captured SS64 Shape512 inputs; exchange only shared positive projected features.
No image extraction, no coordinate changes, no checkpoint weights changed.
Run receiver G and T separately. Each call runs its own native replay control first.
"""
from pathlib import Path
import json, tempfile
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from . import experimental_resolution_nodes as er
from .orbit_shape_input_audit_nodes import cpu, check_coords, align, override_instance, FORMAT
from ..trellis2.modules.sparse import SparseTensor

ROOT = Path('/home/ai/orbit3d-gt-dataset/results/Item_03_Persistent_Core_Audit')
CORE = torch.tensor([[21,45,29],[21,46,29],[22,45,29],[22,46,29]])
FIELDS = ('coords','proj','global','neg_proj','neg_global','noise','slat_coords','slat_feats')

def read_audit(path):
    p=Path(path).expanduser().resolve()
    meta=json.loads((p/'manifest.json').read_text())
    if meta.get('format')!=FORMAT: raise ValueError(f'Not a Shape Input Audit: {p}')
    with safe_open(str(p/'tensors.safetensors'),framework='pt',device='cpu') as f:
        d={k:f.get_tensor(k) for k in FIELDS}
    c=d['coords'];check_coords(c,str(p));check_coords(d['slat_coords'],str(p)+' SLat')
    if len(c)!=meta['num_tokens']: raise ValueError('Manifest count mismatch')
    for k in ('proj','neg_proj','noise','slat_feats'):
        if d[k].ndim!=2 or d[k].shape[0]!=len(c): raise ValueError(f'Bad {k}: {p}')
    for k in FIELDS:
        if k not in ('coords','slat_coords') and (not d[k].is_floating_point() or not d[k].isfinite().all()):raise ValueError(f'Bad {k}: {p}')
    if d['noise'].shape!=(len(c),32) or d['slat_feats'].shape!=(len(c),32):raise ValueError('Expected 32-channel Shape Flow')
    i,j=align(d['slat_coords'],c)
    if len(i)!=len(c) or len(d['slat_coords'])!=len(c):raise ValueError('Saved output support differs')
    d['slat_feats']=d['slat_feats'][j].contiguous()
    return p,meta,d

def match_inputs(g,t):
    _,gm,G=g;_,tm,T=t
    if gm['settings']!=tm['settings']:raise ValueError('Captured settings differ; do not silently mix configurations')
    if gm['camera_sha256']!=tm['camera_sha256'] or gm['view_names']!=tm['view_names']:raise ValueError('Camera or view order mismatch')
    if len(G['coords'])!=5199 or len(T['coords'])!=4967:raise ValueError('Expected historical G=5199, T=4967')
    gi,ti=align(T['coords'],G['coords'])
    if len(gi)!=4209:raise ValueError('Expected 4209 shared spatial keys')
    for k in ('global','neg_global'):
        if G[k].dtype!=T[k].dtype or not torch.equal(G[k],T[k]):raise ValueError(f'{k} mismatch')
    for k in ('noise','proj','neg_proj'):
        if G[k].dtype!=T[k].dtype or G[k].shape[1:]!=T[k].shape[1:]:raise ValueError(f'{k} dtype/shape mismatch')
    if not torch.equal(G['noise'][gi],T['noise'][ti]):raise ValueError('Common noise differs; use T_matched_v2')
    if not torch.equal(G['neg_proj'][gi],T['neg_proj'][ti]):raise ValueError('Negative projected conditioning differs')
    s=gm['settings']
    if int(s['sparse_structure_resolution'])!=64 or float(s['dino_lock'])!=0 or str(s['rope_coordinate_mode'])!='native':raise ValueError('Expected audited native RoPE, SS64 and dino_lock=0')
    return gi,ti

def swap_features(own,other,ii,jj):
    p=own.clone();p[ii]=other[jj];exclusive=torch.ones(len(p),dtype=torch.bool);exclusive[ii]=False
    if not torch.equal(p[ii],other[jj]) or not torch.equal(p[exclusive],own[exclusive]):raise RuntimeError('Swap verification failed')
    return p,exclusive

def dist_regions(c):
    r=(c[:,None,1:].long()-CORE[None]).abs().amax(-1).amin(-1)
    if int((r==0).sum())!=4:raise ValueError('Historical core missing')
    return {'all':torch.ones(len(c),dtype=torch.bool),'core':r==0,'R1':r<=1,'R3':r<=3}

def metrics(a,b):
    a=a.double();b=b.double();d=a-b;norm=float(d.norm());return {'n':len(a),'l2':norm,'rms':float(d.square().mean().sqrt()),'max_abs':float(d.abs().max()),'relative_l2':norm/max(float(b.norm()),1e-12),'exact':bool(torch.equal(a,b))}

def stats(a,b,c):return {k:metrics(a[m],b[m]) for k,m in dist_regions(c).items()}

def aligned_output(slat,c):
    sc=cpu(slat.coords);z=cpu(slat.feats);check_coords(sc,'output');i,j=align(sc,c)
    if len(sc)!=len(c) or len(i)!=len(c) or z.shape!=(len(c),32) or not z.isfinite().all():raise ValueError('Output changed support or invalid features')
    return sc,z,z[j].contiguous()

def checkpoint(p,sc,z):
    p.mkdir();save_file({'coords':sc.contiguous(),'feats':z.contiguous()},str(p/'tensors.safetensors'))
    (p/'manifest.json').write_text(json.dumps({'format':'orbit3d_stage_checkpoint_v1','kind':'shape512','resolution':512,'num_tokens':len(sc),'channels':32,'dtype':str(z.dtype)},indent=2)+'\n')

class Orbit3DSS64CrossConditioningAudit:
    CATEGORY='Orbit to 3D/Experimental'; FUNCTION='process'; OUTPUT_NODE=True
    RETURN_TYPES=('SHAPE_SLAT','INT','TRELLIS2PIPELINE','INT','SHAPE_SLAT','STRING')
    RETURN_NAMES=('shape_slat','decode_resolution','pipeline','num_tokens','control_shape_slat','audit_path')
    @classmethod
    def INPUT_TYPES(cls):
        return {'required':{'pipeline':('TRELLIS2PIPELINE',),'receiver':(['G','T'],{'default':'G'}),'g_audit':('STRING',{'default':str(ROOT/'shape_input_audit/G_native'),'multiline':False}),'t_audit':('STRING',{'default':str(ROOT/'shape_input_audit/T_matched_v2'),'multiline':False}),'output_root':('STRING',{'default':str(ROOT/'cross_conditioning_audit'),'multiline':False})}}
    @torch.no_grad()
    def process(self,pipeline,receiver,g_audit,t_audit,output_root):
        er._require_pixal3d_mv(pipeline)
        if receiver not in ('G','T'):raise ValueError(receiver)
        g,t=read_audit(g_audit),read_audit(t_audit);gi,ti=match_inputs(g,t)
        if receiver=='G':own,other,ii,jj=g,t,gi,ti
        else:own,other,ii,jj=t,g,ti,gi
        donor='T' if receiver=='G' else 'G';p,m,A=own;_,_,B=other;s=m['settings'];c=A['coords'];n=len(c)
        cross,exclusive=swap_features(A['proj'],B['proj'],ii,jj)
        root=Path(output_root).expanduser().resolve()/receiver
        if root.exists():raise FileExistsError(f'Output already exists: {root}; use new output_root')
        root.parent.mkdir(parents=True,exist_ok=True)
        params={'steps':int(s['shape_steps']),'guidance_strength':s['shape_guidance_strength'],'guidance_rescale':s['shape_guidance_rescale'],'guidance_interval':[s['shape_guidance_interval_start'],s['shape_guidance_interval_end']],'rescale_t':s['shape_rescale_t']}
        sampler_type=getattr(er._trellis.samplers,f'Flow{pipeline.GetSamplerName(s["shape_sampler"])}GuidanceIntervalSampler')
        saved_sampler=pipeline.shape_slat_sampler
        pipeline.unload_shape_slat_flow_model_1024();pipeline.load_shape_slat_flow_model_512()
        model=pipeline.models['shape_slat_flow_model_512'];dev=pipeline.device
        if model.in_channels!=32:raise ValueError('Unexpected flow model channel count')
        def sample(proj):
            coords=c.to(dev); pos={'global':A['global'].clone().to(dev),'proj':SparseTensor(coords=coords,feats=proj.clone().to(dev))}; neg={'global':A['neg_global'].clone().to(dev),'proj':SparseTensor(coords=coords,feats=A['neg_proj'].clone().to(dev))}
            cond={'cond':pos,'neg_cond':neg};sampler=sampler_type(**pipeline._pretrained_args['shape_slat_sampler']['args']);pipeline.shape_slat_sampler=sampler;old=sampler.sample;called=[]
            def inject(flow,noise,*aa,**kw):
                if called:raise RuntimeError('Unexpected repeated sampler invocation')
                if not torch.equal(cpu(noise.coords),c) or noise.feats.dtype!=A['noise'].dtype or noise.feats.shape!=A['noise'].shape:raise ValueError('Native noise shape/dtype/order differs')
                for ck,orig in (('cond',pos),('neg_cond',neg)):
                    x=kw[ck]
                    if not torch.equal(cpu(x['proj'].coords),c) or not torch.equal(cpu(x['proj'].feats),cpu(orig['proj'].feats)) or not torch.equal(cpu(x['global']),cpu(orig['global'])):raise ValueError('Sampler conditioning mismatch')
                # Compare to captured immutable CPU values, not only to the passed objects.
                if not torch.equal(cpu(kw['cond']['proj'].feats),proj) or not torch.equal(cpu(kw['neg_cond']['proj'].feats),A['neg_proj']) or not torch.equal(cpu(kw['cond']['global']),A['global']) or not torch.equal(cpu(kw['neg_cond']['global']),A['neg_global']):raise ValueError('Sampler did not receive the intended conditioning')
                noise=noise.replace(A['noise'].clone().to(noise.feats.device));noise.clear_spatial_cache()
                if not torch.equal(cpu(noise.feats),A['noise']):raise ValueError('Noise injection mismatch')
                called.append(True);return old(flow,noise,*aa,**kw)
            # Native deterministic solvers normally do not use RNG after initial noise;
            # fork and reset a common RNG state anyway for both replays.
            devices=[torch.device(dev).index or 0] if torch.device(dev).type=='cuda' else []
            with torch.random.fork_rng(devices=devices), er._trellis._orbit3d_seed_scope('fixed',int(s['shape_seed'])), er._temporary_rope_coordinate_scale(model,1.0), override_instance(sampler,'sample',inject):
                out=pipeline.sample_shape_slat(cond,model,coords,params,verbose=bool(s['verbose']),dino_lock=s['dino_lock'],dino_substeps=s['dino_substeps'],dino_foundation_cap=s['dino_foundation_cap'])
            if len(called)!=1:raise RuntimeError('Noise interception failed')
            return out
        try:
            print(f'[Cross Conditioning] {receiver} native replay: {n} tokens, saved noise and all original conditioning',flush=True)
            control=sample(A['proj']);cc,cz,ca=aligned_output(control,c);replay=stats(ca,A['slat_feats'],c)
            print('[Cross Conditioning] replay vs historical:',replay['all'],flush=True)
            print(f'[Cross Conditioning] {receiver} <- {donor}: {len(ii)} projected rows replaced, {int(exclusive.sum())} exclusive rows unchanged',flush=True)
            result=sample(cross);rc,rz,ra=aligned_output(result,c)
        finally:
            pipeline.shape_slat_sampler=saved_sampler
            if not pipeline.keep_models_loaded:pipeline.unload_shape_slat_flow_model_512()
        delta=stats(ra,ca,c);ref_common=B['slat_feats'][jj];own_common=ca[ii];new_common=ra[ii];common_coords=c[ii]
        d0=ref_common.double()-own_common.double();d1=new_common.double()-own_common.double();
        projection={}
        for k,mask in dist_regions(common_coords).items():
            x=d0[mask];y=d1[mask];den=float(x.square().sum());projection[k]=float((x*y).sum())/den if den>0 else None
        report={'format':'orbit3d_cross_conditioning_audit_v1','receiver':receiver,'donor':donor,'inputs':{'G':str(g[0]),'T':str(t[0])},'settings':s,'camera_sha256':m['camera_sha256'],'sampler':sampler_type.__name__,'support':n,'common':len(ii),'exclusive':int(exclusive.sum()),'changed_projected_rows':int((cross[ii]!=A['proj'][ii]).any(1).sum()),'conditioning_delta_common':metrics(cross[ii],A['proj'][ii]),'checks':{'common_noise_exact_G_T':True,'unchanged_coords':True,'unchanged_noise':True,'unchanged_global_and_negative':True,'exclusive_proj_exact':True,'shared_proj_exact_donor':True},'control_vs_historical':replay,'cross_vs_control':delta,'control_vs_donor_on_common':stats(own_common,ref_common,common_coords),'cross_vs_donor_on_common':stats(new_common,ref_common,common_coords),'projection_control_to_donor':projection,'notes':'Control and crossed calls use identical saved receiver noise, support, global and negative conditioning. Only common positive projected rows differ. Historical replay numerical differences must be checked before relying on old geometry. Native sampler and denormalization used; no training or occupancy edits.'}
        with tempfile.TemporaryDirectory(prefix='.cross_',dir=root.parent) as td:
            stage=Path(td)/'result';stage.mkdir();checkpoint(stage/'control',cc,cz);checkpoint(stage/'crossed',rc,rz);(stage/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n');
            if root.exists():raise FileExistsError(root)
            stage.rename(root)
        print('[Cross Conditioning] saved:',root,'cross vs control:',delta['all'],flush=True)
        return (result,1024,pipeline,n,control,str(root))
