"""Read-only Euler Shape Flow diagnostics on paired encoded latents.
Install in orbit3d_ext; no modifications to weights, occupancy or native sampling.
"""
from pathlib import Path
import inspect, json, math, tempfile
import numpy as np
import torch
from safetensors.torch import load_file, save_file
from .experimental_resolution_nodes import Orbit3DSS64Shape512Experimental
from .orbit_shape_input_audit_nodes import cpu, check_coords, align, override_instance, fingerprint

ROOT=Path('/home/ai/orbit3d-gt-dataset/results/Item_03_Persistent_Core_Audit')
PAIR=ROOT/'paired_roundtrip_01'
CORE=torch.tensor([[21,45,29],[21,46,29],[22,45,29],[22,46,29]])

def read_aligned(path,coords):
    p=Path(path).expanduser(); p=p/'tensors.safetensors' if p.is_dir() else p
    a=load_file(str(p),device='cpu'); ck,fk=('slat_coords','slat_feats') if 'slat_coords' in a else ('coords','feats')
    c,z=a[ck],a[fk];check_coords(c,str(p))
    ii,jj=align(c,coords)
    if len(c)!=len(coords) or len(ii)!=len(coords) or not torch.equal(ii,torch.arange(len(coords))):raise ValueError(f'{p}: support must be exactly identical')
    if z.shape!=(len(c),32) or not z.isfinite().all():raise ValueError(f'{p}: bad features')
    return z[jj].float().contiguous()

def regions(c):
    dist=(c[:,None,1:].long()-CORE[None]).abs().amax(-1).amin(-1)
    if int((dist==0).sum())!=4 or int((dist<=1).sum())!=34:raise ValueError('Unexpected core/R1 support')
    return {'core':dist==0,'R1':dist<=1,'outside_R1':dist>1,'all':torch.ones(len(c),dtype=torch.bool)}

def norm(x):return float(x.double().norm())
def projection(x,d):
    x=x.double().flatten();d=d.double().flatten();den=float(d@d)
    return float(x@d)/den if den>0 else None

def metrics(x0,z,vt,v,za,delta,m):
    x0,z,vt,v,za,delta=(q[m] for q in (x0,z,vt,v,za,delta))
    return {'n':int(m.sum()),'x0_error_l2':norm(x0-z),'x0_error_rms':norm(x0-z)/math.sqrt(z.numel()),'velocity_error_l2':norm(v-vt),'velocity_error_rms':norm(v-vt)/math.sqrt(z.numel()),'velocity_error_relative':norm(v-vt)/max(norm(vt),1e-12),'projection_A_to_B':projection(x0-za,delta),'delta_l2':norm(delta)}

def times_for(steps,rescale_t,requested):
    ts=np.linspace(1.,0.,steps+1);ts=rescale_t*ts/(1+(rescale_t-1)*ts)
    available=np.arange(1,steps) # avoid identical A/B at pure noise, and t=0
    if len(available)<len(requested):raise ValueError('Not enough native sampler steps')
    ix=[int(available[np.argmin(abs(ts[available]-x))]) for x in requested]
    if len(set(ix))!=len(ix):raise ValueError('Requested timesteps map to duplicate native steps; change probe_times')
    return ts,sorted(ix,reverse=True) # low noise first

class Orbit3DSS64Shape512VelocityAudit(Orbit3DSS64Shape512Experimental):
    @classmethod
    def INPUT_TYPES(cls):
        b=super().INPUT_TYPES(); r=dict(b['required']);r.update({
            'velocity_audit_path':('STRING',{'default':str(ROOT/'shape_velocity_audit'),'multiline':False}),
            'encoded_A':('STRING',{'default':str(PAIR/'A/gt_shape_slat.safetensors'),'multiline':False}),
            'encoded_B':('STRING',{'default':str(PAIR/'B/gt_shape_slat.safetensors'),'multiline':False}),
            'reference_F':('STRING',{'default':'/home/ai/orbit3d-gt-dataset/results/Item_03_Reencoded_Shape512','multiline':False}),
            'probe_times':('STRING',{'default':'0.2, 0.5, 0.85','multiline':False})})
        return {'required':r,'optional':dict(b.get('optional',{}))}

    @torch.no_grad()
    def process(self,pipeline,coords,*args,velocity_audit_path,encoded_A,encoded_B,reference_F='',probe_times='0.2, 0.5, 0.85',**kwargs):
        root=Path(velocity_audit_path).expanduser().resolve()
        if root.exists():raise FileExistsError(root)
        root.parent.mkdir(parents=True,exist_ok=True)
        bound=inspect.signature(Orbit3DSS64Shape512Experimental.process).bind(self,pipeline,coords,*args,**kwargs);bound.apply_defaults()
        settings={k:v for k,v in bound.arguments.items() if k not in ('self','pipeline','coords','pixal3d_mv_views')}
        if int(settings['sparse_structure_resolution'])!=64 or float(settings['dino_lock'])!=0:raise ValueError('R64 and dino_lock=0 required')
        if str(settings['shape_sampler']).lower()!='euler':raise ValueError('Use Euler to audit the same sampler trajectory; do not change settings silently')
        c=cpu(coords);check_coords(c,'input')
        if len(c)!=5301:raise ValueError('Use Reencoded_SS64 with 5301 tokens')
        a,b=read_aligned(encoded_A,c),read_aligned(encoded_B,c); masks=regions(c)
        fref=read_aligned(reference_F,c) if str(reference_F).strip() else None
        requested=[float(v.strip()) for v in probe_times.split(',')]
        if not 1<=len(requested)<=6 or any(not 0<t<1 for t in requested):raise ValueError('1–6 probe times strictly between 0 and 1')
        mean=torch.tensor(pipeline.shape_slat_normalization['mean'],dtype=torch.float32).reshape(1,-1)
        std=torch.tensor(pipeline.shape_slat_normalization['std'],dtype=torch.float32).reshape(1,-1)
        if mean.shape!=(1,32) or std.shape!=(1,32) or not mean.isfinite().all() or not std.isfinite().all() or not (std>0).all():raise ValueError('Invalid normalization')
        za=(a-mean)/std;zb=(b-mean)/std;delta=zb-za
        meta={'format':'orbit3d_shape_velocity_audit_v1','settings':settings,'camera_sha256':fingerprint(bound.arguments['pixal3d_mv_views']),'requested_times':requested,'support_count':len(c),'inputs':{'A':encoded_A,'B':encoded_B,'F_reference':reference_F},'probes':[],'native':[]}
        old_sample=pipeline.sample_shape_slat
        with tempfile.TemporaryDirectory(prefix='.velocity_audit_',dir=root.parent) as td:
            dest=Path(td)/'stage';dest.mkdir(); saved={}; selection=[{'group':'core','coord':q.tolist()} for q in CORE]
            def save_variant(tag,z):
                if z.shape!=(len(c),32) or not z.isfinite().all():raise ValueError(f'Bad output {tag}')
                p=dest/tag;p.mkdir();save_file({'coords':c.contiguous(),'feats':z.contiguous()},str(p/'tensors.safetensors'));(p/'selection.json').write_text(json.dumps(selection,indent=2)+'\n');saved[tag]=True
            def sample(cond,flow_model,coords_,*aa,**kw):
                if not torch.equal(cpu(coords_),c):raise ValueError('Shape Flow changed input coordinate order')
                sampler=pipeline.shape_slat_sampler; old=sampler.sample
                def probe(model,noise,*sa,**sk):
                    if sa:raise ValueError('Unexpected positional sampler arguments')
                    if type(sampler).__name__!='FlowEulerGuidanceIntervalSampler':raise ValueError(f'Unsupported sampler {type(sampler).__name__}')
                    if float(sk.get('dino_lock',0))!=0:raise ValueError('DINO lock must be disabled')
                    if not torch.equal(cpu(noise.coords),c) or noise.feats.shape!=za.shape:raise ValueError('Noise mismatch')
                    # No hand-implemented CFG: use the exact sampler inference methods.
                    allowed={'cond','neg_cond','steps','rescale_t','guidance_strength','guidance_rescale','guidance_interval','verbose','tqdm_desc','dino_lock','dino_substeps','dino_foundation_cap','rk4_cond_lock_strength','rk4_cond_lock_end_strength','debug_dino_alignment','debug_dino_interval'}
                    unknown=set(sk)-allowed
                    if unknown:raise ValueError(f'Unexpected sampler kwargs {unknown}; inspect before replay')
                    pos,neg=sk['cond'],sk['neg_cond'];
                    for cc in (pos,neg):
                        if not torch.equal(cpu(cc['proj'].coords),c):raise ValueError('Conditioning coordinate mismatch')
                    eps=cpu(noise.feats).float(); sigma=float(sampler.sigma_min)
                    if not 0<=sigma<1:raise ValueError('Invalid sigma_min')
                    steps=int(sk.get('steps',50));rescale=float(sk.get('rescale_t',1));ts,ix=times_for(steps,rescale,requested)
                    cfg={'neg_cond':neg,'guidance_strength':float(sk.get('guidance_strength',3.0)),'guidance_rescale':float(sk.get('guidance_rescale',0.0)),'guidance_interval':tuple(sk.get('guidance_interval',(0.,1.)))}
                    meta.update({'sampler':type(sampler).__name__,'sigma_min':sigma,'steps':steps,'rescale_t':rescale,'t_schedule':ts.tolist(),'cfg':{k:v for k,v in cfg.items() if k!='neg_cond'},'normalization':{'mean':mean.flatten().tolist(),'std':std.flatten().tolist()}})
                    # Run original sampling before any probe. Keep returned object unchanged.
                    ret=old(model,noise,**sk)
                    if len(ret.pred_x_0)!=steps or len(ret.pred_x_t)!=steps:raise ValueError('Unexpected native trajectory length')
                    def feats(s):
                        if not torch.equal(cpu(s.coords),c):raise ValueError('Unexpected prediction coordinates')
                        f=cpu(s.feats).float();
                        if not f.isfinite().all():raise ValueError('Nonfinite prediction')
                        return f
                    trace={'coords':c,'noise':eps,'A_normalized':za,'B_normalized':zb,'F_normalized':feats(ret.samples),'proj':cpu(pos['proj'].feats),'global':cpu(pos['global']),'neg_proj':cpu(neg['proj'].feats),'neg_global':cpu(neg['global'])}
                    save_variant('F',trace['F_normalized']*std+mean)
                    # Native trajectory endpoints and diagnostic straight-line states, same exact t.
                    for i in ix:
                        t=float(ts[i]); st=f's{i:02d}';sig=sigma+(1-sigma)*t
                        native_x=eps if i==0 else feats(ret.pred_x_t[i-1]);native_z=feats(ret.pred_x_0[i]);trace[f'{st}_native_x_t']=native_x;trace[f'{st}_native_x0']=native_z;save_variant(f'{st}_native',native_z*std+mean)
                        meta['native'].append({'tag':f'{st}_native','step_index':i,'t':t,'regions':{k:{'projection_A_to_B':projection((native_z-za)[m],delta[m]),'error_A_l2':norm((native_z-za)[m]),'error_B_l2':norm((native_z-zb)[m])} for k,m in masks.items()}})
                        # Preserve RNG state of production code after probes.
                        results={}
                        devices=[noise.feats.device.index or 0] if noise.feats.is_cuda else []
                        with torch.random.fork_rng(devices=devices):
                            for target,z in [('A',za),('B',zb)]:
                                x=(1-t)*z+sig*eps;vt=(1-sigma)*eps-z
                                trace[f'{st}_{target}_x_t']=x
                                for mode in ('positive','guided'):
                                    pk=dict(cfg)
                                    if mode=='positive':pk['guidance_strength']=1.0
                                    sx=noise.replace(x.to(device=noise.feats.device,dtype=noise.feats.dtype));sx.clear_spatial_cache()
                                    px,_,pv=sampler._get_model_prediction(model,sx,t,pos,**pk)
                                    pred=feats(px);v=feats(pv);tag=f'{st}_{target}_{mode}'
                                    trace[f'{tag}_x0']=pred;trace[f'{tag}_v']=v;save_variant(tag,pred*std+mean);results[target,mode]=(pred,v)
                                    meta['probes'].append({'tag':tag,'step_index':i,'t':t,'target':target,'mode':mode,'effective_guidance':pk['guidance_strength'] if pk['guidance_interval'][0]<=t<=pk['guidance_interval'][1] else 1.0,'regions':{k:metrics(pred,z,vt,v,za,delta,m) for k,m in masks.items()}})
                                    del sx,px,pv
                        # Paired differential: ideal conditional endpoint separation equals delta, not individual path error.
                        meta.setdefault('paired',[]).append({'step_index':i,'t':t,'modes':{mode:{k:{'endpoint_delta_gain':projection((results['B',mode][0]-results['A',mode][0])[m],delta[m]),'endpoint_delta_error_l2':norm((results['B',mode][0]-results['A',mode][0]-delta)[m]),'velocity_delta_error_l2':norm((results['B',mode][1]-results['A',mode][1]+delta)[m]),'endpoint_delta_norm':norm((results['B',mode][0]-results['A',mode][0])[m])} for k,m in masks.items()} for mode in ('positive','guided')}})
                        print(f'[Shape Velocity Audit] {st} t={t:.6f} completed',flush=True)
                    save_file({k:v.contiguous().clone() for k,v in trace.items()},str(dest/'flow_tensors.safetensors'))
                    return ret
                with override_instance(sampler,'sample',probe):return old_sample(cond,flow_model,coords_,*aa,**kw)
            with override_instance(pipeline,'sample_shape_slat',sample):result=super().process(pipeline,coords,*args,**kwargs)
            slat=result[0]; sc=cpu(slat.coords);fz=cpu(slat.feats).float();ii,jj=align(sc,c)
            if len(ii)!=len(c) or len(sc)!=len(c) or not torch.equal(ii,torch.arange(len(c))):raise ValueError('Final output support mismatch')
            fz=fz[jj];sv=load_file(str(dest/'F/tensors.safetensors'))['feats'];meta['native_replay_check']={'max_abs_vs_sampler_denormalized':float((fz-sv).abs().max()),'reference_F_l2':None if fref is None else norm(fz-fref),'reference_F_max_abs':None if fref is None else float((fz-fref).abs().max())}
            if not torch.allclose(fz,sv,rtol=1e-5,atol=1e-5):raise ValueError('Final pipeline normalization differs from saved diagnostic F')
            meta['variants']=list(saved);(dest/'velocity_report.json').write_text(json.dumps(meta,indent=2,allow_nan=False)+'\n');(dest/'selection.json').write_text(json.dumps(selection,indent=2)+'\n')
            if root.exists():raise FileExistsError(root)
            dest.rename(root)
        print(f'[Shape Velocity Audit] saved {root}',flush=True);return result
