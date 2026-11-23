"""SS64 Shape512 diagnostic: exclude receiver-exclusive K/V in every self-attention.
Keep all original coordinates, queries, noise and per-token conditioning. Both
receivers use T projected features on shared keys. No persistent model edits.
Requires the previously installed orbit_cross_conditioning_nodes.py.
"""
from contextlib import ExitStack
from pathlib import Path
import json, tempfile
import torch
from safetensors.torch import load_file, save_file
from .orbit_cross_conditioning_nodes import (ROOT, read_audit, match_inputs, swap_features,
    stats, metrics, aligned_output, checkpoint, CORE)
from .orbit_shape_input_audit_nodes import cpu, packed, align, override_instance
from . import experimental_resolution_nodes as er
from ..trellis2.modules.sparse import SparseTensor, VarLenTensor
from ..trellis2.modules.sparse.attention.full_attn import sparse_scaled_dot_product_attention as native_attention

FORMAT='orbit3d_common_kv_audit_v1'

def sorted_common(c, ii):
    return ii[torch.argsort(packed(c[ii]))]

def read_control(path, c):
    d=load_file(str(path/'tensors.safetensors'), device='cpu')
    i,j=align(d['coords'],c)
    if len(i)!=len(c) or len(d['coords'])!=len(c) or d['feats'].shape!=(len(c),32):
        raise ValueError(f'Control support mismatch: {path}')
    return d['feats'][j].contiguous()

def split_attention(qkv, common, exclusive):
    """After native QKV projection, RMSNorm and RoPE. Only K/V subset changes.
    Common Q use the identical packed kernel and sorted shared row order in G/T.
    Exclusive Q use the native Q + dense KV path, and are retained in output.
    """
    f=qkv.feats
    if f.ndim!=4 or f.shape[1]!=3 or len(f)!=len(common)+len(exclusive):
        raise ValueError(f'Unexpected packed QKV shape: {f.shape}')
    sc=f.index_select(0,common).contiguous()
    cq=VarLenTensor(feats=sc,layout=[slice(0,len(common))])
    h_common=native_attention(cq).feats
    out=torch.empty((len(f),f.shape[2],f.shape[3]),device=f.device,dtype=h_common.dtype)
    out.index_copy_(0,common,h_common)
    if len(exclusive):
        eq=VarLenTensor(feats=f.index_select(0,exclusive)[:,0].contiguous(),layout=[slice(0,len(exclusive))])
        kv=sc[:,1:].unsqueeze(0).contiguous()
        h_ex=native_attention(eq,kv).feats
        out.index_copy_(0,exclusive,h_ex)
    return qkv.replace(out)

def native_qkv(m,x):
    qkv=m._fused_pre(m._linear(m.to_qkv,x),num_fused=3)
    if m.qk_rms_norm or m.use_rope:
        q,k,v=qkv.unbind(dim=-3)
        if m.qk_rms_norm:q,k=m.q_rms_norm(q),m.k_rms_norm(k)
        if m.use_rope:q,k=m.rope(q,k)
        qkv=qkv.replace(torch.stack([q.feats,k.feats,v.feats],dim=1))
    return qkv

def finish(m,h):return m._linear(m.to_out,m._reshape_chs(h,(-1,)))

def trace_selection(c,common):
    # Fixed identical keys in both receivers: 128 evenly spaced sorted common keys + core.
    core=(c[common,None,1:].long()==CORE[None]).all(-1).any(-1)
    if int(core.sum())!=4:raise ValueError('Missing historical core')
    sel=torch.unique(torch.cat([torch.linspace(0,len(common)-1,128).round().long(),torch.where(core)[0]]),sorted=True)
    return common[sel]

class Orbit3DSS64CommonKVAudit:
    CATEGORY='Orbit to 3D/Experimental'; FUNCTION='process'; OUTPUT_NODE=True
    RETURN_TYPES=('SHAPE_SLAT','INT','TRELLIS2PIPELINE','INT','STRING')
    RETURN_NAMES=('shape_slat','decode_resolution','pipeline','num_tokens','audit_path')
    @classmethod
    def INPUT_TYPES(cls):
        return {'required':{'pipeline':('TRELLIS2PIPELINE',),'receiver':(['G','T'],{'default':'G'}),
            'g_audit':('STRING',{'default':str(ROOT/'shape_input_audit/G_native'),'multiline':False}),
            't_audit':('STRING',{'default':str(ROOT/'shape_input_audit/T_matched_v2'),'multiline':False}),
            'cross_root':('STRING',{'default':str(ROOT/'cross_conditioning_audit'),'multiline':False}),
            'output_root':('STRING',{'default':str(ROOT/'common_kv_audit'),'multiline':False})}}
    @torch.no_grad()
    def process(self,pipeline,receiver,g_audit,t_audit,cross_root,output_root):
        er._require_pixal3d_mv(pipeline)
        if receiver not in ('G','T'):raise ValueError(receiver)
        g,t=read_audit(g_audit),read_audit(t_audit);gi,ti=match_inputs(g,t)
        if receiver=='G':own,other,ii,jj=g,t,gi,ti
        else:own,other,ii,jj=t,g,ti,gi
        _,meta,A=own;_,_,B=other;s=meta['settings'];c=A['coords'];n=len(c)
        proj,exmask=swap_features(A['proj'],B['proj'],ii,jj) if receiver=='G' else (A['proj'].clone(),~torch.isin(torch.arange(n),ii))
        common=sorted_common(c,ii);exclusive=torch.where(exmask)[0];trace_rows=trace_selection(c,common)
        if len(common)!=4209 or len(exclusive)+len(common)!=n:raise ValueError('Bad common partition')
        cr=Path(cross_root).expanduser().resolve();rp=cr/receiver
        previous=json.loads((rp/'report.json').read_text())
        if previous['settings']!=s or previous['camera_sha256']!=meta['camera_sha256'] or not previous['control_vs_historical']['all']['exact']:
            raise ValueError('Prior replay control not compatible/exact')
        if not all(previous['checks'].values()):raise ValueError('Prior conditioning checks failed')
        ref=rp/('crossed' if receiver=='G' else 'control');control=read_control(ref,c)
        root=Path(output_root).expanduser().resolve()/receiver
        if root.exists():raise FileExistsError(f'Already exists: {root}')
        root.parent.mkdir(parents=True,exist_ok=True)
        params={'steps':int(s['shape_steps']),'guidance_strength':s['shape_guidance_strength'],'guidance_rescale':s['shape_guidance_rescale'],'guidance_interval':[s['shape_guidance_interval_start'],s['shape_guidance_interval_end']],'rescale_t':s['shape_rescale_t']}
        sampler_type=getattr(er._trellis.samplers,f'Flow{pipeline.GetSamplerName(s["shape_sampler"])}GuidanceIntervalSampler')
        saved_sampler=pipeline.shape_slat_sampler
        pipeline.unload_shape_slat_flow_model_1024();pipeline.load_shape_slat_flow_model_512()
        model=pipeline.models['shape_slat_flow_model_512'];dev=pipeline.device
        records=[];trace={'trace_coords':c[trace_rows].clone(),'common_coords':c[common].clone()};first={};block_counts=[]
        try:
            if model.in_channels!=32 or model.image_attn_mode!='proj':raise ValueError('Expected projected 32-channel Shape Flow')
            blocks=list(model.blocks)
            if not blocks:raise ValueError('No transformer blocks')
            for block in blocks:
                m=block.self_attn
                if m._type!='self' or m.attn_mode!='full' or not all(hasattr(m,k) for k in ('_linear','_fused_pre','_reshape_chs','to_qkv','to_out')):
                    raise ValueError('Unexpected self-attention implementation')
            ci=common.to(dev);ei=exclusive.to(dev);si=trace_rows.to(dev);cd=c.to(dev)
            coords=cd;pos={'global':A['global'].clone().to(dev),'proj':SparseTensor(coords=coords,feats=proj.clone().to(dev))};neg={'global':A['neg_global'].clone().to(dev),'proj':SparseTensor(coords=coords,feats=A['neg_proj'].clone().to(dev))}
            cond={'cond':pos,'neg_cond':neg};sampler=sampler_type(**pipeline._pretrained_args['shape_slat_sampler']['args']);pipeline.shape_slat_sampler=sampler;old_sample=sampler.sample;old_model=model.forward
            calls=[];block_counts=[0]*len(blocks);state={'call':-1};pending={}
            def getrows(x):return cpu(x.feats.index_select(0,si))
            def wrapped_model(x,t,*args,**kw):
                if not torch.equal(cpu(x.coords),c):raise ValueError('Flow input coordinate order changed')
                index=len(records);state['call']=index
                context=args[0] if args else kw.get('cond')
                if not isinstance(context,dict) or 'proj' not in context:raise ValueError('Unexpected Flow conditioning')
                # Positive/negative classification from actual conditioning at sampled rows.
                actual=getrows(context['proj']);p=proj[trace_rows];q=A['neg_proj'][trace_rows]
                branch='positive' if torch.equal(actual,p) else 'negative' if torch.equal(actual,q) else 'unknown'
                if branch=='unknown':raise ValueError('Unexpected conditioning values in Flow call')
                tx=cpu(t).float().flatten().tolist()
                records.append({'call':index,'t_model':tx,'branch':branch})
                trace[f'call_{index:03d}_x']=getrows(x)
                if index<2:trace[f'call_{index:03d}_x_common']=cpu(x.feats.index_select(0,ci))
                y=old_model(x,t,*args,**kw)
                if not torch.equal(cpu(y.coords),c):raise ValueError('Flow output coordinate order changed')
                trace[f'call_{index:03d}_v']=getrows(y)
                if index<2:trace[f'call_{index:03d}_v_common']=cpu(y.feats.index_select(0,ci))
                # Read-only estimate of CFG-rescale coupling. Use the observed raw
                # model pair and actual x_t, not a hypothetical target velocity.
                if branch=='positive':
                    pending.clear();pending.update({'t':tx,'x':cpu(x.feats),'v':cpu(y.feats),'call':index})
                elif pending and pending['t']==tx:
                    xx=cpu(x.feats)
                    if not torch.equal(xx,pending['x']):raise RuntimeError('CFG positive/negative inputs differ')
                    pv=pending['v'].double();nv=cpu(y.feats).double();strength=float(s['shape_guidance_strength']);sigma=float(sampler.sigma_min);t0=tx[0]/1000.
                    sig=sigma+(1-sigma)*t0;x0=(1-sigma)*xx.double();zpos=x0-sig*pv;zcfg=x0-sig*(strength*pv+(1-strength)*nv)
                    def ratio(a,b):
                        den=float(b.std(unbiased=False));return float(a.std(unbiased=False))/den if den>0 else None
                    records[-1]['cfg_rescale_ratio_estimate']={'positive_call':pending['call'],'all_tokens':ratio(zpos,zcfg),'common_only':ratio(zpos[common],zcfg[common])}
                    pending.clear()
                return y
            def make_attn(m,bidx):
                original=m.forward
                def forward(x,context=None):
                    if context is not None:raise ValueError('Expected self-attention without external context')
                    if len(x.feats)!=n:raise ValueError('Attention changed support length')
                    if block_counts[bidx]==0 and not torch.equal(cpu(x.coords),c):raise ValueError('Attention changed support order')
                    block_counts[bidx]+=1
                    qkv=native_qkv(m,x)
                    if bidx==0 and state['call']==0:
                        # Direct numerical check that copied QKV path equals native module.
                        full=finish(m,native_attention(qkv));native=original(x)
                        first.update(metrics(cpu(full.feats),cpu(native.feats)))
                        if not first['exact']:
                            raise RuntimeError(f'Native all-KV reconstruction not exact: {first}')
                        trace['first_attn_input']=getrows(x)
                        trace['first_attn_native']=getrows(native)
                        trace['first_qkv_common_sample']=cpu(qkv.feats.index_select(0,si))
                        del full,native
                    h=finish(m,split_attention(qkv,ci,ei))
                    if not torch.equal(h.coords,x.coords):raise ValueError('Masked attention changed output coords')
                    if bidx==0 and state['call']==0:trace['first_attn_masked']=getrows(h)
                    if state['call']==0:trace[f'block_{bidx:02d}_masked_attn']=getrows(h)
                    return h
                return forward
            def inject(flow,noise,*aa,**kw):
                if calls:raise RuntimeError('Repeated sampler invocation')
                if not torch.equal(cpu(noise.coords),c) or noise.feats.dtype!=A['noise'].dtype or noise.feats.shape!=A['noise'].shape:raise ValueError('Noise shape/dtype/order mismatch')
                for key,expected,glob in [('cond',proj,A['global']),('neg_cond',A['neg_proj'],A['neg_global'])]:
                    d=kw[key]
                    if not torch.equal(cpu(d['proj'].coords),c) or not torch.equal(cpu(d['proj'].feats),expected) or not torch.equal(cpu(d['global']),glob):raise ValueError('Sampler conditioning mismatch')
                noise=noise.replace(A['noise'].clone().to(noise.feats.device));noise.clear_spatial_cache()
                if not torch.equal(cpu(noise.feats),A['noise']):raise ValueError('Noise mismatch')
                calls.append(True)
                return old_sample(flow,noise,*aa,**kw)
            print(f'[Common KV] {receiver}: {n} queries, {len(common)} common K/V; {len(exclusive)} exclusive queries retained; shared conditioning T',flush=True)
            devices=[torch.device(dev).index or 0] if torch.device(dev).type=='cuda' else []
            with ExitStack() as stack:
                stack.enter_context(torch.random.fork_rng(devices=devices));stack.enter_context(er._trellis._orbit3d_seed_scope('fixed',int(s['shape_seed'])));stack.enter_context(er._temporary_rope_coordinate_scale(model,1.0))
                stack.enter_context(override_instance(sampler,'sample',inject));stack.enter_context(override_instance(model,'forward',wrapped_model))
                for bidx,block in enumerate(blocks):stack.enter_context(override_instance(block.self_attn,'forward',make_attn(block.self_attn,bidx)))
                out=pipeline.sample_shape_slat(cond,model,coords,params,verbose=bool(s['verbose']),dino_lock=s['dino_lock'],dino_substeps=s['dino_substeps'],dino_foundation_cap=s['dino_foundation_cap'])
            if len(calls)!=1 or not records or not first.get('exact') or any(x!=len(records) for x in block_counts):raise RuntimeError(f'Incomplete intervention: calls {len(records)}, blocks {block_counts}')
            sc,z,za=aligned_output(out,c)
        finally:
            pipeline.shape_slat_sampler=saved_sampler
            if not pipeline.keep_models_loaded:pipeline.unload_shape_slat_flow_model_512()
        trace['final_common']=za[common].clone();trace['control_common']=control[common].clone();trace['noise_common']=A['noise'][common].clone();trace['proj_common']=proj[common].clone()
        report={'format':FORMAT,'receiver':receiver,'support':n,'shared_keys':len(common),'exclusive_queries':len(exclusive),'settings':s,'camera_sha256':meta['camera_sha256'],'control_path':str(ref),'control_from_prior_exact_replay':True,'conditioning_common':'T','model_calls':records,'block_call_counts':block_counts,'first_block_native_qkv_replay':first,'masked_vs_control':stats(za,control,c),'trace_count':len(trace_rows),'notes':'All original queries and coordinates retained. Every full self-attention uses shared K/V only (both CFG branches); native sampler/CFG rescale unchanged. First-block full reconstruction checked against native forward on same input. No new image extraction. Trace model outputs are raw velocities before CFG.'}
        with tempfile.TemporaryDirectory(prefix='.common_kv_',dir=root.parent) as td:
            p=Path(td)/'result';p.mkdir();checkpoint(p/'masked',sc,z)
            save_file({k:v.contiguous().clone() for k,v in trace.items()},str(p/'trace.safetensors'))
            (p/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
            if root.exists():raise FileExistsError(root)
            p.rename(root)
        print('[Common KV] saved',root,'masked vs control',report['masked_vs_control']['all'],flush=True)
        return out,1024,pipeline,n,str(root)
