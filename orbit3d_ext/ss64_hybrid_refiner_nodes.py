"""Experimental Hybrid A integration for OrbitTo3D resolution_test.
No modifications to existing Sparse or Shape nodes or Pixal denoisers.
"""
from pathlib import Path
import json
import math
import re
import torch
import folder_paths
import comfy.model_management as mm
from ..orbit_nodes import Orbit3DSparseGenerator
from .experimental_ss64_t5_nodes import Orbit3DSS64SurfaceAll
from ..trellis2.pipelines.ss64_t5_capture import request_capture
from .refiner_runtime import core, memory

CATEGORY='Orbit to 3D/Experimental/Refiner'

def interrupt():
    mm.throw_exception_if_processing_interrupted()

def assert_sparse_released(pipeline,phase="before_refiner"):
    core.REQ(not pipeline.keep_models_loaded,'Set keep_models_loaded=False for Refiner integration')
    core.REQ(bool(pipeline.low_vram),'Set low_vram=True for OOM-controlled Refiner integration')
    resident=[k for k in ('sparse_structure_flow_model','sparse_structure_decoder') if pipeline.models.get(k) is not None]
    if getattr(pipeline,'pixal3d_mv_image_cond_ss',None) is not None:resident.append('pixal3d_mv_image_cond_ss')
    core.REQ(not resident,'Sparse models still resident; refusing overlapping Refiner load: '+str(resident))
    memory.log('Sparse','RELEASE_CHECK_PASS',phase=phase,resident_pipeline_models=[k for k,v in pipeline.models.items() if v is not None])


def capture_sparse(pipeline,call,capture_condition):
    # Instrument the exact existing calls, without changing their math or adding
    # a second load. Restore every temporary method override on every exit.
    assert_sparse_released(pipeline,phase="before_capture")
    saved={}
    names={'load_pixal3d_mv_image_cond_ss':'Sparse DINO load','unload_pixal3d_mv_image_cond_ss':'Sparse DINO unload',
           'load_sparse_structure_model':'Sparse flow/decoder load','sample_sparse_structure':'Sparse generation',
           'unload_sparse_structure_model':'Sparse flow/decoder unload'}
    def install(name,replacement):
        saved[name]=(name in vars(pipeline),vars(pipeline).get(name));setattr(pipeline,name,replacement)
    def wrap(fn,label):
        def run(*args,**kwargs):
            with memory.stage(label):return fn(*args,**kwargs)
        return run
    try:
        install('get_proj_cond_ss_mv',wrap(capture_condition,'Sparse conditioning'))
        for name,label in names.items():install(name,wrap(getattr(pipeline,name),label))
        with memory.stage('Sparse Capture'):result=call()
    except BaseException as exc:
        memory.clear_failure_frames(exc)
        # Stock Sparse unloads on its normal path, but not on every error.
        # Only release the two model groups owned by this invocation.
        pending=[]
        if getattr(pipeline,'pixal3d_mv_image_cond_ss',None) is not None:pending.append('unload_pixal3d_mv_image_cond_ss')
        if any(pipeline.models.get(k) is not None for k in ('sparse_structure_flow_model','sparse_structure_decoder')):pending.append('unload_sparse_structure_model')
        for name in pending:
            try:getattr(pipeline,name)()
            except BaseException as cleanup_exc:memory.log('Sparse failure cleanup','ERROR',error=str(cleanup_exc))
        memory.cleanup();memory.log('Sparse failure cleanup','END');raise
    finally:
        for name,(had,previous) in reversed(list(saved.items())):
            if had:setattr(pipeline,name,previous)
            else:delattr(pipeline,name)
    assert_sparse_released(pipeline,phase="after_capture")
    return result

class Orbit3DSS64RefinerCapture(Orbit3DSS64SurfaceAll):
    CATEGORY=CATEGORY
    RETURN_TYPES=('COORDS','INT','TRELLIS2PIPELINE','ORBIT3D_SS64_REFINER_INPUT','COORDS')
    RETURN_NAMES=('coords','sparse_structure_resolution','pipeline','refiner_input','raw_coords')
    OUTPUT_NODE=False
    @classmethod
    def INPUT_TYPES(cls):
        schema=super().INPUT_TYPES();required=dict(schema['required']);optional=dict(schema['optional'])
        required.pop('occupancy_threshold');required.pop('checkpoint_path');required['pixal3d_mv_views']=optional.pop('pixal3d_mv_views')
        return {'required':required,'optional':optional}

    def process(self,pipeline,seed,sparse_structure_resolution=64,pixal3d_mv_views=None,**kwargs):
        views=pixal3d_mv_views;core.cameras(views);core.REQ(int(sparse_structure_resolution)==64,'Native SS64 only')
        core.REQ(not pipeline.keep_models_loaded,'Set keep_models_loaded=False for Refiner integration')
        core.REQ(views.get('ss_geometry') is not None,'MoGe geometry missing from MultiView Config')
        core.REQ('ss_flow_img_dit_1_3B_64_bf16_mv' in str(pipeline._pretrained_args['models']['sparse_structure_flow_model']),'Wrong Sparse flow checkpoint')
        core.REQ(kwargs.get('ss_visibility_mode','anchored_soft_occlusion')=='anchored_soft_occlusion','Refiner trained with anchored_soft_occlusion')
        for k,v in {'ss_occlusion_floor':.35,'ss_occlusion_margin_voxels':1.5,'ss_occlusion_tau_voxels':1.5,'ss_anchor_band_voxels':1.5,'ss_anchored_floor':.5}.items():
            core.REQ(abs(float(kwargs.get(k,v))-v)<1e-6,'Conditioning contract mismatch: '+k)
        original=pipeline.get_proj_cond_ss_mv;captured={}
        def capture_condition(*args,**kw):
            core.REQ(not captured,'SS conditioning unexpectedly called more than once')
            extractor=kw.get('image_cond_model')
            core.REQ(extractor is not None and extractor.grid_resolution==16 and extractor.image_size==512 and extractor.multiview_fusion=='weighted_average','Wrong conditioning extractor contract')
            result=original(*args,**kw)
            c={k:result['cond'][k].detach().to('cpu').contiguous().clone() for k in ('proj','global')};core.validate_condition(c)
            for k in c:
                neg=result['neg_cond'][k];core.REQ(neg.shape==c[k].shape and int(torch.count_nonzero(neg))==0,'Unexpected negative conditioning')
            core.REQ(not any(t.is_cuda for t in extractor.parameters()) and not any(t.is_cuda for t in extractor.buffers()),'DINO still on CUDA after low_vram SS conditioning')
            captured.update(c);return result
        # Per-instance temporary method override; removed even if generation fails.
        # Existing ContextVar hook supplies native logits and SurfaceAll occupancy.
        with request_capture(-5.0,surface_all=True) as record:
            result=capture_sparse(pipeline,lambda:Orbit3DSparseGenerator.process(self,pipeline=pipeline,seed=seed,sparse_structure_resolution=64,
                fill_holes=False,hole_iterations=1,hole_fill_algorithm='flood_fill',keep_only_shell=False,
                pixal3d_mv_views=views,**kwargs),capture_condition)
        raw,res,pipeline_out=result;core.REQ('base_coords' in record and len(captured)==2,'Capture hook missing')
        core.REQ(int(res)==64 and torch.equal(raw.detach().cpu().int(),record['base_coords']),'RAW coords changed after capture')
        final=record['surface_all_coords'];logits=record['logits'].float().contiguous();core.input_from_logits(logits,final)
        packet={'views':views,'pipeline':pipeline_out,'coords':final,'logits':logits,'cond':captured,'seed':int(seed)}
        print('[Orbit Refiner] captured exact SS conditioning and logits; T5SA tokens',len(final),flush=True)
        return final,64,pipeline_out,packet,record['base_coords']

class Orbit3DSS64MGEEvidence:
    CATEGORY=CATEGORY;FUNCTION='process';RETURN_TYPES=('ORBIT3D_MGE64_REFINER',);RETURN_NAMES=('mge_evidence',)
    @classmethod
    def INPUT_TYPES(cls):
        return {'required':{'pixal3d_mv_views':('PIXAL3D_MV_VIEWS',),'scratch_root':('STRING',{'default':'','tooltip':'Temporary disk-backed Z and validity. Empty uses ComfyUI temp; files removed on completion.'})}}
    def process(self,pixal3d_mv_views,scratch_root=''):
        root=Path(scratch_root.strip()).expanduser() if scratch_root.strip() else Path(folder_paths.get_temp_directory())/'orbit3d_refiner_mge'
        try:
            with memory.stage('MGE Evidence CPU'):ev=core.evidence(pixal3d_mv_views,root,interrupt)
        except BaseException as exc:
            memory.clear_failure_frames(exc);memory.cleanup(torch.device('cpu'));memory.log('MGE failure cleanup','END');raise
        return ({'views':pixal3d_mv_views,'evidence':ev},)

class Orbit3DSS64HybridRefiner:
    CATEGORY=CATEGORY;FUNCTION='process'
    RETURN_TYPES=('COORDS','INT','TRELLIS2PIPELINE','INT','INT','STRING')
    RETURN_NAMES=('coords','sparse_structure_resolution','pipeline','added_tokens','removed_tokens','report')
    @classmethod
    def INPUT_TYPES(cls):
        return {'required':{'refiner_input':('ORBIT3D_SS64_REFINER_INPUT',),'mge_evidence':('ORBIT3D_MGE64_REFINER',),
            'summary_path':('STRING',{'default':core.DEFAULT_SUMMARY}),
            'train_objects':('INT',{'default':1075,'min':1,'max':1000000}),
            'profile':(list(core.PROFILES),{'default':'high_precision_joint'})}}
    @classmethod
    def IS_CHANGED(cls,summary_path,train_objects,profile,**kwargs):
        p=Path(summary_path).expanduser();op,refs=core.resolve_summary(p,int(train_objects),profile)
        return core.sha(p)+':'+':'.join(str(Path(r['path']).stat().st_mtime_ns)+':'+str(Path(r['path']).stat().st_size) for r in refs)
    def process(self,refiner_input,mge_evidence,summary_path,train_objects,profile):
        p=refiner_input;e=mge_evidence;core.REQ(p['views'] is e['views'],'Sparse and MGE must use the same MultiView Config output')
        op,refs=core.resolve_summary(summary_path,int(train_objects),profile);interrupt();assert_sparse_released(p['pipeline'])
        coords,ad,rm=core.refine(p['logits'],p['cond'],e['evidence'],op,refs,mm.get_torch_device(),p['coords'],interrupt=interrupt)
        interrupt();report=json.dumps(dict(n=int(train_objects),profile=profile,seed=p['seed'],baseline_tokens=len(p['coords']),added=ad,removed=rm,tokens=len(coords),operating_point=op,checkpoint_refs=refs),ensure_ascii=False)
        print('[Orbit Refiner] '+report,flush=True)
        return coords,64,p['pipeline'],ad,rm,report

def direct_refs(add_checkpoint,remove_checkpoint):
    refs=[];steps=[]
    for value in (add_checkpoint,remove_checkpoint):
        p=Path(value).expanduser().resolve();m=re.fullmatch(r'checkpoint_(\d+)\.pt',p.name)
        core.REQ(p.is_file() and m is not None,'Expected existing checkpoint_<step>.pt: '+str(p))
        st=p.stat();digest=core.sha(p);st2=p.stat()
        core.REQ((st.st_size,st.st_mtime_ns,st.st_ino)==(st2.st_size,st2.st_mtime_ns,st2.st_ino),'Checkpoint changed during hash: '+str(p))
        refs.append(dict(path=str(p),bytes=st.st_size,sha256=digest));steps.append(int(m.group(1)))
    return dict(add_model='V3',remove_model='V4',add_step=steps[0],remove_step=steps[1],add_threshold=4.,remove_threshold=4.),refs

class Orbit3DLoadSS64HybridRefiner:
    CATEGORY=CATEGORY;FUNCTION='describe';RETURN_TYPES=('ORBIT3D_SS64_REFINER_MODEL',);RETURN_NAMES=('refiner_model',)
    @classmethod
    def INPUT_TYPES(cls):
        return {'required':{'summary_path':('STRING',{'default':core.DEFAULT_SUMMARY}),
            'train_objects':('INT',{'default':1075,'min':1,'max':1000000}),
            'profile':(list(core.PROFILES),{'default':'high_precision_joint'}),
            'add_checkpoint':('STRING',{'default':'','tooltip':'Optional V3 path. Both direct paths must be supplied together; summary ignored.'}),
            'remove_checkpoint':('STRING',{'default':'','tooltip':'Optional V4 path. Direct mode requires explicit thresholds in Apply.'})}}
    @classmethod
    def IS_CHANGED(cls,summary_path,train_objects,profile,add_checkpoint='',remove_checkpoint='',**kwargs):
        a=add_checkpoint.strip();b=remove_checkpoint.strip();core.REQ(bool(a)==bool(b),'Provide both direct paths or neither')
        if a:
            # Reading the bytes for SHA is not loading/deserializing weights.
            return ':'.join(core.sha(Path(x).expanduser()) for x in (a,b))
        p=Path(summary_path).expanduser();op,refs=core.resolve_summary(p,int(train_objects),profile)
        return core.sha(p)+':'+':'.join(str(Path(r['path']).stat().st_mtime_ns)+':'+str(Path(r['path']).stat().st_size) for r in refs)
    def describe(self,summary_path,train_objects,profile,add_checkpoint='',remove_checkpoint=''):
        a=add_checkpoint.strip();b=remove_checkpoint.strip();core.REQ(bool(a)==bool(b),'Provide both direct paths or neither')
        if a:op,refs=direct_refs(a,b);source='direct';n=None
        else:op,refs=core.resolve_summary(summary_path,int(train_objects),profile);source='summary';n=int(train_objects)
        # Descriptor only: plain JSON-compatible metadata, never tensors or nn.Module.
        packet=dict(source=source,n=n,profile=profile if source=='summary' else 'custom',operating_point=op,checkpoint_refs=refs)
        memory.log('Refiner descriptor','READY_NO_WEIGHTS',source=source,n=n,profile=packet['profile'])
        return (packet,)

class Orbit3DSS64HybridApply:
    CATEGORY=CATEGORY;FUNCTION='process'
    RETURN_TYPES=Orbit3DSS64HybridRefiner.RETURN_TYPES;RETURN_NAMES=Orbit3DSS64HybridRefiner.RETURN_NAMES
    @classmethod
    def INPUT_TYPES(cls):
        return {'required':{'refiner_model':('ORBIT3D_SS64_REFINER_MODEL',),'refiner_input':('ORBIT3D_SS64_REFINER_INPUT',),'mge_evidence':('ORBIT3D_MGE64_REFINER',),
            'override_thresholds':('BOOLEAN',{'default':False,'tooltip':'False = exact profile thresholds. Direct checkpoints require True.'}),
            'add_threshold':('FLOAT',{'default':4.,'min':-100.,'max':100.,'step':.1}),
            'remove_threshold':('FLOAT',{'default':4.,'min':-100.,'max':100.,'step':.1}),
            'min_free_vram_mib':('INT',{'default':0,'min':0,'max':100000,'step':256,'tooltip':'Optional manual floor on device free memory before each head. 0 disables. Not a guarantee against OOM.'})}}
    def process(self,refiner_model,refiner_input,mge_evidence,override_thresholds,add_threshold,remove_threshold,min_free_vram_mib):
        p=refiner_input;e=mge_evidence;m=refiner_model;core.REQ(p['views'] is e['views'],'Sparse and MGE must use the same MultiView Config output')
        op=dict(m['operating_point']);refs=m['checkpoint_refs'];core.REQ(m['source']!='direct' or override_thresholds,'Direct mode requires explicit override_thresholds=True')
        if override_thresholds:
            core.REQ(math.isfinite(add_threshold) and math.isfinite(remove_threshold),'Invalid thresholds');op.update(add_threshold=float(add_threshold),remove_threshold=float(remove_threshold))
        interrupt();assert_sparse_released(p['pipeline'])
        coords,ad,rm=core.refine(p['logits'],p['cond'],e['evidence'],op,refs,mm.get_torch_device(),p['coords'],interrupt=interrupt,min_free_mib=int(min_free_vram_mib))
        interrupt();report=json.dumps(dict(n=m['n'],profile=m['profile'],source=m['source'],override_thresholds=bool(override_thresholds),seed=p['seed'],baseline_tokens=len(p['coords']),added=ad,removed=rm,tokens=len(coords),operating_point=op,checkpoint_refs=refs),ensure_ascii=False)
        print('[Orbit Refiner] '+report,flush=True)
        return coords,64,p['pipeline'],ad,rm,report

NODE_CLASS_MAPPINGS={'Orbit3DSS64RefinerCapture':Orbit3DSS64RefinerCapture,'Orbit3DSS64MGEEvidence':Orbit3DSS64MGEEvidence,'Orbit3DSS64HybridRefiner':Orbit3DSS64HybridRefiner,'Orbit3DLoadSS64HybridRefiner':Orbit3DLoadSS64HybridRefiner,'Orbit3DSS64HybridApply':Orbit3DSS64HybridApply}
NODE_DISPLAY_NAME_MAPPINGS={'Orbit3DSS64RefinerCapture':'Orbit3D - Sparse SS64 + Refiner Capture [Experimental]','Orbit3DSS64MGEEvidence':'Orbit3D - MGE64 V2/V3/V4 Evidence [Experimental]','Orbit3DSS64HybridRefiner':'Orbit3D - SS64 Hybrid A Refiner [Legacy v1]','Orbit3DLoadSS64HybridRefiner':'Orbit3D - Load SS64 Hybrid Refiner [Experimental]','Orbit3DSS64HybridApply':'Orbit3D - SS64 Hybrid A Refiner [Experimental]'}
