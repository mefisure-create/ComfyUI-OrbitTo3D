"""Native MESHWITHVOXEL -> FDG1024 parents. No decoder or repair here."""
from pathlib import Path
import json
import tempfile
import numpy as np

def parents(x):
    if x.ndim!=2 or x.shape[1]!=3 or not len(x) or x.dtype.kind not in 'iu':
        raise ValueError('Expected nonempty integer FDG1024 [N,3]')
    mask=np.zeros(64**3,dtype=bool)
    for start in range(0,len(x),262144):
        chunk=x[start:start+262144]
        if chunk.min()<0 or chunk.max()>=1024:
            raise ValueError('FDG coordinate outside [0,1024)')
        i,j,k=(chunk.astype(np.int32)//16).T
        mask[(i*64+j)*64+k]=True
    q=np.flatnonzero(mask)
    return np.column_stack((q*0,q//4096,q//64%64,q%64)).astype(np.int32)

class Orbit3DPixalMeshToPGT64:
    CATEGORY='Orbit to 3D/Pixal3D'
    FUNCTION='build'
    RETURN_TYPES=('COORDS','INT','TRELLIS2PIPELINE','STRING')
    RETURN_NAMES=('coords','sparse_structure_resolution','pipeline','report')
    @classmethod
    def INPUT_TYPES(cls):
        return {'required':{'mesh':('MESHWITHVOXEL',),'pipeline':('TRELLIS2PIPELINE',)},
                'optional':{'after_export':('STRING',{'forceInput':True})}}

    def build(self,mesh,pipeline,after_export=''):
        import torch
        import comfy.model_management as mm
        from o_voxel.convert import mesh_to_flexible_dual_grid
        mm.throw_exception_if_processing_interrupted()
        with torch.inference_mode():
            v,f=mesh.vertices,mesh.faces
            if not (v.ndim==f.ndim==2 and v.shape[1]==f.shape[1]==3 and len(v) and len(f)
                    and v.is_floating_point() and f.dtype in (torch.int32,torch.int64)):
                raise ValueError('Expected nonempty native triangle mesh with integer face indices')
            v=v.detach().to(device='cpu',dtype=torch.float32,copy=True).contiguous()
            f=f.detach().to(device='cpu',copy=True).contiguous()
            if int(f.min())<0 or int(f.max())>=len(v):
                raise ValueError('Invalid mesh indices')
            f=f.int()
            lo=v.amin(dim=0).tolist()
            hi=v.amax(dim=0).tolist()
            if not all(-.5<a<b<.5 for a,b in zip(lo,hi)):
                raise ValueError(f'Expected native mesh inside (-.5,.5), got {lo}, {hi}. No recentering or scaling performed.')
            print('[MeshToPGT64] CPU FDG1024, triangles',len(f),flush=True)
            xyz,dual,flags=mesh_to_flexible_dual_grid(v,f,grid_size=1024,
                aabb=[[-.5]*3,[.5]*3],face_weight=1.,boundary_weight=.2,regularization_weight=.01)
            del dual,flags
            out=parents(xyz.detach().cpu().numpy())
            info=dict(input_path=str(after_export),vertices=len(v),faces=len(f),bbox=[lo,hi],
                      fdg1024=len(xyz),output_tokens=len(out),source='native_mesh_fdg1024')
            del xyz,v,f
            mm.throw_exception_if_processing_interrupted()
            import folder_paths
            base = Path(folder_paths.get_output_directory()) / 'orbit3d' / 'pseudo_gt64'
            base.mkdir(exist_ok=True,parents=True)
            dst=Path(tempfile.mkdtemp(prefix='mesh_',dir=base))/'support.npz'
            info['support']=str(dst)
            report=json.dumps(info,indent=2)
            np.savez_compressed(dst,mesh_fdg1024=out,report=report)
            print('[MeshToPGT64]',report,flush=True)
            return torch.from_numpy(out).to(pipeline.device),64,pipeline,report
