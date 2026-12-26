# Inference subset of orbit_ss64_refiner_hd_transfer_v1.py; selected definitions copied verbatim.
import numpy as np
from . import v1
REQ=v1.req

def make_v2(acc,sa,counts,dist,norm,view_count):
    # Exact finalization from V2, with actual sector/view counts.
    prefix=v1.features(acc,view_count);u=acc[6];mean=v1.divide(dist[0],u);std=np.sqrt(np.maximum(v1.divide(dist[1],u)-mean*mean,0));avg=np.stack([v1.divide(n,norm[3]) for n in norm[:3]])
    # V2.3.3: the V1 and V2 surface-band predicates are evaluated separately.
    # NumPy scalar -> Python float gauge conversion can split a boundary observation.
    # Only repair sparse one-observation overcounts in normal_validity (tail[8]).
    # All previously accepted values retain the original final float16 clipping.
    normal_validity=v1.divide(norm[3],acc[3])
    REQ(np.isfinite(normal_validity).all(),'V2 normal validity nonfinite')
    overflow=normal_validity>1.00001
    n_bad=int(np.count_nonzero(overflow))
    if n_bad:
        numerator=norm[3][overflow];denominator=acc[3][overflow]
        excess=numerator-denominator
        print('MGE_V2_NORMAL_VALIDITY_OVERFLOW', 'cells='+str(n_bad), 'max_ratio='+str(float(normal_validity[overflow].max())), 'max_count_excess='+str(float(excess.max())), flush=True)
        REQ(n_bad<=32 and np.isfinite(numerator).all() and np.isfinite(denominator).all()
            and np.all(numerator==np.floor(numerator)) and np.all(denominator==np.floor(denominator))
            and np.all(denominator>=1) and np.all(numerator<=view_count)
            and np.all(numerator<=acc[6][overflow]) and np.all(excess==1),
            'V2 normal validity overflow exceeds sparse boundary recovery policy')
        normal_validity[overflow]=1.0
        print('MGE_V2_NORMAL_VALIDITY_SATURATED',n_bad,flush=True)
    make_v2.last_normal_validity_audit=dict(policy='sparse_boundary_saturation_v1',corrected_cells=n_bad,
        max_original_ratio=float(normal_validity.max()) if not n_bad else float((numerator/denominator).max()),
        max_count_excess=0 if not n_bad else int(excess.max()))
    extra=np.concatenate([np.stack([mean,std,np.where(u>0,dist[2],0),np.where(u>0,dist[3],0)]),avg,np.stack([np.linalg.norm(avg,axis=0),normal_validity])],axis=0)
    sectors=[]
    for s,b in enumerate(sa):
        sectors.extend([b[0]/counts[s],v1.divide(b[1],b[0]),v1.divide(b[2],b[0]),v1.divide(b[3],b[0]),v1.divide(b[4],b[3]),v1.divide(b[5],b[3])])
    tail=np.concatenate([extra,np.stack(sectors)]).reshape(33,64,64,64);REQ(np.isfinite(tail).all() and tail.min()>=-1.00001 and tail.max()<=1.00001,'V2 tail range')
    return np.concatenate([prefix,np.clip(tail,-1,1).astype(np.float16)])
