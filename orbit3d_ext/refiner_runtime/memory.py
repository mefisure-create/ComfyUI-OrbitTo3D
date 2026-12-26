"""Read-only process/cgroup/CUDA diagnostics; never initializes CUDA just to log."""
import contextlib
import gc
import json
import os
from pathlib import Path
import time
import traceback
import torch

MIB=1024**2

def _read(path):
    try:return Path(path).read_text().strip()
    except OSError:return None

def _cgroup():
    raw=_read('/proc/self/cgroup') or ''
    for line in raw.splitlines():
        if line.startswith('0::'):
            p=Path('/sys/fs/cgroup')/line[3:].lstrip('/')
            if (p/'memory.current').exists():return p
    p=Path('/sys/fs/cgroup')
    return p if (p/'memory.current').exists() else None

def _number(s):
    try:return int(s)
    except (ValueError,TypeError):return s

def snapshot(device=None):
    result={}
    try:
        for line in (_read('/proc/self/status') or '').splitlines():
            key,_,val=line.partition(':')
            if key in ('VmRSS','VmHWM','VmSwap'):result[key+'_MiB']=round(int(val.split()[0])/1024,2)
        for line in (_read('/proc/meminfo') or '').splitlines():
            key,_,val=line.partition(':')
            if key=='MemAvailable':result['host_available_MiB']=round(int(val.split()[0])/1024,2)
        cg=_cgroup()
        if cg:
            result['cgroup']=str(cg)
            for k in ('current','peak','max','swap.current'):
                result['cgroup_memory_'+k+'_bytes']=_number(_read(cg/('memory.'+k)))
            raw=_read(cg/'memory.events') or ''
            result['cgroup_memory_events']={k:int(v) for k,v in (line.split() for line in raw.splitlines())}
    except Exception as e:result['host_monitor_error']=str(e)
    try:
        if torch.cuda.is_initialized() and (device is None or torch.device(device).type=='cuda'):
            d=torch.device(device) if device is not None else torch.device('cuda',torch.cuda.current_device())
            free,total=torch.cuda.mem_get_info(d);stats=torch.cuda.memory_stats(d)
            result.update(cuda_device=str(d),cuda_free_MiB=round(free/MIB,2),cuda_total_MiB=round(total/MIB,2),
                cuda_allocated_MiB=round(torch.cuda.memory_allocated(d)/MIB,2),cuda_reserved_MiB=round(torch.cuda.memory_reserved(d)/MIB,2),
                cuda_peak_allocated_since_reset_MiB=round(torch.cuda.max_memory_allocated(d)/MIB,2),
                cuda_peak_reserved_since_reset_MiB=round(torch.cuda.max_memory_reserved(d)/MIB,2),
                cuda_allocator_ooms=stats.get('num_ooms'),cuda_allocator_retries=stats.get('num_alloc_retries'))
    except Exception as e:result['cuda_monitor_error']=str(e)
    return result

def log(stage,event,device=None,**fields):
    # Diagnostics must never mask the original failure.
    try:print('[Orbit Refiner MEM] '+json.dumps(dict(stage=stage,event=event,pid=os.getpid(),time=time.time(),**fields,**snapshot(device)),ensure_ascii=False),flush=True)
    except Exception:pass

@contextlib.contextmanager
def stage(name,device=None):
    t=time.monotonic();log(name,'BEGIN',device)
    try:yield
    except BaseException as exc:
        log(name,'ERROR',device,seconds=round(time.monotonic()-t,3),error_type=type(exc).__name__,error=str(exc));raise
    else:log(name,'END',device,seconds=round(time.monotonic()-t,3))

def cleanup(device=None):
    """Only discard unoccupied allocator cache, never evict unrelated models."""
    gc.collect()
    if torch.cuda.is_initialized() and (device is None or torch.device(device).type=='cuda'):
        try:
            with torch.cuda.device(device if device is not None else torch.cuda.current_device()):torch.cuda.empty_cache()
        except Exception as exc:log('cleanup','ERROR',device,error=str(exc))

def clear_failure_frames(exc):
    # Forward traceback frames can otherwise retain tensors during cleanup.
    # Traceback line information is preserved; only locals in unwound frames are cleared.
    traceback.clear_frames(exc.__traceback__)

def guard(device,min_free_mib):
    if min_free_mib:
        free,_=torch.cuda.mem_get_info(device)
        if free<min_free_mib*MIB:raise RuntimeError(f'Refiner VRAM guard: free {free/MIB:.0f} MiB < requested {min_free_mib:.0f} MiB; no model loaded')
