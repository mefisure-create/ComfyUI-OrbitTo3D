"""CPU-only invariants for coarse-to-fine negative-space carving.
No GPU checkpoint or 120-view material is required for these unit tests.
"""
import importlib.util
import sys
import types
from pathlib import Path
import numpy as np
import torch

SRC=Path(__file__).resolve().parents[1]/'orbit3d_ext'/'experimental_ss32_mv_carve_nodes.py'


def _import_pure():
    # Injection of stubs to test pure occupancy functions without ComfyUI,
    # not a simulation of real camera reprojection or model weights.
    pkg=types.ModuleType('fakepkg');pkg.__path__=[]
    ext=types.ModuleType('fakepkg.orbit3d_ext');ext.__path__=[]
    a=types.ModuleType('fakepkg.orbit3d_ext.experimental_ss_structural_audit_nodes')
    a._expand_32=lambda x:x.repeat(2,0).repeat(2,1).repeat(2,2)
    for x in ('_coarse_from_64','_load_latent','_standalone_decoder','_volume_from_coords','_write_ply_points'):
        setattr(a,x,lambda *args,**kw: None)
    h=types.ModuleType('fakepkg.orbit3d_ext.experimental_hr_free_space_nodes')
    for x in ('_angular_agree','_apply_axis_x_offset','_cell_corners','_fit_depth',
              '_footprint_mask_hit','_getmap','_project_corners','_sample'):
        setattr(h,x,lambda *args,**kw: None)
    for x in ('fakepkg.trellis2','fakepkg.trellis2.trainers','fakepkg.trellis2.trainers.flow_matching',
              'fakepkg.trellis2.trainers.flow_matching.mixins'):
        mod=types.ModuleType(x);mod.__path__=[];sys.modules[x]=mod
    p=types.ModuleType('fakepkg.trellis2.trainers.flow_matching.mixins.image_conditioned_proj')
    for x in ('ProjGrid','compute_relative_calc_mat','project_points_to_image_batch'):
        setattr(p,x,lambda *args,**kw: None)
    sys.modules.update({'fakepkg':pkg,'fakepkg.orbit3d_ext':ext,
                        a.__name__:a,h.__name__:h,p.__name__:p})
    name='fakepkg.orbit3d_ext.experimental_ss32_mv_carve_nodes'
    spec=importlib.util.spec_from_file_location(name,SRC)
    m=importlib.util.module_from_spec(spec)
    sys.modules[name]=m;spec.loader.exec_module(m)
    return m

M=_import_pure()


def _inputs():
    coarse32=np.zeros((32,)*3,bool)
    coarse32[5,10,15]=True
    raw64=np.zeros((64,)*3,bool)
    raw64[10,20,30]=True
    raw64[60,60,60]=True  # independent fine detail outside the coarse scaffold
    return coarse32,raw64


def test_coarse_expansion_exact_eight():
    c,raw=_inputs();g=M._candidate_grids(c,raw)
    assert g['coarse'].sum()==8
    assert g['candidates'].sum()==7
    assert g['raw'].sum()==2


def test_audit_never_modifies_raw():
    c,raw=_inputs();g=M._candidate_grids(c,raw)
    carved=np.zeros((64,)*3,bool);carved[11,20,30]=True
    result,keep,removed=M._compose(g['coarse'],raw,carved,enabled=False)
    assert np.array_equal(result,raw)
    assert keep.sum()==6 and removed.sum()==1


def test_apply_never_removes_raw_even_with_malformed_free_mask():
    c,raw=_inputs();g=M._candidate_grids(c,raw)
    free=np.ones((64,)*3,bool)
    result,keep,removed=M._compose(g['coarse'],raw,free,enabled=True)
    assert np.array_equal(result,raw)
    assert keep.sum()==0
    assert removed.sum()==7


def test_apply_keeps_unknown_coarse_and_raw_details():
    c,raw=_inputs();g=M._candidate_grids(c,raw)
    free=np.zeros((64,)*3,bool)
    free[11,20,30]=True
    result,keep,removed=M._compose(g['coarse'],raw,free,enabled=True)
    assert result.sum()==8  # coarse 8 - one carved + one preserved original outside
    assert result[60,60,60]
    assert not result[11,20,30]
    assert removed.sum()==1 and keep.sum()==6


def test_overlay_binary_ply(tmp_path):
    c,raw=_inputs();g=M._candidate_grids(c,raw)
    free=np.zeros((64,)*3,bool);free[11,20,30]=True
    _,keep,removed=M._compose(g['coarse'],raw,free,enabled=True)
    p=tmp_path/'overlay.ply';M._color_overlay(p,raw,keep,removed)
    b=p.read_bytes();assert b'element vertex 9\n' in b
    assert b'BLUE=original SS64' in b


def test_empty_coarse_candidates_do_not_delete_native():
    raw=np.zeros((64,)*3,bool);raw[8,8,8]=True
    coarse=np.zeros_like(raw);free=np.ones_like(raw)
    out,ret,removed=M._compose(coarse,raw,free,enabled=True)
    assert out.sum()==1 and ret.sum()==0 and removed.sum()==0


def test_output_node_contract():
    cls=M.Orbit3DSS32MVConfirmedCarveExperimental
    assert cls.OUTPUT_NODE and cls.FUNCTION=='process'
    assert cls.INPUT_TYPES()['required']['mode'][0][0]=='audit_only'
    assert cls.RETURN_TYPES[:3]==('COORDS','INT','TRELLIS2PIPELINE')
