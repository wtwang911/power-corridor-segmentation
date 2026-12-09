"""按保存的 TASP-0 原索引查找联合候选的既有塔几何，保持提议索引不变。"""
import numpy as np
from inspect_data import read_json
from run_diagnosis import read_npz


def add_diagnostics(s,xyz,payload,pools):
    q=payload["orig_idx"]
    old=read_npz(pools["tasp0"]/f"{s}_relations.npz",("orig_idx","tower_component","tt_nearest_3d_m",
                  "tt_nearest_xy_m","tt_axis_distance_m"))
    p=np.searchsorted(old["orig_idx"],q)
    assert np.array_equal(old["orig_idx"][p],q)
    geometry=read_json(pools["tasp0"]/f"{s}_geometry.json")
    assert not geometry["fine_labels_used"] and geometry["outputs_use_raw_indices"]
    parts=[x for x in geometry["components"] if x["kind"]=="tower"]
    radius=next(x["radius_m"] for x in geometry["seed_stats"] if x["kind"]=="tower")
    c=old["tower_component"][p]
    tt=old["tt_nearest_3d_m"][p]
    assert np.array_equal(c>=0,np.isfinite(tt))
    top=np.full(len(q),np.nan)
    low=np.full(len(q),np.nan)
    center_uv=np.full((len(q),2),np.nan)
    selected=c>=0
    if selected.any():
        parts_map={r["component"]:r for r in parts}
        zmax,zmin,x,y=(np.array([parts_map[k][key] for k in c[selected]]) for key in ("z_max","z_min","center_x","center_y"))
        top[selected],low[selected]=zmax,zmin
        center_uv[selected]=np.c_[x,y]
    height=top-low
    z=xyz[q,2]
    relative=np.divide(z-low,height,out=np.full(len(q),np.nan),where=height>0)
    vertical=np.full(len(q),3,dtype=np.int8)
    vertical[selected]=np.where(z[selected]<low[selected],-1,np.where(z[selected]>top[selected],1,0))
    xy=np.linalg.norm(xyz[q,:2]-center_uv,axis=1)
    payload.update(tower_component=c,tower_seed_distance_m=tt,tower_axis_distance_m=old["tt_axis_distance_m"][p],
                   tower_nearest_horizontal_m=old["tt_nearest_xy_m"][p],tower_center_xy_distance_m=xy,
                   tower_component_height_m=height,tower_vertical_zone=vertical,tower_relative_z=relative,
                   tower_threshold_m=np.array(radius*2.))
    return payload
