"""固定 B1–B4 组合规则，未决部分继承原联合预测。"""
from collections import defaultdict
import numpy as np
from build_tower_support_regions import section_features


def relation_for_points(xyz,q,component,relations,key,cfg,geometric):
    dist=np.full(len(q),np.inf)
    chosen=np.full(len(q),-1,dtype=np.int32)
    groups=defaultdict(list)
    for i in np.flatnonzero(component>=0):
        groups[component[i]].append(i)
    for r in relations:
        if geometric and not r["geometric_support"]:
            continue
        sel=groups.get(r[key])
        if not sel:
            continue
        rows=np.asarray(sel)
        dd=np.linalg.norm(xyz[q[rows]].astype(float)-xyz[r["line_endpoint_orig_idx"]],axis=1)
        update=(dd<dist[rows]) & (dd<=cfg["point_to_endpoint_m"])
        dest=rows[update]
        dist[dest]=dd[update]
        chosen[dest]=r["relation_id"]
    return chosen,dist


def evidence(xyz,q,t,l,regions,rels,loose,cfg):
    rc=cfg["relation"]
    old_t,near_t=relation_for_points(xyz,q,t["component"],rels,"tower_component",rc,False)
    old_l,near_l=relation_for_points(xyz,q,l["component"],rels,"fragment",rc,False)
    geo_t,dist_t=relation_for_points(xyz,q,t["component"],rels,"tower_component",rc,True)
    geo_l,dist_l=relation_for_points(xyz,q,l["component"],rels,"fragment",rc,True)
    outer=np.full(len(q),np.nan)
    for k in np.unique(geo_l[geo_l>=0]):
        choose=geo_l==k
        outer[choose]=section_features(xyz[q[choose]],regions[rels[k]["tower_component"]])[0]
    plain_t=old_t>=0
    plain_l=loose&(old_l>=0)
    real_t=t["local"]&(geo_t>=0)
    real_l=loose&l["valid"]&(geo_l>=0)&(outer>=rc["external_section_gap_m"])
    # 每个方向内部单独用残差与距离排序，二者不进行概率比较。
    tscore=np.exp(-.5*(t["gap"]/cfg["tower"]["max_section_gap_m"])**2-.5*(dist_t/rc["point_to_endpoint_m"])**2)
    lscore=np.exp(-.5*(l["orth"]/cfg["line"]["orthogonal_m"])**2-.5*(dist_l/rc["point_to_endpoint_m"])**2)
    return dict(plain_tower=plain_t,plain_line=plain_l,support_tower=real_t,support_line=real_l,
                plain_tower_relation=old_t,plain_line_relation=old_l,tower_relation=geo_t,line_relation=geo_l,
                tower_strength=np.where(real_t,tscore,0),line_strength=np.where(real_l,lscore,0),
                plain_tower_strength=np.where(plain_t,np.exp(-.5*(near_t/rc["point_to_endpoint_m"])**2),0),
                plain_line_strength=np.where(plain_l,np.exp(-.5*(near_l/rc["point_to_endpoint_m"])**2),0),
                line_exterior_gap_m=outer,local_tower_core=t["core"],local_tower=t["local"],
                local_line=l["valid"],line_angle_deg=l["angle"],line_orthogonal_m=l["orth"])


def predict(base,ev):
    pt,pl,t,l,core=(ev[k] for k in ("plain_tower","plain_line","support_tower","support_line","local_tower_core"))
    out=np.tile(base,(5,1))
    out[1,pt&~pl]=1
    out[1,pl&~pt]=2
    out[2,t]=1
    out[3,l]=2
    out[4,t&(~l|core)]=1
    out[4,l&~t]=2
    return out


def scores(base,y,ev,tower_score,line_score):
    # 相同预测使用同一冻结的类内排序。结构改判单独接入对应方向强度。
    blank=np.full(y.shape,np.nan)
    for i,pred in enumerate(y):
        for cls,k in ((1,"tower"),(2,"line")):
            sel=pred==cls
            old=sel&(base==cls)
            src=tower_score if cls==1 else line_score
            blank[i,old]=2.+np.nan_to_num(src[old],nan=0.)
            changed=sel&~old
            key=("plain_" if i==1 else "")+k+"_strength"
            blank[i,changed]=ev[key][changed]
    assert np.isfinite(blank[y!=255]).all()
    return blank


def simulate():
    flags=lambda p:np.array(p,dtype=bool)
    ev=dict(plain_tower=flags([1,0,1,0]),plain_line=flags([0,1,1,0]),
            support_tower=flags([1,0,1,0]),support_line=flags([0,1,1,0]),local_tower_core=flags([0,0,1,0]))
    base=np.array([2,1,255,2],dtype=np.uint8)
    test=predict(base,ev)
    assert test.tolist()==[[2,1,255,2],[1,2,255,2],[1,1,1,2],[2,2,2,2],[1,2,1,2]]
