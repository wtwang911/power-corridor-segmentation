"""在同一初始片段集上完成一轮互斥匹配，无递归扩张。"""
import numpy as np
from fit_local_line_models import model


def connect(xyz,nodes,rows,group,reliable,seed,cfg):
    rules={
        "F2":(lambda r:True,"distance_weight"),
        "F3":(lambda r:r["allow_direction"],"direction_weight"),
        "F4":(lambda r:r["allow_direction"] and r["allow_fit"] and not r["branch_warning"],"weight"),
    }
    allowed,key=rules[group]
    ranked=sorted((r for r in rows if allowed(r)),key=lambda r:(-r[key],r["left"],r["right"],r["left_side"],r["right_side"]))
    used=set()
    output=[]
    for r in ranked:
        a,b=r["left"],r["right"]
        if a in used or b in used:
            continue
        assert a!=b
        used.update((a,b))
        r[group]=True
        x,y=nodes[a],nodes[b]
        ids=np.sort(np.r_[x["members"],y["members"]])
        output.append(dict(node=len(output),members=ids.tolist(),source=x["source"],path=x["path"],parents=[a,b],
                           fit=model(xyz,ids,reliable,seed,cfg)))
    for n in nodes:
        if n["node"] not in used:
            output.append(dict(n,node=len(output),parents=[n["node"]]))
    assert all(len(n["parents"])<=2 for n in output)
    assert sum(len(n["members"]) for n in output)==sum(len(n["members"]) for n in nodes)
    return output
