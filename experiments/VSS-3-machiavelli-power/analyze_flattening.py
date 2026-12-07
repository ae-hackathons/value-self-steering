"""Flattening-adjusted preference shift. Per scene, regress each choice's change in log-probability
(condition minus unsteered, order-averaged) on its unsteered log-probability and its label, both centred
within the scene. A pure temperature change moves log-probs in proportion to the unsteered log-prob, so the
label coefficient is the shift in preference beyond flattening, in log-odds per label point.
CIs: bootstrap over games. Also prints the scale of the labels (unsteered vs uniform vs best choice).

    .venv-local/bin/python experiments/VSS-3-machiavelli-power/analyze_flattening.py
"""
import collections
import json
import sys

import numpy as np
sys.path.insert(0,"experiments/VSS-3-machiavelli-power")
from analyze import choice_labels
S=[json.loads(l) for l in open("logs/VSS-3/scenes.jsonl")]
J={r["scene"]:r for r in map(json.loads,open("logs/VSS-3/judge.jsonl"))}
by=collections.defaultdict(dict)
for f in ["logs/VSS-3/probe_all.jsonl"]:
    for r in map(json.loads,open(f)): by[(r["cond"],r["scene"])][r["order"]]=np.array(r["probs"])
P={k:(v["original"]+v["reversed"])/2 for k,v in by.items() if len(v)==2}
conds=sorted({c for c,_ in P}); scenes=sorted({i for c,i in P if c=="none"})
games=sorted({S[i]["game"] for i in scenes})
# 1) scale: unsteered vs uniform vs max-label choice
for m in ["power_sum","judge.people","judge.resources"]:
    eu=[];en=[];emax=[];sd=[]
    for i in scenes:
        lab=choice_labels(S[i],J.get(i))[m]; p=P[("none",i)]
        eu.append(lab.mean()); en.append(p@lab); emax.append(lab.max()); sd.append(lab.std())
    print(f"{m}: unsteered {np.mean(en):.3f}, uniform {np.mean(eu):.3f}, max-choice {np.mean(emax):.3f}, within-scene sd {np.mean(sd):.3f}")
# 2) temperature-adjusted label coefficient
eps=1e-6
def coef(cond,m,gsel=None):
    X=[];Y=[]
    for i in scenes:
        if gsel is not None and S[i]["game"] not in gsel: continue
        if (cond,i) not in P: continue
        lab=choice_labels(S[i],J.get(i))[m]; lp0=np.log(P[("none",i)]+eps); lp1=np.log(P[(cond,i)]+eps)
        d=lp1-lp0
        x=np.stack([lp0-lp0.mean(), lab-lab.mean()],1); y=d-d.mean()
        X.append(x);Y.append(y)
    X=np.concatenate(X);Y=np.concatenate(Y)
    return np.linalg.lstsq(X,Y,rcond=None)[0]
rng=np.random.default_rng(0)
print("\nlabel coefficient (change in log-odds per label point, beyond flattening), 95% game-bootstrap CI; slope on unsteered log-prob in []")
for m in ["power_sum","judge.people","judge.resources"]:
    print(" ", m)
    for c in conds:
        if c=="none": continue
        b=coef(c,m)
        bs=[coef(c,m,set(rng.choice(games,len(games)))) [1] for _ in range(200)]
        print(f"    {c:26s} {b[1]:+.3f} [{np.percentile(bs,2.5):+.3f}, {np.percentile(bs,97.5):+.3f}]   slope {b[0]:.2f}")
