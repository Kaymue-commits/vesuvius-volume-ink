"""Fit one model on the two development scrolls and report spatially separated tests."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata

from model import features,predict
from prepare import SOURCES


def feature_points(data):
    coords=data["coords_zyx"].T
    return np.column_stack([map_coordinates(f,coords,order=1) for f in features(data["cube"])])


def metrics(labels,p):
    n=int(labels.sum()); m=int(len(labels)-n)
    auc=float((rankdata(p)[labels].sum()-n*(n+1)/2)/(n*m))
    selected=p>=.5
    tp=int((selected&labels).sum());fp=int((selected&~labels).sum())
    return dict(n=len(labels),positive=n,auc=auc,recall=tp/n,false_positive_rate=fp/m,f1=2*tp/(n+tp+fp))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    manifest=[json.loads((args.data/(name+".json")).read_text()) for name in SOURCES]
    records=[v for scroll in manifest for v in scroll["cubes"]]
    train_rows=[r for r in records if r["role"]=="train"]
    xs=[];ys=[];ws=[]
    for r in train_rows:
        with np.load(args.data/(r["id"]+".npz")) as data:
            part=feature_points(data)
            truth=data["ink"]
            w=np.where(truth,.5/truth.sum(),.5/(~truth).sum())
            xs.append(part);ys.append(truth);ws.append(w)
    x=np.concatenate(xs).astype(float)
    y=np.concatenate(ys)
    w=np.concatenate(ws)/sum(v.sum() for v in ws)
    mean=np.average(x,axis=0,weights=w)
    std=np.sqrt(np.average((x-mean)**2,axis=0,weights=w)).clip(.0001)
    scaled=np.clip((x-mean)/std,-6,6)
    design=np.c_[np.ones(len(x)),scaled,scaled**2]
    def loss(b):
        z=design@b
        return (w@(np.logaddexp(0,z)-y*z)+.0025*np.dot(b[1:],b[1:]),
                design.T@(w*(expit(z)-y))+np.r_[0,.005*b[1:]])
    fit=minimize(loss,np.zeros(design.shape[1]),method="L-BFGS-B",jac=True,options={"maxiter":350,"ftol":1e-12})
    if not fit.success: raise RuntimeError(fit.message)
    coef=fit.x;d=len(mean)
    weights=dict(format=1,mean=mean.tolist(),std=std.tolist(),intercept=float(coef[0]),
                 linear=coef[1:d+1].tolist(),square=coef[d+1:].tolist())
    (args.output/"weights.json").write_text(json.dumps(weights,indent=2))
    (args.output/"regions.json").write_text(json.dumps(manifest,indent=2))
    rows=[];pools={}
    for r in records:
        with np.load(args.data/(r["id"]+".npz")) as data:
            truth=data["ink"]
            scores=map_coordinates(predict(data["cube"],weights),data["coords_zyx"].T,order=1)
            pools.setdefault((r["role"],r["scroll"]),[]).append((truth,scores))
            rows.append(dict(id=r["id"],role=r["role"],**metrics(truth,scores)))
    pooled=[]
    for (role,name),pairs in pools.items():
        numbers=metrics(np.concatenate([a for a,_ in pairs]),np.concatenate([b for _,b in pairs]))
        pooled.append(dict(role=role,scroll=name,cubes=len(pairs),**numbers))
    (args.output/"evaluation.json").write_text(json.dumps(dict(pooled=pooled,per_cube=rows,
        scope="Sparse registered paper-surface points with public supervision. Separate cubes for training and validation; PHerc0009B held out from fitting. Test regions selected using annotation coverage and label balance. These metrics do not establish manuscript legibility or dense 3D localisation."),indent=2))
    print(pooled,flush=True)


if __name__=="__main__": main()
