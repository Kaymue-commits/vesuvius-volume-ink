"""Sample original, native-axis CT cubes and public annotations from three named scrolls."""
import argparse
import hashlib
import io
import json
from http.client import IncompleteRead
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen
from uuid import uuid4

import numpy as np
import tifffile
from numcodecs import blosc

HOST="https://vesuvius-challenge-open-data.s3.amazonaws.com/"
SOURCES=json.loads(Path(__file__).with_name("sources.json").read_text())


def cached(key,cache):
    path=cache/key
    if not path.exists():
        path.parent.mkdir(parents=True,exist_ok=True)
        for attempt in range(4):
            try:
                with urlopen(HOST+key,timeout=50) as response:
                    raw=response.read()
                    if len(raw)!=int(response.headers.get("Content-Length",len(raw))): raise IOError("Short read")
                tmp=path.with_name(path.name+"."+uuid4().hex+".tmp")
                tmp.write_bytes(raw)
                tmp.replace(path)
                break
            except (OSError,IncompleteRead):
                if attempt==3: raise
    return path.read_bytes()


def mask_at(prefix,iy,ix,cache,hashes):
    meta=json.loads(cached(prefix+"zarr.json",cache))
    raw=cached(prefix+"c/0/0",cache)
    hashes[prefix+"c/0/0"]=hashlib.sha256(raw).hexdigest()
    config=meta["codecs"][0]["configuration"]
    assert meta["data_type"]=="uint8" and meta["fill_value"]==0 and config["index_location"]=="end"
    assert [v["name"] for v in config["codecs"]]==["bytes","blosc"] and config["chunk_shape"]==[512,512]
    shard=np.array(meta["chunk_grid"]["configuration"]["chunk_shape"])
    assert (shard>=meta["shape"]).all() and (iy>=0).all() and (ix>=0).all()
    assert iy.max()<meta["shape"][0] and ix.max()<meta["shape"][1]
    grid=shard//512
    table=np.frombuffer(raw[-16*grid.prod()-4:-4],dtype="<u8").reshape(*grid,2)
    result=np.zeros(len(iy),bool)
    encoded=(iy//512)*grid[1]+ix//512
    order=np.argsort(encoded,kind="stable")
    boundaries=np.r_[0,np.flatnonzero(np.diff(encoded[order]))+1,len(order)]
    for a,b in zip(boundaries[:-1],boundaries[1:]):
        group=order[a:b]
        j,i=divmod(encoded[group[0]],grid[1])
        offset,size=map(int,table[j,i])
        if offset==2**64-1: continue
        data=np.frombuffer(blosc.decompress(raw[offset:offset+size]),np.uint8).reshape(512,512)
        result[group]=data[iy[group]%512,ix[group]%512]>0
    return result


def prepare(name,out,cache):
    s=SOURCES[name]
    scan,segment,pitch=s["scan"],s["segment"],s["pitch"]
    mesh=f"{name}/segments/{segment}/mesh/{segment.split('-')[0]}-on-{scan}-{pitch}um.tifxyz/"
    masks=f"{name}/segments/{segment}/ink-labels/{pitch}um-volume-{scan}/20260918/"
    volume=f"{name}/volumes/{s['volume']}/"
    attrs=json.loads(cached(volume+".zattrs",cache))
    level=next(d for d in attrs["multiscales"][0]["datasets"] if d["path"]=="2")
    assert level["coordinateTransformations"]==[{"type":"scale","scale":[4,4,4]}]
    vm=json.loads(cached(volume+"2/.zarray",cache))
    assert vm["chunks"]==[128]*3 and vm["dtype"]=="|u1" and vm["order"]=="C" and vm["compressor"] is None and not vm["filters"]
    scale=json.loads(cached(mesh+"meta.json",cache))["scale"]
    hashes={}
    def axis(key):
        raw=cached(key,cache)
        return tifffile.imread(io.BytesIO(raw)),hashlib.sha256(raw).hexdigest()
    keys=[mesh+c+".tif" for c in "zyx"]
    with ThreadPoolExecutor(3) as pool: axes=list(pool.map(axis,keys))
    for key,(_,h) in zip(keys,axes): hashes[key]=h
    coords=np.stack([a for a,_ in axes],axis=-1)
    valid=np.isfinite(coords).all(axis=-1)&(coords>=0).all(axis=-1)
    gy,gx=np.where(valid)
    ly=np.rint(gy/(4*scale[1])).astype(int)
    lx=np.rint(gx/(4*scale[0])).astype(int)
    label_shape=json.loads(cached(masks+"supervision.zarr/2/zarr.json",cache))["shape"]
    assert np.max(abs(np.array(label_shape)-np.array(coords.shape[:2])/(4*np.array(scale[::-1]))))<=max(1/np.array(scale))
    limits=(ly<label_shape[0])&(lx<label_shape[1])
    ly,lx,gy,gx=[a[limits] for a in (ly,lx,gy,gx)]
    known=mask_at(masks+"supervision.zarr/2/",ly,lx,cache,hashes)
    ink=mask_at(masks+"inklabels.zarr/2/",ly[known],lx[known],cache,hashes)
    points=coords[gy[known],gx[known]].astype(float)/4
    blocks=(points//128).astype(int)
    inside=points-blocks*128
    good=(inside>=12).all(axis=1)&(inside<116).all(axis=1)
    points,blocks,ink=points[good],blocks[good],ink[good]
    chunks,inverse=np.unique(blocks,axis=0,return_inverse=True)
    groups=[]
    for i,chunk in enumerate(chunks):
        ids=np.flatnonzero(inverse==i)
        n=int(ink[ids].sum())
        balance=min(n,len(ids)-n)
        if balance>=10: groups.append((balance,tuple(map(int,chunk)),ids))
    selected=[]
    for _,chunk,ids in sorted(groups,key=lambda g:(-g[0],g[1])):
        if any(max(abs(a-b) for a,b in zip(chunk,prev))<2 for prev,_ in selected): continue
        selected.append((chunk,ids))
        if len(selected)==12: break
    if len(selected)<3: raise ValueError(f"{name}: only {len(selected)} valid separated blocks")
    print(name,"selected",len(selected),flush=True)
    def write(job):
        i,(chunk,ids)=job
        key=volume+"2/"+"/".join(map(str,chunk))
        data=cached(key,cache)
        assert len(data)==128**3
        cube=np.frombuffer(data,np.uint8).reshape((128,)*3)
        loc=(points[ids]-np.array(chunk)*128).astype(np.float32)
        assert np.ptp(cube)>0 and np.all(cube[tuple(np.rint(loc).astype(int).T)]>0)
        tag=f"{name}_{i:02}"
        np.savez_compressed(out/(tag+".npz"),cube=cube,coords_zyx=loc,ink=ink[ids])
        role="test" if s["role"]=="held_out_scroll" else ("validation" if i%4==3 else "train")
        return dict(id=tag,source=HOST+key,scroll=name,scan=scan,role=role,
                    level2_origin_zyx=(np.array(chunk)*128).tolist(),shape_zyx=[128]*3,level0_half_open_zyx=[(np.array(chunk)*512).tolist(),((np.array(chunk)+1)*512).tolist()],
                    cube_sha256=hashlib.sha256(data).hexdigest(),label_points=len(ids),ink_points=int(ink[ids].sum()))
    with ThreadPoolExecutor(4) as pool: rows=list(pool.map(write,enumerate(selected)))
    return dict(scroll=name,mesh=HOST+mesh,masks=HOST+masks,pitch_um=4*float(pitch),input_hashes=hashes,cubes=rows)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("--cache",type=Path,default=Path("source-cache"))
    args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    for name in SOURCES:
        result=prepare(name,args.output,args.cache)
        (args.output/(name+".json")).write_text(json.dumps(result,indent=2))
        print(name,"saved",flush=True)
