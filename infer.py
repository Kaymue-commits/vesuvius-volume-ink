"""Stream a complete local Zarr volume or a half-open z range through one fixed voxel model."""
import argparse
import itertools
import json
import tempfile
from pathlib import Path

import numpy as np
import zarr

from model import predict


def run(source,output,weights,voxel_um,z_range=None):
    volume=zarr.open_array(str(source),mode="r")
    if volume.ndim!=3 or volume.dtype!=np.uint8: raise ValueError("Expected a three-dimensional uint8 Zarr array")
    if not 0<voxel_um<=2500/128: raise ValueError("At this pitch the fixed 128-voxel input would exceed 2.5 mm")
    lo,hi=z_range if z_range is not None else (0,volume.shape[0])
    if not 0<=lo<hi<=volume.shape[0]: raise ValueError("Invalid half-open z interval")
    size=np.array((hi-lo,*volume.shape[1:]))
    offset=np.array((lo,0,0))
    if output.exists(): raise FileExistsError(output)
    output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage=Path(tmp)/"pred.zarr"
        out=zarr.open_array(str(stage),mode="w",shape=tuple(size),chunks=(96,96,96),dtype="u1",fill_value=0)
        out.attrs.update({"source_origin_zyx":offset.tolist(),"input_voxel_um":voxel_um,
                          "score_scale":"0..255","crop_max_voxels":128,"halo_voxels":16})
        for p in itertools.product(*(range(0,s,96) for s in size)):
            start=offset+np.array(p)
            stop=offset+np.minimum(np.array(p)+96,size)
            a=np.maximum(start-16,0)
            b=np.minimum(stop+16,volume.shape)
            def box(left,right): return tuple(slice(int(i),int(j)) for i,j in zip(left,right))
            cube=np.asarray(volume[box(a,b)])
            if not cube.any(): continue
            result=predict(cube,weights)[box(start-a,stop-a)]
            out[box(start-offset,stop-offset)]=np.rint(result*255).astype(np.uint8)
        stage.rename(output)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path,help="Local Zarr array directory at the input resolution")
    p.add_argument("output",type=Path)
    p.add_argument("--voxel-um",required=True,type=float)
    p.add_argument("--z",nargs=2,type=int,metavar=("START","STOP"))
    p.add_argument("--weights",type=Path,default=Path(__file__).with_name("weights.json"))
    args=p.parse_args()
    run(args.source,args.output,json.loads(args.weights.read_text()),args.voxel_um,args.z)
