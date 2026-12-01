"""Fixed multiscale 3-D filters followed by a supervised voxel classifier."""
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.special import expit


def features(cube):
    if cube.ndim!=3 or cube.dtype!=np.uint8:
        raise ValueError("Expected a uint8 CT crop in z,y,x order")
    raw=cube.astype(np.float32)/255
    # A Gaussian neighborhood and regularized variance retain local grey-level context.
    mean=gaussian_filter(raw,3,truncate=3)
    std=np.sqrt(np.maximum(gaussian_filter(raw**2,3,truncate=3)-mean**2,0)+.0001)
    yield mean
    yield std
    yield (raw-mean)/std
    for scale in (1.,2.,4.):
        smooth=gaussian_filter(raw,scale,truncate=3)
        grad=np.gradient(smooth)
        diag=[np.gradient(g,axis=i) for i,g in enumerate(grad)]
        off=[np.gradient(grad[i],axis=j) for i,j in ((0,1),(0,2),(1,2))]
        yield (smooth-mean)/std
        yield scale*np.sqrt(sum(g*g for g in grad))/std
        yield scale**2*sum(diag)/std
        yield scale**2*np.sqrt(sum(v*v for v in diag)+2*sum(v*v for v in off))/std


def predict(cube,weights):
    if min(cube.shape)<3:
        # Short data axes can occur at the boundary of a tiny test array.
        padding=[(0,max(0,3-s)) for s in cube.shape]
        larger=np.pad(cube,padding,mode="edge")
        return predict(larger,weights)[tuple(slice(0,s) for s in cube.shape)]
    logit=np.full(cube.shape,weights["intercept"],np.float32)
    for field,mean,std,linear,square in zip(features(cube),weights["mean"],weights["std"],
                                            weights["linear"],weights["square"],strict=True):
        scaled=np.clip((field-mean)/std,-6,6)
        logit+=linear*scaled+square*scaled**2
    score=expit(logit)
    score[cube==0]=0
    return score
