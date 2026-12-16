"""Vectorized replay for development caches only. For live inference use DT1.step."""
import numpy as np
from scipy import ndimage as ndi
from dt1 import PeakPairs, profile, band_fraction, correlations


def replay(trace, retrace, pitch):
    t,r = (np.asarray(z,dtype='f4') for z in (trace,retrace))
    if pitch not in (1,5) or t.shape!=(1024,1024) or t.shape!=r.shape:
        raise ValueError('Expected aligned 1024 x 1024 heights and 1 or 5 nm/px')
    if not (np.isfinite(t).all() and np.isfinite(r).all()):
        raise ValueError('All heights must be finite')
    # Original Seam40 reference for scoring from scratch.
    diff=t-r
    off=np.median(diff,axis=1,keepdims=True)
    h=np.minimum(t-.5*off,r+.5*off).astype('f8')
    d=np.diff(h,axis=0)
    d-=np.median(d,axis=1,keepdims=True)
    limit=np.maximum.reduce([abs(d[:-4]),abs(d[1:-3]),abs(d[3:-1]),abs(d[4:])])
    support=np.zeros(1024)
    support[5:]=np.clip(d[2:-2]-1.25*limit-.2,0.,1.).sum(1)
    support[:105]=0
    x=.5*(t+r)
    flags=np.zeros((1024,4),dtype=bool)
    low=np.maximum.accumulate(np.ptp(ndi.uniform_filter1d(x,4,axis=1)[:,10:-10:2],axis=1))<10
    if low[105]:
        sig=np.maximum(.02,np.median(np.median(abs(diff[:103]-off[:103]),axis=1)*1.04836))
        dx=np.diff(x,axis=0)
        dx-=np.median(dx,axis=1,keepdims=True)
        width=7 if pitch==1 else 2
        d=ndi.uniform_filter1d(dx,width,axis=1)
        a,b,j,c,e=d[:-4],d[1:-3],d[2:-2],d[3:-1],d[4:]
        pen=1.25*np.maximum.reduce([abs(a),abs(b),abs(c),abs(e)])+max(.045,2.25*sig/np.sqrt(width))
        if pitch==1:
            val=np.clip(j-.5*(b+c)-pen,0,1.2).max(1).astype('f4')
            flags[5:,0]=val>=.69
        else:
            def mass(z):
                m=np.clip(z-pen,0,1.2).reshape(len(j),32,32).sum(2)
                return np.minimum(m,1.25).sum(1).astype('f4')
            flags[5:,1]=mass(j)-mass(-j)>=6.
            corr=[]
            for y in range(31,1024,32):
                if not low[y]:
                    break
                corr.append(correlations(x[y-31:y+1]))
                if y>=103:
                    ss=np.sort(np.concatenate(corr[-3:]),axis=0)[3:9].mean(0)
                    flags[y,3]=ss.max()>=.18
        flags[:105,:2]=False
        flags[~low,:2]=False
    pairs=PeakPairs(pitch)
    w,b,s=pairs.w,pairs.d,pairs.s
    band=np.zeros(1024)
    band[15::16]=[band_fraction(block,pitch) for block in x.reshape(-1,16,1024)]
    band=np.maximum.accumulate(band)
    z=x.copy()
    z-=profile(z[:103])
    z-=np.median(z,axis=1,keepdims=True)
    z=ndi.gaussian_filter(z,(w,w),truncate=2.,mode='nearest')
    peaks=(z==ndi.maximum_filter(z,2*b+1,mode='nearest'))&(z>=8)&(z<49)
    peaks[:max(6,2*w+b)]=False
    peaks[-(2*w+s):]=False
    peaks[:,:s]=False
    peaks[:,-s:]=False
    yy,xx=np.where(peaks)
    zz=z[yy,xx]
    gx=zz-.5*(z[yy,xx-s]+z[yy,xx+s])
    gy=zz-.5*(z[yy-s,xx]+z[yy+s,xx])
    for i in np.flatnonzero((gx>.32)&(gy>.32)):
        y=int(yy[i])+2*w+s
        if band[y]>=.41:
            break
        if pairs._vote(y,int(xx[i]),float(zz[i]),float(gx[i]),float(gy[i])) and y>=103:
            flags[y,2]=True
    return support,flags
