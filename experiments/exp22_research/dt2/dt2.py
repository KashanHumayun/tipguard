"""Experimental causal 5 nm/px companion to frozen PS40 + DT1.

Supply aligned nm trace and retrace, from the first line. No scan-specific
configuration except pixel size. A flag is emitted on the current line only.
"""
from collections import deque
import numpy as np
from scipy import ndimage as ndi

DX, DY = np.meshgrid(np.arange(-8, 9), np.arange(-8, 9))
valid = (DX**2+DY**2>0) & (DX**2+DY**2<=75)
dx, dy = DX[valid], DY[valid]
assert (dx[::-1]==-dx).all() and (dy[::-1]==-dy).all()


def reference(t, r):
    """Fit lateral bow and estimate the noise of the aligned channel mean."""
    x = .5*(t+r)
    axis = np.linspace(-1., 1., 1024)
    plane = np.stack([axis**2, axis, np.ones_like(axis)], axis=1)
    ref = np.median(x, axis=0)
    beta = np.linalg.lstsq(plane, ref, rcond=None)[0]
    for _ in range(4):
        residual = ref-plane@beta
        mask = abs(residual-np.median(residual))<.32
        if mask.sum()>60:
            beta = np.linalg.lstsq(plane[mask], ref[mask], rcond=None)[0]
    v = t-r
    noise = np.median(abs(v-np.median(v, axis=1, keepdims=True)))*.7413
    return (plane@beta).astype('f4'), max(.085, 2.4*noise)


def evidence(a, tol):
    """Per-offset, per-height-drop support minus inconsistent pair mass."""
    ridge = ((a>=ndi.maximum_filter1d(a,3,axis=0)) |
             (a>=ndi.maximum_filter1d(a,3,axis=1))) & (a>1.8)
    y,k = np.where(ridge[8:-8,8:-8])
    y += 8
    k += 8
    if len(y)<20:
        return np.zeros((len(dx),31), dtype='f4')
    if len(y)>320:
        take = np.linspace(0,len(y)-1,320,dtype=int)
        y,k = y[take],k[take]
    other = a[y[:,None]+dy,k[:,None]+dx]
    indices = np.floor((a[y,k,None]-other)/.10).astype('i4').clip(-1,35)+1
    indices += np.arange(len(dx),dtype='i4')*37
    hist = np.bincount(indices[other>tol], minlength=37*len(dx))
    hist = hist.reshape(len(dx),37).astype('f4')/len(y)
    width = 2*min(3,int(tol*10+.5))+1
    mass = ndi.uniform_filter1d(hist[:,1:35],width,axis=1,mode='constant')*width
    allhist = np.bincount(indices.ravel(),minlength=37*len(dx))
    allhist = allhist.reshape(len(dx),37).astype('f4')/len(y)
    missing = np.cumsum(allhist[:,::-1],axis=1)[:,::-1]
    return mass[:,:31]-missing[:,2+width//2:33+width//2]


class _Accumulator:
    def __init__(self):
        self.slow = deque(maxlen=6)
        self.fast = deque(maxlen=4)

    def push(self, y, e):
        self.fast.append(e)
        if y%32==31:
            self.slow.append(e.max(1))
        if y<103:
            return False,False
        slow = False
        if y%32==31 and len(self.slow)==6:
            slow = bool(np.mean(self.slow,axis=0).max()>=.36)
        fast = False
        if len(self.fast)==4:
            z = self.fast[-1].copy()
            for b in list(self.fast)[:3][::-1]:
                z += b
            v = (z/4).max(1)
            fast = bool((v-.5*np.maximum(0,v[::-1])).max()>=.44)
        return slow,fast


class DT2:
    """One instance per scan. flags = (six-block, directional four-block)."""
    def __init__(self, pixel_size_nm):
        if pixel_size_nm not in (1,5):
            raise ValueError('Expected 1 or 5 nm/px')
        self.active = pixel_size_nm==5
        self.next_y = 0
        self.prefix = []
        self.rows = deque(maxlen=32)
        self.acc = _Accumulator()
        self.flags = (False,False)

    def step(self, y, trace, retrace, dt1_score):
        if y!=self.next_y or not 0<=y<1024 or not 0<=dt1_score<=1:
            raise ValueError('Invalid y or parent score')
        self.next_y += 1
        self.flags = (False,False)
        if not self.active:
            return float(dt1_score)
        t,r = (np.asarray(z,dtype='f4') for z in (trace,retrace))
        if t.shape!=(1024,) or t.shape!=r.shape or not np.isfinite(t).all() or not np.isfinite(r).all():
            raise ValueError('Expected aligned finite rows of length 1024')
        x = .5*(t+r)
        if np.ptp(ndi.uniform_filter1d(x,4)[10:-10:2])>=10:
            self.active = False
            self.prefix.clear()
            return float(dt1_score)
        if y<=102:
            self.prefix.append((t.copy(),r.copy()))
            if y==102:
                tt,rr = (np.asarray(z) for z in zip(*self.prefix))
                self.profile,self.tol = reference(tt,rr)
                xx = .5*(tt+rr)-self.profile
                xx -= np.median(xx, axis=1, keepdims=True)
                for end in range(31,103,16):
                    self.acc.push(end,evidence(xx[end-31:end+1],self.tol))
                self.rows.extend(xx[-32:])
                self.prefix.clear()
            return float(dt1_score)
        x -= self.profile
        self.rows.append(x-np.median(x))
        if y%16==15:
            ev = evidence(np.asarray(self.rows),self.tol)
            self.flags = self.acc.push(y,ev)
        return max(float(dt1_score), .90 if any(self.flags) else 0.)


def replay_dt2(trace, retrace, pixel_size_nm):
    """Development replay. Returns two boolean flags per line, indexed at decision time."""
    if pixel_size_nm not in (1,5):
        raise ValueError('Expected 1 or 5 nm/px')
    t,r = (np.asarray(z,dtype='f4') for z in (trace,retrace))
    if t.shape!=(1024,1024) or t.shape!=r.shape or not np.isfinite(t).all() or not np.isfinite(r).all():
        raise ValueError('Expected two finite 1024 x 1024 height arrays')
    flags = np.zeros((1024,2),dtype=bool)
    if pixel_size_nm==1:
        return flags
    x = .5*(t+r)
    relief = np.ptp(ndi.uniform_filter1d(x,4,axis=1)[:,10:-10:2],axis=1)
    first_high = np.flatnonzero(relief>=10)
    stop = int(first_high[0]) if first_high.size else len(t)
    if stop<=103:
        return flags
    profile,tol = reference(t[:103],r[:103])
    x -= profile
    x -= np.median(x,axis=1,keepdims=True)
    state = _Accumulator()
    for end in range(31,stop,16):
        flags[end] = state.push(end,evidence(x[end-31:end+1],tol))
    return flags
