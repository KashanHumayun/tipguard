"""DT1 v1, a causal companion to frozen PS40. Public inputs only.
Use a new DT1 instance per scan. Heights are aligned, in nanometres.
The four flags in order are jump1, jump5, pair, corr.
"""
from collections import deque
from scipy import fft
import numpy as np
from scipy import ndimage as ndi

def profile(x):
    ref = np.median(x, axis=0)
    axis = np.linspace(-1., 1., x.shape[1])
    poly = np.polyval(np.polyfit(axis, ref, 2), axis)
    for _ in range(3):
        b = ref-poly
        keep = abs(b-np.median(b)) < 1.
        if keep.sum() > 60:
            poly = np.polyval(np.polyfit(axis[keep], ref[keep], 2), axis)
    return poly

class PeakPairs:
    """Track similarly displaced pairs of nearby dome peaks with little height difference."""
    def __init__(self, pitch):
        self.p = pitch
        self.w,self.d,self.s = (3,5,6) if pitch == 1 else (1,2,2)
        self.recent = deque()
        self.ballots = []
        self.npeaks = 0
        self.rows = deque(maxlen=4*self.w+1)
        self.heights = deque(maxlen=2*self.s+1)
        self.prefix = []

    def step(self, y, x):
        if y < 103:
            self.prefix.append(x.copy())
            if y == 102:
                self.poly = profile(np.asarray(self.prefix))
                for i,line in enumerate(self.prefix):
                    self._add(i,line)
                self.prefix.clear()
            return False
        return self._add(y,x)

    def _add(self,y,x):
        w,d,s = self.w,self.d,self.s
        h = x.copy()
        h -= self.poly
        h -= np.median(h)
        self.rows.append(h)
        if len(self.rows)<4*w+1:
            return False
        a = ndi.gaussian_filter1d(np.asarray(self.rows), w, axis=0, truncate=2., mode='nearest')[2*w]
        self.heights.append(ndi.gaussian_filter1d(a,w,truncate=2.,mode='nearest'))
        if len(self.heights) < 2*s+1 or y-2*w-s < max(6,2*w+d):
            return False
        z = self.heights[s]
        if z.max() <= 8:
            return False
        block = np.asarray(self.heights)
        peak = (z > 7.) & (z == ndi.maximum_filter1d(block[s-d:s+d+1].max(0),2*d+1,mode='nearest'))
        peak[:s] = False
        peak[-s:] = False
        k = np.flatnonzero(peak)
        k = k[(z[k] >= 8) & (z[k] < 49)
              & (z[k]-.5*(z[k-s]+z[k+s]) > .32)
              & (z[k]-.5*(block[0,k]+block[-1,k]) > .32)]
        triggered = False
        for col in k:
            fired = self._vote(y, int(col), float(z[col]),
                               float(z[col]-.5*(z[col-s]+z[col+s])),
                               float(z[col]-.5*(block[0,col]+block[-1,col])))
            triggered |= fired
        return triggered

    def _vote(self, y, x, z, g, h):
        # A peak can support a given translation only once.
        j = self.npeaks
        self.npeaks += 1
        while self.recent and self.recent[0][1] < y-41/self.p:
            self.recent.popleft()
        fired = False
        for i,yr,xr,zr,g0,h0 in self.recent:
            a,b,c = y-yr,x-xr,z-zr
            if not (5 <= np.hypot(a,b)*self.p < 42 and abs(c)<3.6):
                continue
            if min(g,h,g0,h0)/max(g,h,g0,h0)<.18:
                continue
            if c<0:
                a,b = -a,-b
            used = {i,j}
            score = 1.
            for k,l,aa,bb,cc,yy,xx,zz in reversed(self.ballots):
                if k in used or l in used or np.hypot(yy-y,xx-x)*self.p < 60:
                    continue
                ds = ((a-aa)**2+(b-bb)**2)/(1.65 if self.p==1 else .9)**2
                dc = ((abs(c)-cc)/.5)**2
                if ds+dc>6.:
                    continue
                used.update((k,l))
                if abs(z-zz)>.75:
                    score += np.exp(-.5*(ds+dc))
            self.ballots.append((i,j,a,b,abs(c),y,x,z))
            fired |= np.float32(score)>=2.5
        self.recent.append((j,y,x,z,g,h))
        return bool(fired)


def band_fraction(block, p):
    # Energy in two neighbouring Fourier bins of the fast scan axis.
    x = np.asarray(block, dtype=np.float32).copy()
    x -= x.mean(1,keepdims=True)
    energy = abs(fft.rfft(x.mean(0)))**2
    energy[:3 if p==1 else 8] = 0
    norm = energy.sum()
    if np.sqrt(norm*2)/1024 <= 1:
        return 0.
    lo,hi = (5,14) if p==1 else (29,67)
    top = (energy[1:]+energy[:-1])[lo:hi].max()
    return float(top/np.maximum(norm,1))


def correlations(block):
    # One completed 32-row block, four lateral tiles.
    x = np.asarray(block, dtype=np.float32).copy()
    x -= ndi.uniform_filter1d(x,21,axis=1)
    x = x.reshape(32,4,256).transpose(1,0,2)
    f = fft.rfft2(x,s=(48,280))
    y = fft.irfft2(f.real**2+f.imag**2,s=(48,280))[:,:10,np.arange(-10,11)%280]
    z = y/(y[:,0,10,None,None]+1.e-3)
    b = z-ndi.gaussian_filter(z,(0,1.4,1.4),mode='reflect')
    yy,xx = np.mgrid[:10,-10:11]
    ok = (xx*xx+yy*yy>=9)&(xx*xx+yy*yy<=73)
    return b[:,ok]


class DT1:
    """Call step for every y starting at zero, including the clean reference."""
    def __init__(self, pixel_size_nm):
        if pixel_size_nm not in (1,5):
            raise ValueError('Expected 1 or 5 nm per pixel')
        self.p = int(pixel_size_nm)
        self.y = 0
        self.low = True
        self.peak = PeakPairs(self.p)
        self.band = 0.
        self.block = []
        self.echos = deque(maxlen=3)
        self.noise = []
        self.prev = None
        self.slopes = deque(maxlen=5)
        self.flags = (False,)*4

    def _jump(self, y, x):
        if self.prev is not None:
            dy = x-self.prev
            self.slopes.append(ndi.uniform_filter1d(dy-np.median(dy), self.width))
        self.prev = x
        if y<105:
            return False
        a,b,j,c,e = self.slopes
        lim = np.maximum.reduce([abs(a),abs(b),abs(c),abs(e)])
        pen = 1.25*lim + self.margin
        if self.p == 1:
            return bool(np.float32(np.clip(j-.5*(b+c)-pen,0,1.2).max()) >= .69)
        def aggregate(z):
            mass = np.clip(z-pen,0,1.2).reshape(32,32).sum(1)
            return np.float32(np.minimum(mass,1.25).sum())
        return bool(aggregate(j)-aggregate(-j)>=6.)

    def step(self, y, trace, retrace, ps40_score):
        if y!=self.y or not 0<=y<1024:
            raise ValueError(f'Expected row {self.y} of a 1024-line scan')
        t,r = (np.asarray(z, dtype=np.float32) for z in (trace,retrace))
        if t.shape!=(1024,) or r.shape!=t.shape or not np.isfinite(t).all() or not np.isfinite(r).all():
            raise ValueError('Expected two finite 1024-column rows')
        if not 0<=ps40_score<=1:
            raise ValueError('PS40 score must be in [0,1]')
        x = .5*(t+r)
        self.y += 1
        self.width = 7 if self.p==1 else 2
        if y<103:
            v = t-r
            self.noise.append(np.median(abs(v-np.median(v)))*1.04836)
            if y==102:
                sig = np.maximum(.02,np.median(self.noise))
                self.margin = max(.045,2.25*sig/np.sqrt(self.width))
        if self.low:
            self.low = bool(np.ptp(ndi.uniform_filter1d(x,4)[10:-10:2])<10.)
        jump = self.low and self._jump(y,x)
        self.block.append(x)
        if len(self.block)%16==0:
            self.band = max(self.band, band_fraction(self.block[-16:],self.p))
        corr = False
        if len(self.block)==32:
            if self.low and self.p==5:
                self.echos.append(correlations(self.block))
                if y>=103:
                    ss = np.sort(np.concatenate(self.echos),axis=0)[3:9].mean(0)
                    corr = bool(ss.max()>=.18)
            self.block.clear()
        pair = self.band<.41 and self.peak.step(y,x)
        self.flags = (jump and self.p==1,jump and self.p==5,pair,corr)
        if y<103:
            self.flags = (False,)*4
        return max(float(ps40_score), .90 if any(self.flags) else 0.)
