"""Experimental fixed companion to Prime05 + Seam40. Requires aligned float32 heights in nm.
One instance per 1024 x 1024 scan. Uses row 0..102 for calibration. No file access.
"""
from collections import deque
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
        detected = False
        for col in k:
            fired = self._vote(y, int(col), float(z[col]))
            detected = detected or fired
        return detected

    def _vote(self,y,x,z):
        while self.recent and self.recent[0][0] < y-41/self.p:
            self.recent.popleft()
        fired = False
        for yr,xr,zr in self.recent:
            a,b,c = y-yr,x-xr,z-zr
            if abs(c)>=3.6 or not 5<=self.p*np.hypot(a,b)<42:
                continue
            votes = 1.
            for a0,b0,c0,y0,x0 in self.ballots:
                if abs(y0-y)*self.p<8 and abs(x0-x)*self.p<8:
                    continue
                err = min((a-a0)**2+(b-b0)**2,(a+a0)**2+(b+b0)**2)
                sig = 1.6 if self.p == 1 else .9
                votes += np.exp(-.5*err/sig**2-.5*((abs(c)-abs(c0))/.62)**2)
                if votes>=2.5:
                    fired = True
                    break
            self.ballots.append((a,b,c,y,x))
        self.recent.append((y,x,z))
        return fired

class Sharpness:
    """Compare curvature power to gradient power across the two channels."""
    def __init__(self,p):
        self.p = p
        self.xy = deque(maxlen=5)
        self.acc = np.zeros(3)
        self.history = deque([self.acc.copy()],maxlen=16)
        self.ref = []
        self.level = 0.
        self.dips = deque(maxlen=4)

    def _value(self,k):
        north,center,south = self.xy[-2*k-1][:,k:-k],self.xy[-k-1][:,k:-k],self.xy[-1][:,k:-k]
        east = self.xy[-k-1][:,2*k:]
        west = self.xy[-k-1][:,:-2*k]
        lap = north+south+east+west-4*center
        a,b = north-center,west-center
        return float((lap[0]*lap[1]).sum()),float((a[0]*a[1]).sum()+(b[0]*b[1]).sum())

    def step(self,y,t,r):
        pair = np.stack((t,r))
        self.xy.append(pair-np.median(pair,axis=1,keepdims=True))
        num,den = self._value(2) if y>=4 else (0.,0.)
        gradient = den
        if self.p == 5:
            num,den = self._value(1) if y>=2 else (0.,0.)
        self.acc += (num,den,gradient)
        top,bottom,grad = self.acc-self.history[0]
        self.history.append(self.acc.copy())
        useful = (grad>480 and bottom>96 and top>0)
        ratio = top/max(bottom,1.e-3)
        if 24 <= y <= 102 and useful:
            self.ref.append(ratio)
        if y == 102 and len(self.ref)>=32:
            self.level = np.median(self.ref)
        gap = .42 if self.p == 1 else .29
        self.dips.append(y>=103 and useful and ratio<(1-gap)*self.level)
        return sum(self.dips)>=3

class RowExtension:
    """Use one new instance per scan. Call for every row including the clean reference."""
    def __init__(self,pixel_size_nm):
        if pixel_size_nm not in (1,5):
            raise ValueError('This rule was tested only at 1 and 5 nm/px.')
        self.p = pixel_size_nm
        self.beading = PeakPairs(self.p)
        self.sharp = Sharpness(self.p)
        self.next_y = 0
        self.low = True
        self.previous = None
        self.slopes = deque(maxlen=5)
        self.flags = (False,False,False)

    def _jump(self,y,t,r):
        if self.p!=1:
            return False
        off = np.median(t-r,keepdims=True)
        h = np.minimum(t-.5*off,r+.5*off).astype('f8')
        if self.previous is not None:
            dy = h-self.previous
            self.slopes.append(ndi.uniform_filter1d(dy-np.median(dy),11))
        self.previous = h
        if y<105:
            return False
        a,b,c,d,e = self.slopes
        lim = np.maximum.reduce([abs(a),abs(b),abs(d),abs(e)])
        strength = np.maximum(0.,c-.5*(b+d)-1.25*lim-.09).sum()
        return bool(strength>5.)

    def step(self,y,row_trace,row_retrace,parent_score):
        if y!=self.next_y or y>=1024:
            raise ValueError(f'Expected row {self.next_y}, got {y}')
        t,r = (np.asarray(z,dtype='f4') for z in (row_trace,row_retrace))
        if t.shape!=(1024,) or r.shape!=t.shape or not np.isfinite(t).all() or not np.isfinite(r).all() or not 0<=parent_score<=1:
            raise ValueError('Expected finite aligned 1024-column rows and a score in [0,1].')
        self.next_y += 1
        x = .5*(t+r)
        if self.low and y>=5:
            self.low = bool(np.ptp(ndi.uniform_filter1d(x,4)[10:-10:2])<10.)
        bead = self.beading.step(y,x)
        jump = self.low and self._jump(y,t,r)
        blur = self.low and self.sharp.step(y,t,r)
        self.flags = (jump,bead,blur)
        if y<103:
            return 0.
        return max(float(parent_score),.90 if any(self.flags) else 0.)
