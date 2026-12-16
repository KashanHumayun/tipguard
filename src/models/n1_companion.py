"""Experimental reference correction for DT2. Replaces DT2 after the unchanged DT1 score."""
from collections import deque
import numpy as np
from src.models.dt2_companion import DT2

class Novelty:
    def __init__(self):
        self.slow=deque(maxlen=6)
        self.fast=deque(maxlen=4)
        self.s0=self.f0=0.
        self.s=self.f=0.
        self.original=(False,False)
        self.bases=(0.,0.)
    def push(self,y,e):
        self.fast.append(e)
        if y%32==31:self.slow.append(e.max(1))
        self.s=0.
        self.f=0.
        self.original=(False,False)
        if len(self.fast)==4:
            z=self.fast[-1].copy()
            for b in list(self.fast)[:3][::-1]:z+=b
            v=(z/4).max(1)
            self.f=float((v-.5*np.maximum(0,v[::-1])).max())
        if y<103:
            if len(self.slow)==3:self.s0=max(0.,float(np.mean(self.slow,axis=0).max()))
            self.f0=max(self.f0,self.f)
            self.bases=(self.s0,self.f0)
            return False,False
        if y%32==31 and len(self.slow)==6:
            self.s=float(np.mean(self.slow,axis=0).max())
        self.original=(self.s>=float(np.float32(.36)),self.f>=float(np.float32(.44)))
        return self.s-self.s0>=float(np.float32(.36)),self.f-self.f0>=float(np.float32(.44))

class N1(DT2):
    def __init__(self,pixel_size_nm):
        super().__init__(pixel_size_nm)
        self.acc=Novelty()
