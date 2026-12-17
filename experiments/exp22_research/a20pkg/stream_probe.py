"""Experimental causal score postprocessor for fresh research scans only.
Requires the frozen model's original input streams. Never updates any bundle."""
from pathlib import Path
import math,json
import numpy as np

def unpack_hgb(clf):
    trees=[]
    for group in clf._predictors:
        assert len(group)==1
        tree=group[0].nodes
        assert not np.any(tree['is_categorical'])
        trees.append([[int(z['feature_idx']),float(z['num_threshold']),int(z['left']),int(z['right']),
                       bool(z['is_leaf']),float(z['value'])] for z in tree])
    return {'bias':float(clf._baseline_prediction.item()),'trees':trees}

def predict_q(model,x):
    val=model['bias']
    for tree in model['trees']:
        i=0
        while True:
            k,th,left,right,leaf,score=tree[i]
            if leaf:
                val+=score
                break
            i=left if x[k]<=th else right
    return 1/(1+math.exp(-val))

def load_model(path):
    return json.loads(Path(path).read_text())

class Probe:
    """One instance per scan. Always return both policies for a paired fresh-set check."""
    def __init__(self,pitch,model):
        if pitch not in (1,5):raise ValueError('invalid pixel size')
        self.p=pitch
        self.model=model
        self.history=np.zeros((2,64))
        self.weak=0.
        self.index=-100
        self.next=0

    def step(self,y,b,g,prime,physical):
        if not (y==self.next and 0<=y<1024 and 0<=prime<=1 and 0<=physical<=1):
            raise ValueError('line number or scores invalid')
        self.next+=1
        if y>=103:
            if not (math.isfinite(b) and math.isfinite(g)):raise ValueError('evidence invalid')
            self.history[:,1:]=self.history[:,:-1].copy()
            self.history[:,0]=[b,g]
        if y-self.index>=16:self.weak=0.
        if physical>=.90:
            h=physical
            self.weak=0.
        elif self.weak>0 and (physical>0 or prime>=.25):
            h=max(self.weak,physical)
            self.weak=0.
        elif physical>0 and prime<.25:
            self.weak=physical
            self.index=y
            h=0.
        else:
            h=physical
        d=prime
        if prime>=.25:
            x=[self.p]
            for v in (self.history[0],self.history[1],self.history[1]-self.history[0]):
                a=v[:16]
                x.extend([v[0],v[:4].mean(),a.mean(),v.mean(),a.std(),v.std(),
                          a.mean()-v[16:32].mean(),(a>1).mean()])
            q=predict_q(self.model,x)
            d=prime/(prime+(1.-prime)*(1.+3.*(1.-q)))
        # First score defines the reference calibration for both policies.
        return max(h,d),max(h,d if d>=self.model['floor'] else 0.)
