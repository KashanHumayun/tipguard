"""NumPy check for the raw-row rule and an optional paired CV from locally supplied support rows."""
import argparse,csv,json
from pathlib import Path
import numpy as np
from prime05 import Prime05,predict
from seam40 import Seam40

def batch_support(trace,retrace):
    t,r=[np.asarray(z,dtype=np.float32) for z in (trace,retrace)]
    adj=np.median(t-r,axis=1,keepdims=True)
    h=np.minimum(t-adj*.5,r+adj*.5).astype(np.float64)
    d=np.diff(h,axis=0)
    d-=np.median(d,axis=1,keepdims=True)
    bound=np.maximum.reduce([abs(d[:-4]),abs(d[1:-3]),abs(d[3:-1]),abs(d[4:])])
    out=np.zeros(len(t))
    out[5:]=np.clip(d[2:-2]-1.25*bound-.2,0.,1.).sum(1)
    out[:105]=0.
    return out

def merge(p,s):
    return np.maximum(p,np.where(s>=40.,s/(s+10.),0.))

def test():
    rng=np.random.default_rng(26)
    for start in [103,470,1021]:
        t=rng.normal(0,.02,(1024,256)).astype('f4')
        t[start:,40:110]+=3
        r=t+rng.normal(0,.02,t.shape).astype('f4')
        b,g=rng.normal(-2,1,(2,1024))
        b[700:]+=7.
        b1=Prime05()
        f=Seam40()
        sup=[]; live=[]
        for i in range(len(t)):
            live.append(f.step(i,t[i],r[i],b1.step(i,b[i],g[i])))
            sup.append(f.support)
        s=batch_support(t,r)
        assert np.array_equal(s,sup) and np.flatnonzero(s>=40)[0]==start+2
        assert np.allclose(live,merge(predict(b,g),s),rtol=0.,atol=1.e-12)
        for k in (103,105,106,400,701,1023):
            assert np.array_equal(s[:k],batch_support(t[:k],r[:k]))
    print('Timing, truncated prefixes and stream equivalence passed.')

def score(p,c,y,fold,far):
    trig=np.full(len(c),-1)
    for f in np.unique(fold):
        h=fold==f
        peaks=np.sort(p[(~h)&(c==0)].max(1))[::-1]
        tau=np.nextafter(peaks[int(np.floor(far*len(peaks)+1.e-12))],np.inf)
        ok=p[h]>=tau
        trig[h]=np.where(ok.any(1),ok.argmax(1),-1)
    bad=c>0
    loss=np.where(trig>=y,trig-y,1024-y)[bad]
    return loss,dict(mean=float(loss.mean()),median=float(np.median(loss)),
      counts=[int(np.sum(mask)) for mask in [(~bad)&(trig>=0),bad&(trig>=y),bad&(trig>=0)&(trig<y),bad&(trig<0)]])

def compare(dev,feat,analytic):
    with open(dev/'meta/train_scans.csv',newline='') as f: rows=list(csv.DictReader(f))
    z=np.load(dev/'data/train.npz',allow_pickle=False)
    assert np.array_equal(z['scan_id'],[r['scan_id'] for r in rows])
    keep=np.array([r['sample_source']=='analytic' or not analytic for r in rows])
    target=z['scan_id'][keep]
    assert len(target)==(132 if analytic else 150)
    s=np.load(feat,allow_pickle=False)
    pos={str(k):i for i,k in enumerate(s['scan_id'])}
    assert len(pos)==len(s['scan_id']) and set(target)<=set(pos)
    v=np.asarray(s['support'],dtype='f8')[[pos[k] for k in target]]
    assert v.shape==(len(target),1024) and np.isfinite(v).all() and (v>=0).all() and (v[:,:105]==0.).all()
    base=predict(z['bagD_llr'][keep],z['gru_llr'][keep])
    c,y,f=[np.array([int(float(r[k] or -1)) for r in rows])[keep] for k in ['degradation_class','onset_line','cv_fold']]
    for far in [.05,0.]:
        obs={};losses={}
        for name,p in [('fusion',z['fusion_p_deg'][keep]),('prime05',base),('combined',merge(base,v))]:
            losses[name],obs[name]=score(p,c,y,f,far)
        d=losses['combined']-losses['prime05']
        rng=np.random.default_rng(2026121722)
        print(json.dumps(dict(far=far,scans=len(c),scores=obs,delta=d.mean(),
             paired_fixed_tau_95=np.percentile(rng.choice(d,(4000,len(d))).mean(1),[2.5,97.5]).tolist()),indent=2))
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--dev',type=Path);ap.add_argument('--support',type=Path)
    ap.add_argument('--analytic-only',action='store_true');args=ap.parse_args()
    test()
    if args.dev or args.support:
        if not (args.dev and args.support):ap.error('Provide both --dev and --support.')
        compare(args.dev,args.support,args.analytic_only)
