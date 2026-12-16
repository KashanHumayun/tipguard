"""One-scan streaming test and optional paired training CV from cached raw flags."""
from pathlib import Path
import numpy as np
from row_extension import RowExtension
import argparse, csv
from prime05 import predict

def flags_for_scan(trace,retrace,pitch):
    """Call on local training caches only. The detector itself must always stream step()."""
    model=RowExtension(float(pitch))
    flags=np.empty((1024,3),bool)
    for y in range(1024):
        model.step(y,trace[y],retrace[y],0.)
        flags[y]=model.flags
    return flags

def self_test():
    rng=np.random.default_rng(99)
    for pitch in (1,5):
        clean=rng.normal(0,.01,(1024,1024)).astype('f4')
        z=clean.copy()
        z[210:,50:230]+=2.
        flags=flags_for_scan(z,z,pitch)
        assert not flags[:103].any() and not flags[:105,0].any()
        if pitch==1:
            assert flags[212,0] and not flags[:212,0].any()
        detector=RowExtension(pitch)
        for y in range(240):
            q=detector.step(y,z[y],z[y],.0 if y<103 else .41)
            assert np.array_equal(detector.flags,flags[y])
            assert q==(.0 if y<103 else .90 if flags[y].any() else .41)
    print('Warm-up and causal row tests passed.')

def main(dev,cache,analytic):
    raw=np.load(cache,allow_pickle=False)
    z=np.load(dev/'data/train.npz',allow_pickle=False)
    rows=list(csv.DictReader(open(dev/'meta/train_scans.csv')))
    assert np.array_equal(z['scan_id'],[r['scan_id'] for r in rows])
    keep=np.array([r['sample_source']=='analytic' or not analytic for r in rows])
    ids=z['scan_id'][keep]
    assert len(ids)==(132 if analytic else 150)
    pos={str(x):i for i,x in enumerate(raw['scan_id'])}
    assert len(pos)==len(raw['scan_id']) and set(ids)<=set(pos)
    index=[pos[k] for k in ids]
    f=raw['flags'][index];s=raw['support'][index]
    assert f.dtype==np.bool_ and f.shape==(len(ids),1024,3)
    assert not f[:,:103].any() and not f[:,:105,0].any()
    assert s.shape==(len(ids),1024) and np.isfinite(s).all() and (s>=0).all() and (s[:,:105]==0).all()
    base=predict(z['bagD_llr'][keep],z['gru_llr'][keep])
    old=np.maximum(base,np.where(s>=40,s/(s+10),0.))
    c,y,fold=[np.array([int(float(r[k] or -1)) for r in rows])[keep] for k in ['degradation_class','onset_line','cv_fold']]
    for far in (.05,0.):
        for name,P in [('Fusion',z['fusion_p_deg'][keep]),('Prime05 + Seam40',old),
                       ('Extension',np.maximum(old,.9*f.any(2)))]:
            trig=np.full(len(c),-1)
            for k in np.unique(fold):
                v=fold==k
                cal=np.sort(P[(~v)&(c==0)].max(1))[::-1]
                tau=np.nextafter(cal[int(np.floor(far*len(cal)+1.e-12))],np.inf)
                yes=P[v]>=tau
                trig[v]=np.where(yes.any(1),yes.argmax(1),-1)
            loss=np.where(trig>=y,trig-y,1024-y)
            bad=c>0
            counts=[int(np.sum(m)) for m in ((~bad)&(trig>=0),bad&(trig>=y),bad&(trig>=0)&(trig<y),bad&(trig<0))]
            print(far,name,'mean',loss[bad].mean(),'median',np.median(loss[bad]),'FA/valid/early/missed',counts)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--dev',type=Path);ap.add_argument('--cache',type=Path)
    ap.add_argument('--analytic-only',action='store_true')
    args=ap.parse_args()
    self_test()
    if args.dev or args.cache:
        if not (args.dev and args.cache):ap.error('Provide --dev and --cache together')
        main(args.dev,args.cache,args.analytic_only)
