import sys,json,hashlib,collections,time
from pathlib import Path
sys.path.insert(0,sys.argv[1]+'/code')
import numpy as np
from evaluation.row_container import open_rows
U=Path(sys.argv[1]); t=time.time()
def one(job):
    split,e=job
    f=U/'data/gated'/split/e['file']
    ok=hashlib.sha256(f.read_bytes()).hexdigest()==e['sha256']
    with open_rows(f,e) as r:
        ny,nx=r.shape; finite=True; n=0
        for _ in range(ny):
            y,a,b=r.next_line(); finite&=bool(np.isfinite(a).all() and np.isfinite(b).all()); n+=1
            r.submit(y,(0.0,[1,0,0,0,0]))
    return ok,(ny,nx),str(a.dtype),finite,n
from concurrent.futures import ProcessPoolExecutor
if __name__=='__main__':
    ids={}
    for split in ('train','val'):
        g=json.loads((U/f'data/gated/{split}/manifest.json').read_text())
        l=json.loads((U/f'data/release/{split}/manifest_{split}.json').read_text())
        with ProcessPoolExecutor(4) as p: res=list(p.map(one,[(split,e) for e in g]))
        C=collections.Counter
        print('==',split,len(g),'gated',len(l),'labels','files',len(list((U/'data/gated'/split).glob('*.afmr'))))
        print(' hash ok',sum(r[0] for r in res),'shapes',C(r[1] for r in res),'dtype',C(r[2] for r in res),'finite',all(r[3] for r in res),'rows',C(r[4] for r in res))
        print(' ids match',[e['scan_id'] for e in g]==[e['scan_id'] for e in l])
        print(' class',sorted(C(e['degradation_class'] for e in l).items()))
        print(' class x pitch',sorted(C((e['degradation_class'],e['pixel_size_nm']) for e in l).items()))
        for c in range(5):
            o=[e['onset_line'] for e in l if e['degradation_class']==c]; print('  onset class',c,min(o),max(o))
        print(' detach',C(e['detach_line'] for e in l),'angle',C(e['scan_angle_deg'] for e in l))
        print(' source',C(e['sample_source'] for e in l)); print(' category',C(e['sample_category'] for e in l))
        print(' label keys',sorted(set().union(*l)))
        print(' tip_params keys',{c:sorted(set().union(*[e['tip_params'] for e in l if e['degradation_class']==c])) for c in range(5)})
        for e in l: ids[e['scan_id']]=(e.get('surface_sha256'),split)
        meta=['pixel_size_nm','fov_nm','sample_source','sample_category']
        print(' meta consistent',all(all(a[k]==b[k] for k in meta) for a,b in zip(g,l)))
    h=collections.defaultdict(set)
    for s,(sh,sp) in ids.items(): h[sh].add(sp)
    print('surfaces shared across splits',sum(len(v)>1 for v in h.values()),'unique',len(h),'of',len(ids))
    print('secs',round(time.time()-t,1))
