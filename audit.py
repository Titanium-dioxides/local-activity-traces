"""NumPy-only independent primary analysis from saved integer predictions."""
from pathlib import Path
from hashlib import sha256
from itertools import product
import numpy as np
import csv,json

def check(path,digest):
    assert sha256(Path(path).read_bytes()).hexdigest()==digest,path

def run():
    for f in [Path('plan.json'),*Path('runs').glob('done_*.json')]:
        for name,digest in json.loads(f.read_text()).items():
            check(name,digest)
    for line in Path('eval.sha256').read_text().splitlines():
        digest,name=line.split()
        check(name,digest)
    differences=[]
    reports=list(csv.DictReader(open('primary.csv')))
    assert len(reports)==1
    rep=reports[0]
    for seed in range(89101,89107):
        with np.load('runs/eval_%d_36864.npz'%seed) as z:
            y=z['y']
            assert y.shape==(2,576,2)
            assert np.array_equal(y[0,:,::-1],y[1])
            assert (y[...,0]!=y[...,1]).all()
            scores=[]
            for i in (2,5):
                p=z['pred'][4,i]
                assert p.shape==y.shape
                value=np.where(p==y,1,np.where(p==y[...,::-1],-1,0))
                scores.append(value.mean())
            delta=scores[1]-scores[0]
            assert abs(delta-float(rep[str(seed)]))<1e-12
            differences.append(delta)
            print(seed,'IID %.4f  Gap %.4f  Change %+.4f pp'%(100*scores[0],100*scores[1],100*delta))
    v=np.array(differences)
    half=2.570581836*v.std(ddof=1)/np.sqrt(6)
    p=sum(abs(np.dot(v,s))>=abs(v.sum())-1e-12 for s in product((-1,1),repeat=6))/64
    for key,value in zip(('mean','lo','hi','flip_p'),(v.mean(),v.mean()-half,v.mean()+half,p)):
        assert abs(float(rep[key])-value)<1e-12
    print('Paired difference %.4f pp, 95%% interval [%.4f, %.4f], sign-flip p %.4f'%
          (100*v.mean(),100*(v.mean()-half),100*(v.mean()+half),p))
if __name__=='__main__':run()
