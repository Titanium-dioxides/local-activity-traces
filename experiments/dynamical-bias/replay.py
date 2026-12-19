"""Independent CPU replay of the two mixed arms. Run from this directory."""
import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["MKL_NUM_THREADS"]="1"
import csv
from pathlib import Path
import numpy as np
from scipy.special import erf, softmax
from capacity_audit import stats

def norm(x):
    u=x-x.mean(-1,keepdims=True)
    return u/np.sqrt((u*u).mean(-1,keepdims=True)+1e-5)

def layer(x,p,i):
    qkv,o,u,v=p[3+4*i:7+4*i]
    n,t,_=x.shape
    q,k,w=(norm(x)@qkv).reshape(n,t,3,2,32).transpose(2,0,3,1,4)
    logits=(q@k.swapaxes(-1,-2))/np.sqrt(32.)
    logits[:,:,np.triu_indices(t,1)[0],np.triu_indices(t,1)[1]]=-np.inf
    z=(softmax(logits,axis=-1)@w).transpose(0,2,1,3).reshape(n,t,64)
    h=x+z@o
    f=norm(h)@u
    return h,.5*f*(1+erf(f/np.sqrt(2.))),v

def read(p,z):
    e=np.array([[0,1,17,i] for i in (23,24,25)])
    h,f,v=layer(p[1][e]+p[0],p,0)
    gate=(f[:,-1,0::2]>f[:,-1,1::2]).reshape(3,48,2)
    a=z.reshape(len(z),96).clip(-1,1)
    gain=1+.95*np.stack([a,-a],-1).reshape(len(z),1,192)
    y=h[0,:3]+(gain*f[0,:3])@v
    for i in (1,2):
        y,b,w=layer(y,p,i)
        y=y+b@w
    logits=norm(y[:,-1])@p[2][:,:10]
    return gate,np.stack([q.argmax(1) for q in np.split(logits,[2,4,8],axis=1)],1)

def scenes(seed,fresh):
    rng=np.random.default_rng(seed+(836515 if fresh else 193400))
    width=256 if fresh else 1024
    u,v=[rng.integers(0,3,(384,width),dtype=np.int8)[:,:256] for _ in range(2)]
    v[:,:2]=[0,1]
    w=v.copy()
    w[:,:2]=[1,0]
    x=np.concatenate((u,v,w))
    a,b=(x==0).sum(1),(x==1).sum(1)
    order=np.zeros(len(x),int)
    odd=np.zeros(len(x),bool)
    for t in x.T:
        order ^= (t==1)&odd
        odd ^= t==0
    assert (order[384:768]!=order[768:]).all()
    return x,np.stack([a>b,a%2,a%4,order],1)

def state(x,g):
    # Counts suffice for the two commuting blocks. Replay the third event by event.
    cnt=np.stack([(x==t).sum(1) for t in range(3)],1)
    z=np.tile([.625,.25],(len(x),48,1))
    z[:,:16,0]+=cnt@(g[:,:16,0]-g[:,:16,1])/32.
    z[:,16:32]*=1-2*((cnt@g[:,16:32].reshape(3,32)).reshape(-1,16,2)%2)
    u,v=z[:,32:].transpose(2,0,1)
    for t in x.T:
        a,b=g[t,32:].transpose(2,0,1)
        r=u*(1-2*a)
        u,v=np.where(b,v,r),np.where(b,r,v)
    z[:,32:,0],z[:,32:,1]=u,v
    return z

def both(pred,y):
    return (pred[384:]==y[384:,3]).reshape(2,384).all(0).mean()

def run():
    rows,checks=[],[]
    for seed in range(92601,92610):
        with np.load(Path('data')/f'{seed}.npz') as f:
            data=dict(f)
        assert np.array_equal(data['g'][1],data['g512'][1])
        for stage,key,pkey in [(512,'g512','pred512'),(1536,'g','pred'),(4096,'pure_g','pure_pred')]:
            for j,g in enumerate(data[key]):
                d,c,s=stats(g[:,32:] if stage!=4096 else g)
                p=data[pkey][j]
                if p.ndim==2:p=p[:,3]
                checks.append(dict(seed=seed,step=stage,arm=j,distinct=d,ceiling=c,single=s,
                                   both=both(p,data['label'])))
        for fresh in (False,True):
            x,y=scenes(seed,fresh)
            if not fresh:np.testing.assert_array_equal(y,data['label'])
            for b,g in enumerate(data['g']):
                z=state(x,g)
                for a in (0,1):
                    p=[data[f'w{i}'][a].astype(float) for i in range(15)]
                    gates,out=read(p,z)
                    if a==0:np.testing.assert_array_equal(gates,data['g'][0])
                    err=-1
                    if not fresh and (b==a or b==1):
                        ref=data['pred' if b==a else 'rewind'][a]
                        err=int((ref!=out).sum())
                        assert err<=2,(seed,a,b,err)
                    rows.append(dict(seed=seed,streams='fresh' if fresh else 'original',
                                     reader=a,gate=b,both=both(out[:,3],y),
                                     order=(out[:384,3]==y[:384,3]).mean(),
                                     more=(out[:384,0]==y[:384,0]).mean(),mismatches=err))
    for name,items in [('crossed.csv',rows),('capacity.csv',checks)]:
        with open(name,'w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(items[0]))
            w.writeheader()
            w.writerows(items)
    print('Archived decision mismatches',sum(max(0,r['mismatches']) for r in rows))
    for streams in ('original','fresh'):
        for a in range(2):
            for b in range(2):
                x=[r for r in rows if (r['streams'],r['reader'],r['gate'])==(streams,a,b)]
                print(streams,a,b,*[round(100*np.mean([r[k] for r in x]),3) for k in ('both','order','more')])

if __name__=='__main__':
    run()
