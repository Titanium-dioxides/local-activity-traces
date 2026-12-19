"""Frozen, event-at-a-time evaluation. No queries commit state."""
from pathlib import Path
import hashlib,sys,time
import torch
import torch.nn.functional as F
import numpy as np
from model import advance,M,L,H,V,T,S,R
from cases import sample,NPAIR,T0
from schedule import streams,SEEDS,STEPS
torch.backends.cuda.matmul.allow_tf32=False
torch.set_num_threads(1)
DELAYS=(0,2,8,16,32)
INTERVENTIONS=('full','exchange_edge','exchange_node','erase_edge','reset','exchange_all')
def expand(x):
    return x[None].expand(M,-1,-1)
def fingerprint(p,w):
    return hashlib.sha256(b''.join(k.cpu().numpy().tobytes() for k in p+[w])).hexdigest()
def ordinary(seed):
    # Negative-control suffix. The other predicates follow their own
    # transition rates. No candidate labels are used to construct it.
    from stories import P,O
    x,y,q,g=sample(seed)
    rng=np.random.default_rng(seed+391111)
    b=len(q)
    n=np.arange(b)
    focal=(q[:,0,2]-R)//2
    ids=q[:,:,1]
    val=rng.integers(O,O+16,size=(b,2,3))
    for i in range(T0):
        evt=x[0,:,i]
        who=(evt[:,1]==ids[:,1]).astype(int)
        kind=(evt[:,2]-R)//2
        val[n,who,kind]=evt[:,3]
    for i in range(32):
        who=rng.integers(2,size=b)
        kind=(focal+rng.integers(1,3,size=b))%3
        update=(rng.random(b)<P[kind])*rng.integers(1,16,size=b)
        val[n,who,kind]=(val[n,who,kind]-O+update)%16+O
        g[:,i,1]=ids[n,who]
        g[:,i,2]=R+2*kind+rng.integers(2,size=b)
        g[:,i,3]=val[n,who,kind]
    assert (((g[:,:,2]-R)//2)!=focal[:,None]).all()
    return g

@torch.inference_mode()
def test(seed,step,device):
    folder=Path('runs')
    with np.load(folder/f'net_{seed}_{step}.npz') as f:
        p=[torch.as_tensor(f[f'w{i}'],device=device) for i in range(15)]
        w=torch.as_tensor(f['weights'],device=device)
    before=fingerprint(p,w)
    assert not any(a.requires_grad for a in p+[w])
    x,y,q,g=[torch.as_tensor(a,device=device) for a in sample(seed)]
    b=len(q);initial=None
    for j in range(T0):
        initial=advance(p,expand(x[:,:,j].reshape(-1,T)),w,initial)
    prompt=expand(q.repeat(2,1,1).reshape(-1,3))
    def ask(state):
        return advance(p,prompt,w,state.repeat_interleave(2,2),read=True).reshape(M,2,b,2,V)
    def compact(z):
        assert torch.isfinite(z).all()
        pick=lambda idx:z.gather(-1,idx[...,None].expand(*z.shape[:-1],1)).squeeze(-1)
        return z.argmax(-1).cpu().numpy().astype('int16'),(pick(y)-pick(y.flip(0))).cpu().numpy()
    def play(suffix,probe):
        state=initial;main=[];alt=[]
        for t in range(33):
            if t in DELAYS:
                ref=state.clone()
                raw=ask(state)
                assert torch.equal(state,ref)
                main.append(raw)
                if probe:
                    swap=state.roll(b,2)
                    a,e=state.chunk(2,-1)
                    ra,re=swap.chunk(2,-1)
                    zero=ask(torch.zeros_like(state))
                    other=ask(swap)
                    assert torch.equal(zero[:,0],zero[:,1]) and torch.equal(raw.flip(1),other)
                    alt.append(torch.stack([raw,ask(torch.cat([a,re],-1)),ask(torch.cat([ra,e],-1)),
                                             ask(torch.cat([a,torch.zeros_like(e)],-1)),zero,other]))
            if t<32:
                state=advance(p,expand(suffix[:,t].repeat(2,1)),w,state)
        baseline=compact(torch.stack(main))
        controls=compact(torch.stack(alt)) if probe else (np.empty(0),np.empty(0))
        return (*baseline,*controls)
    pred,margin,control,alternate=play(g,step==STEPS[-1])
    extra,extra_margin,_,_=play(torch.as_tensor(ordinary(seed),device=device),False)
    assert (pred[0]==extra[0]).all()
    # A distinct sample of 384 complete scenes per schedule.
    stream=torch.as_tensor(streams(seed+311111,128).transpose(1,0,2,3,4).reshape(-1,S,5),device=device,dtype=torch.long)
    state=None;acc=[];ce=[]
    for j in range(S):
        z=advance(p,expand(stream[:,j,:3]),w,state,read=True)
        tgt=stream[:,j,3].expand(M,-1)
        acc.append((z.argmax(-1)==tgt).reshape(M,2,-1).float().mean(-1))
        ce.append(F.cross_entropy(z.reshape(-1,V),tgt.reshape(-1),reduction='none').reshape(M,2,-1).mean(-1))
        state=advance(p,expand(stream[:,j,:4]),w,state)
    assert before==fingerprint(p,w)
    np.savez_compressed(folder/f'eval_{seed}_{step}.npz',pred=pred,margin=margin,control=control,altmargin=alternate,
          ordinary=extra,ordinary_margin=extra_margin,y=y.cpu().numpy(),weights=w.cpu().numpy(),
          acc=torch.stack(acc).mean(0).cpu().numpy(),nll=torch.stack(ce).mean(0).cpu().numpy(),digest=before)
    print('scored',seed,step,flush=True)

if __name__=='__main__':
    pending={(s,t) for s in SEEDS for t in STEPS}
    while pending:
        for s,t in sorted(pending):
            path=Path(f'runs/net_{s}_{t}.npz')
            if not path.exists() or time.time()-path.stat().st_mtime<2:continue
            if not Path(f'runs/eval_{s}_{t}.npz').exists():test(s,t,'cuda' if torch.cuda.is_available() else 'cpu')
            pending.remove((s,t))
        if pending:time.sleep(6)
    print('complete')
