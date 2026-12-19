"""Post hoc rate swaps in the final checkpoints. Each intervention occurs at read time."""
from evaluate import *
from tables import metrics,group
from schedule import LABELS
@torch.inference_mode()
def run():
    rows=[]
    device='cuda' if torch.cuda.is_available() else 'cpu'
    for seed in SEEDS:
        age=STEPS[-1]
        with np.load(f'runs/net_{seed}_{age}.npz') as f:
            p=[torch.as_tensor(f[f'w{i}'],device=device) for i in range(15)]
            w=torch.as_tensor(f['weights'],device=device)
        before=fingerprint(p,w)
        x,y,q,g=[torch.as_tensor(a,device=device) for a in sample(seed)]
        b=len(q)
        prompt=expand(q.repeat(2,1,1).reshape(-1,3))
        state=None
        with np.load(f'runs/eval_{seed}_{age}.npz') as f:
            assert before==str(f['digest'])
            for j in range(T0):
                state=advance(p,expand(x[:,:,j].reshape(-1,T)),w,state)
            for d in range(33):
                if d in (0,2,8,16,32):
                    for k,tag in enumerate(('fast','mid','slow','full')):
                        s=state.clone()
                        if k<3:s[:,:,:,k]=state[:,:,:,k].roll(b,2)
                        z=advance(p,prompt,w,s.repeat_interleave(2,2),read=True).reshape(M,2,b,2,V)
                        pick=lambda idx:z.gather(-1,idx[...,None].expand(*z.shape[:-1],1)).squeeze(-1)
                        pr=z.argmax(-1).cpu().numpy()
                        margin=(pick(y)-pick(y.flip(0))).cpu().numpy()
                        if k==3:
                            assert np.array_equal(pr,f['pred'][DELAYS.index(d)])
                            assert np.allclose(margin,f['margin'][DELAYS.index(d)],atol=1e-5)
                        m=metrics(pr,margin,y.cpu().numpy())
                        for i,label in enumerate(LABELS):
                            rows.append(dict(seed=seed,method=label,delay=d,swap=tag,
                                    **{key:m[key][i].mean() for key in ['D','forced','margin','joint']}))
                if d<32:state=advance(p,expand(g[:,d].repeat(2,1)),w,state)
        assert before==fingerprint(p,w)
    data=group('rates',rows,['method','delay','swap'])
    diff=[]
    for r in rows:
        if r['swap']=='full':continue
        ref=data[r['method'],r['delay'],'full'][SEEDS.index(r['seed'])]
        diff.append({k:ref[k]-v if k in ('D','forced','margin','joint') else v for k,v in r.items()})
    group('rate_effects',diff,['method','delay','swap'])
if __name__=='__main__':run()
