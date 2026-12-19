"""Exploratory comparison with the same models before optimization."""
from evaluate import *
from tables import metrics, group
from model import init
from schedule import LABELS
@torch.inference_mode()
def run():
    rows=[]; effects=[]
    device='cuda' if torch.cuda.is_available() else 'cpu'
    for seed in SEEDS:
        p=init(seed,device)
        w=torch.zeros(M,L,3,device=device).softmax(-1)
        x,y,q,g=[torch.as_tensor(a,device=device) for a in sample(seed)]
        b=len(q)
        state=None
        for j in range(T0):
            state=advance(p,expand(x[:,:,j].reshape(-1,T)),w,state)
        prompt=expand(q.repeat(2,1,1).reshape(-1,3))
        with np.load(f'runs/eval_{seed}_{STEPS[-1]}.npz') as f:
            for d in range(33):
                if d in DELAYS:
                    z=advance(p,prompt,w,state.repeat_interleave(2,2),read=True).reshape(M,2,b,2,V)
                    assert torch.equal(z[:3],z[3:])
                    pick=lambda idx:z.gather(-1,idx[...,None].expand(*z.shape[:-1],1)).squeeze(-1)
                    pred=z.argmax(-1).cpu().numpy()
                    margin=(pick(y)-pick(y.flip(0))).cpu().numpy()
                    base=metrics(pred,margin,y.cpu().numpy())
                    k=DELAYS.index(d)
                    trained=metrics(f['pred'][k],f['margin'][k],f['y'])
                    for i,label in enumerate(LABELS):
                        ID=dict(seed=seed,method=label,delay=d)
                        keys=['D','related','forced','margin','joint']
                        rows.append(dict(**ID,**{key:base[key][i].mean() for key in keys}))
                        effects.append(dict(**ID,**{key:(trained[key][i]-base[key][i]).mean() for key in keys}))
                if d<32:state=advance(p,expand(g[:,d].repeat(2,1)),w,state)
    group('initial',rows,['method','delay'])
    group('learned',effects,['method','delay'])
if __name__=='__main__':run()
