"""CPU verification and summaries for the matched training schedules."""
from schedule import *
from cases import sample,NPAIR
from stories import KINDS
from run import hashes
from pathlib import Path
import itertools,hashlib,json,csv,sys
folder=Path('runs')
DELAYS=(0,2,8,16,32)
TAGS=('full','exchange_edge','exchange_node','erase_edge','reset','exchange_all')
def save(name,rows):
    with open(name+'.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
def ci(v):
    x=np.array(v,dtype=float)
    assert len(x)==6 and np.isfinite(x).all()
    err=2.570581836*x.std(ddof=1)/np.sqrt(len(x))
    return dict(mean=x.mean(),lo=x.mean()-err,hi=x.mean()+err,positive=int((x>0).sum()))
def exposure(a):
    # Count occasions where BOTH latest locations are known, different, and old.
    from stories import R
    n=a.shape[0]
    ix=np.arange(n)
    person=(a[:,:,1]!=a[:,:,1].min(1,keepdims=True)).astype(int)
    kind=(a[:,:,2]-R)//2
    city=a[:,:,3]
    time=np.full((n,3),-1,int)
    loc=np.full((n,3,2),-1,int)
    delays=np.array([0,8,16,32])
    tally=np.zeros(len(delays),int)
    for j in range(S):
        t=kind[:,j]
        prev=loc[ix,t]
        both=(prev.min(1)>=0)&(prev[:,0]!=prev[:,1])
        g=j-time[ix,t]-1
        tally+=np.sum((g[:,None]>=delays)&both[:,None],axis=0)
        time[ix,t]=j
        loc[ix,t,person[:,j]]=city[:,j]
    return tally

def verify(s,full):
    files=json.loads((folder/f'done_{s}.json').read_text())
    assert len(files)==4 and hashes(files)==files
    with np.load(folder/f'train_{s}.npz') as t:
        assert np.isfinite(t['trace']).all() and np.isfinite(t['gates']).all()
        assert not t['gates'][:5,:,:,1].any()
        gates=t['gates']
        if full:
            x=streams(s,STEPS[-1])
            assert hashlib.sha256(x.tobytes()).hexdigest()==str(t['data'])
    if full:
        for d,key in enumerate(['iid','gap']):
            a=x[:,d].reshape(-1,S,5)
            count=exposure(a)
            yield dict(seed=s,schedule=key,total=len(a)*S,eligible=count[0],gap8=count[1],gap16=count[2],gap32=count[3])
    y=sample(s)[1]
    for age in STEPS:
        with np.load(folder/f'net_{s}_{age}.npz') as net,np.load(folder/f'eval_{s}_{age}.npz') as z:
            assert np.allclose(gates[age//256-1,:,:,2:5],z['weights'])
            assert np.array_equal(y,z['y'])
            raw=b''.join(net[f'w{i}'].tobytes() for i in range(15))+net['weights'].tobytes()
            assert str(z['digest'])==hashlib.sha256(raw).hexdigest()
            assert np.array_equal(net['weights'],z['weights'])
            assert np.array_equal(z['pred'][0],z['ordinary'][0])
            if age==STEPS[-1]:
                a=z['control']
                assert np.array_equal(a[:,0],z['pred'])
                assert np.array_equal(a[:,-1],a[:,0,:,::-1])
                assert np.array_equal(a[:,4,:,0],a[:,4,:,1])

def metrics(pr,logits,y):
    # shape model x world x topic x cases x actor
    assert np.isfinite(logits).all()
    p=pr.reshape(6,2,3,NPAIR,2)
    labels=y.reshape(2,3,NPAIR,2)
    correct=p==labels
    wrong=p==labels[::-1]
    assert not (correct&wrong).any()
    D=correct.astype(float)-wrong
    same=p[...,0]==p[...,1]
    assert np.all(D.sum(-1)[same]==0)
    joint=correct.all(-1)
    rev=wrong.all(-1)
    joint_margin=logits.reshape(6,2,3,NPAIR,2).astype(float).mean((1,4))
    return dict(acc=correct.mean((1,3,4)),wrong=wrong.mean((1,3,4)),
          D=D.mean((1,3,4)),related=(correct|wrong).mean((1,3,4)),same=same.mean((1,3)),
          joint=joint.mean((1,3)),reverse=rev.mean((1,3)),all4=joint.all(1).mean(-1),
          margin=joint_margin.mean(-1),forced=((joint_margin>0)+.5*(joint_margin==0)).mean(-1))
def per_seed(s,age):
    with np.load(folder/f'eval_{s}_{age}.npz') as f:z=dict(f)
    rows=[];other=[];layers=[]
    for m,label in enumerate(LABELS):
        for k,held in enumerate(['iid','gap']):
            other.append(dict(seed=s,age=age,method=label,held=held,accuracy=z['acc'][m,k],nll=z['nll'][m,k]))
        for l in range(3):
            r=z['weights'][m,l]
            layers.append(dict(seed=s,age=age,method=label,layer=l+1,fast=r[0],mid=r[1],slow=r[2]))
    for j,d in enumerate(DELAYS):
        scenarios=[('collision','full',z['pred'][j],z['margin'][j]),
                   ('ordinary','full',z['ordinary'][j],z['ordinary_margin'][j])]
        if age==STEPS[-1]:
            scenarios.extend(('collision',tag,z['control'][j,i],z['altmargin'][j,i]) for i,tag in enumerate(TAGS) if i)
        for suffix,tag,p,margin in scenarios:
            out=metrics(p,margin,z['y'])
            for m,label in enumerate(LABELS):
                if label.endswith('node') and tag in ['exchange_node','exchange_edge','erase_edge']:continue
                for k,kind in enumerate([*KINDS,'all']):
                    rows.append(dict(seed=s,age=age,method=label,suffix=suffix,test=tag,kind=kind,delay=d,
                         **{name:v[m,k] if k<3 else v[m].mean() for name,v in out.items()}))
    return rows,other,layers
def group(name,rows,keys):
    save(name+'_seeds',rows)
    cols=list(rows[0])[len(keys)+1:]
    data={}
    for r in rows:data.setdefault(tuple(r[k] for k in keys),[]).append(r)
    report=[]
    for k,rr in data.items():
        assert [u['seed'] for u in rr]==list(SEEDS)
        for col in cols:report.append(dict(**dict(zip(keys,k)),metric=col,**ci([r[col] for r in rr])))
    save(name,report)
    return data
def main():
    locked=json.load(open('plan.json'))
    assert hashes(locked)==locked
    tables=[[],[],[]];counts=[]
    for seed in SEEDS:
        counts.extend(verify(seed,'--full' in sys.argv))
        for age in STEPS:
            for a,b in zip(tables,per_seed(seed,age)):a.extend(b)
    if counts:save('exposure',counts)
    data=group('performance',tables[0],['age','method','suffix','test','kind','delay'])
    group('streams',tables[1],['age','method','held'])
    group('mix',tables[2],['age','method','layer'])
    delta=[]
    for d in DELAYS:
        for suf in ['ordinary','collision']:
            for metric in ['D','related','same','joint','all4','forced','margin']:
                def v(label,test='full',age=STEPS[-1]):
                    return np.array([r[metric] for r in data[age,label,suf,test,'all',d]])
                a,b=v('gap_linked'),v('iid_linked')
                pairs=dict(schedule=a-b,vs_node=a-v('gap_node'),vs_marginal=a-v('gap_marginal'),
                           iid_vs_node=b-v('iid_node'),iid_vs_marginal=b-v('iid_marginal'),
                           interaction=(a-b)-(v('gap_node')-v('iid_node')),late=a-v('gap_linked',age=24576))
                if suf=='collision':
                    for key in TAGS[1:]:
                        pairs[key]=a-v('gap_linked',key)
                        pairs['iid_'+key]=b-v('iid_linked',key)
                for tag,x in pairs.items():
                    row=dict(delay=d,suffix=suf,metric=metric,contrast=tag,**ci(x))
                    if (d,suf,metric,tag)==(32,'collision','D','schedule'):
                        flips=np.array(list(itertools.product([-1,1],repeat=6)))
                        p=(np.abs((flips*x).sum(1))>=abs(x.sum())-1e-12).mean()
                        save('primary',[dict(**row,flip_p=p,**{str(s):v0 for s,v0 in zip(SEEDS,x)})])
                        print('primary',row,'flips',p)
                    delta.append(row)
    save('paired',delta)
    print('verified',len(tables[0]),'cells')
if __name__=='__main__':main()
