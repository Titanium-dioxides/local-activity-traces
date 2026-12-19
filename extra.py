"""Exploratory analysis of logit assignment and within-topic regularity."""
from tables import *
def run():
    rows=[]
    for s in SEEDS:
        with np.load(folder/f'eval_{s}_{STEPS[-1]}.npz') as z:
            for key in ['margin','ordinary_margin']:
                g=z[key].astype(np.float64).reshape(len(DELAYS),6,2,3,NPAIR,2)
                for i,d in enumerate(DELAYS):
                    for j,m in enumerate(LABELS):
                        per=g[i,j].mean(-1)
                        joint=per.mean(0)
                        vote=lambda arr:((arr>0)+.5*(arr==0)).mean()
                        rows.append(dict(seed=s,method=m,delay=d,suffix=key,
                             single=vote(g[i,j]),one_world=vote(per),crossed=vote(joint),
                             robust=((joint>.01)+.5*(np.abs(joint)<=.01)).mean(),
                             tiny=(np.abs(joint)<=.01).mean(),median=np.median(joint),both=(per>0).all(0).mean()))
    group('contrast',rows,['method','delay','suffix'])
if __name__=='__main__':run()
