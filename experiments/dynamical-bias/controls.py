"""Rescore all 108 final models and independently replay 54 block interventions."""
from replay import np, csv, scenes, state, read, both
from pathlib import Path

names='ema shear rotation perpendicular oblique oblique_fixed mixed no_oblique no_shear no_perpendicular with_rotation mixed_fixed'.split()
with np.load('data/controls.npz') as f:
    controls=dict(f)
scores=[]
swaps=[]
for i in range(9):
    seed=92601+i
    with np.load(f'data/{seed}.npz') as f:
        p=[f[f'w{k}'][0].astype(float) for k in range(15)]
        g=f['g'][0]
        x,y=scenes(seed,False)
        np.testing.assert_array_equal(f['label'],y)
        np.testing.assert_array_equal(f['pred'],controls['pred'][i,[6,11]])
        np.testing.assert_array_equal(f['pure_pred'],controls['pred'][i,[4,5],:,3])
    for name,pred in zip(names,controls['pred'][i]):
        scores.append([seed,name,*((pred[:384]==y[:384]).mean(0)),both(pred[:,3],y)])
    z=state(x,g)
    for j in range(3):
        a=z.copy()
        sl=slice(16*j,16*j+16)
        a[:384,sl]=np.roll(z[:384,sl],1,axis=0)
        a[384:,sl]=np.roll(z[384:,sl],384,axis=0)
        _,pred=read(p,a)
        np.testing.assert_array_equal(pred[:384],controls['random'][i,j])
        np.testing.assert_array_equal(pred[384:,3],controls['paired'][i,j])
        swaps.append([seed,['shear','perpendicular','oblique'][j],
                      *((pred[:384]==y[:384]).mean(0)),(pred[384:,3]==y[384:,3]).mean()])
for file,rows,last in [('scores256',scores,'both'),('swaps256',swaps,'single_paired_accuracy')]:
    with open(file+'.csv','w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['seed','condition','more','parity','mod4','order',last])
        w.writerows(rows)
    for k in dict.fromkeys(r[1] for r in rows):
        print(file,k,(100*np.mean([r[2:] for r in rows if r[1]==k],axis=0)).round(3))

with open('crossed.csv') as f:
    rows=list(csv.DictReader(f))
for stream in ['original','fresh']:
    cols=[[float(r['both']) for r in rows if r['streams']==stream and
           r['reader']==r['gate']==str(a)] for a in (0,1)]
    d=100*(np.array(cols[0])-cols[1])
    rng=np.random.default_rng(18472)
    ci=np.percentile(rng.choice(d,(100000,9)).mean(1),[2.5,97.5])
    print(stream, 'paired difference in pp and bootstrap interval',d.mean(),ci)
    print('wins, ties, losses', (d>0).sum(),(d==0).sum(),(d<0).sum())
