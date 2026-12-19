"""Extract the two matched arms per seed from the full operator archive."""
import numpy as np
from pathlib import Path
import sys
root=Path(sys.argv[1])
out=Path('data')
out.mkdir(exist_ok=True)
original=[]
swaps=[]
paired=[]
for i in range(9):
    seed=92601+i
    part,j=divmod(i,3)
    idx=[6*j,6*j+5]
    d=root/'mixtures'/str(part)
    with np.load(d/'challenge.npz') as c:
        swaps.append(c['random_swap'][6*j])
        paired.append(c['order_swap'][6*j])
    with np.load(d/'eval_1536.npz') as m, np.load(root/'runs'/str(part)/'eval_4096.npz') as t:
        original.append(np.concatenate([a['base'][6*j:6*j+6,4] for a in (t,m)]))
    with np.load(d/'net_1536.npz') as n, np.load(d/'eval_1536.npz') as e:
        assert np.array_equal(n['initial'],e['initial'])
        assert np.array_equal(e['initial'][j,0],e['gates'][j,5])
        assert e['lengths'][4]==256
        obj={k:n[k][idx] for k in n.files if k.startswith('w')}
        obj.update(g=e['gates'][j,[0,5]],pred=e['base'][idx,4],label=e['target'][j,4],
                   rewind=e['rewind'][idx,4])
    with np.load(d/'eval_512.npz') as m:
        obj.update(g512=m['gates'][j,[0,5]],pred512=m['base'][idx,4,:,3])
    with np.load(root/'runs'/str(part)/'eval_4096.npz') as z:
        obj.update(pure_g=z['gates'][j,[4,5]],pure_pred=z['base'][[6*j+4,6*j+5],4,:,3])
        assert np.array_equal(obj['label'],z['target'][j,4])
    np.savez_compressed(out/f'{seed}.npz',**obj)
np.savez_compressed(out/'controls.npz',pred=original,random=swaps,paired=paired)
