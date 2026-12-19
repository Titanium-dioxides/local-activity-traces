from schedule import *
import subprocess,sys,hashlib,json
from pathlib import Path
def hashes(files):
    return {str(p):hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in files}
if __name__=='__main__':
    source=['schedule.py','model.py','cooperation.py','stories.py','train.py','cases.py','plan.md','run.py']
    out=Path('runs')
    if sys.argv[1]=='lock':
        out.mkdir()
        with open('plan.json','x') as f:json.dump(hashes(source),f,indent=2)
    else:
        assert json.load(open('plan.json'))==hashes(source)
        for seed in SEEDS[int(sys.argv[1])::2]:
            dest=out/f'done_{seed}.json'
            if dest.exists():continue
            subprocess.run([sys.executable,'-Bu','train.py',str(seed),str(out),*map(str,STEPS)],check=True)
            files=[out/f'train_{seed}.npz',*[out/f'net_{seed}_{age}.npz' for age in STEPS]]
            dest.write_text(json.dumps(hashes(files),indent=2))
            print('complete',seed,flush=True)
