"""Check released files. Run before regeneration from the validation directory."""
from pathlib import Path
from hashlib import sha256
for f in (Path('training/source.sha256'),Path('release.sha256')):
    lines=f.read_text().splitlines()
    for line in lines:
        digest,path=line.split(maxsplit=1)
        if sha256((f.parent/path).read_bytes()).hexdigest()!=digest:
            raise ValueError(path)
    print(f,len(lines),'hashes verified')
