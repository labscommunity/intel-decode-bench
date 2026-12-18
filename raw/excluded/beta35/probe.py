import sys,time
from pathlib import Path
sys.path.insert(0,str(Path('scripts').resolve()))
import direct
from stage import directory
key=sys.argv[1]
f=directory(key)
d=direct.Driver(f)
print('Loaded',f.name,flush=True)
p=[direct.fit(d.tok,i,0) for i in range(2)]
print('padded',int(d.tok.encode(p[0]).input_ids.get_size()),flush=True)
a=d.batch(p,[0,1],8)
for s in a: print(s['usage'],s['output'][:60],s['token_us'])
