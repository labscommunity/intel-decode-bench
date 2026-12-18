"""Validate a completed host directory before copying raw evidence to the private corpus."""
import argparse, re, shutil, tempfile
from pathlib import Path
from analyze import check_run,ROOT

def ingest(source, guard_log=None, reference=False):
    folder=ROOT/'raw'
    validator=check_run
    if reference:
        from score_reference import validate,RAW
        validator=validate
        folder=RAW
    folder.mkdir(parents=True,exist_ok=True)
    dest=folder/source.name
    if dest.exists(): raise FileExistsError(dest)
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        stage=Path(tmp)/source.name
        stage.mkdir()
        for name in ['worker.log','prompts.json','trace.jsonl','run.json']:
            data=(source/name).read_text(encoding='utf-8-sig')
            if name=='worker.log':
                data=re.sub(r'\x1b\[[0-9;]*m','',data)
                data=re.sub(r'(?i)C:\\Users\\[^\\\r\n]+\\intel-decode-bench',r'$ROOT',data)
                data=re.sub(r'/home/[^/\s]+/intel-decode-bench',r'$ROOT',data)
                data=re.sub(r'node_id=\S+',r'node_id=[redacted]',data)
                if re.search(r'(?i)(authorization:|Bearer |api[_-]?key=|credential=)',data):
                    raise ValueError('review sensitive worker metadata')
            (stage/name).write_text(data,encoding='utf-8')
        if guard_log:
            from guard_log import extract
            (stage/'guard.log').write_text(extract(guard_log,source.name))
        pts,_=validator(stage)
        print(source.name,[round(p['decode_tps'],3) for p in pts])
        stage.rename(dest)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('sources',type=Path,nargs='+')
    parser.add_argument('--guard-log',type=Path,help='required Lunar Lake controller output')
    parser.add_argument('--reference',action='store_true',help='validate as a CUDA capture')
    args=parser.parse_args()
    for source in args.sources: ingest(source,args.guard_log,args.reference)
