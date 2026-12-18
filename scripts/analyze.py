"""Recompute every cohort and publication point from original events, fail closed on mismatches."""
import csv, hashlib, json, math, statistics as stats
from collections import defaultdict
from pathlib import Path
from measure import metrics, text, PREFILL, OUTPUT
from stage import ROOT, ENGINE, MODELS

HW=json.loads((ROOT/'config/hardware.json').read_text())
GRID=(1,2,4,8)
REPEATS=5

def require(test,what):
    if not test: raise ValueError(what)

def digest(data):
    return hashlib.sha256(data).hexdigest()

def validate_cohort(row,model):
    c=row['c']
    rep=row['rep']
    n=32 if rep==-1 else OUTPUT
    require(c in GRID and -1<=rep<REPEATS and row['cap']==n,'unexpected cohort')
    require(not row.get('error') and row['model']==model,'error or unexpected server')
    streams=row['streams']
    require(len(streams)==c and [s['i'] for s in streams]==[(j+max(0,rep))%max(GRID) for j in range(c)],'request assignment')
    for s in streams:
        times=s['token_us']
        u=s['usage']
        require(len(times)==u['completion_tokens']==n and u['prompt_tokens']==PREFILL and u['total_tokens']==PREFILL+n,'token count or input length')
        require(s['finish']=='length' and s['output'].strip(),'completion termination')
        require(digest(s['output'].encode())==s['output_sha256'],'completion hash')
        require(0<=s['start_us']<times[0]<times[-1]<=s['end_us'] and all(a<b for a,b in zip(times,times[1:])),'nonmonotonic time')
    m=metrics(streams)
    require(m['counts']==row['counts'] and min(m['counts'])>=.7*(n-1),'insufficient overlap')
    for k in ['decode_tps','wall_tps','start_us','end_us']:
        require(math.isclose(m[k],row[k],rel_tol=1e-8) and m[k]>0,'metric '+k)
    require(m['ttft_ms']==row['ttft_ms'],'TTFT')
    return m

def check_run(path):
    info=json.loads((path/'run.json').read_text())
    key=info['model_key']
    model=MODELS[key]
    dev=info['device']
    require(dev in HW,'unknown hardware')
    require(info['revision']==model['revision'] and info['files']=={k:s.get('sha256',s.get('git')) for k,s in model['files'].items()},'IR identity')
    if info['engine']=='OpenVINO GenAI':
        runtime='openvino-genai'
        require(info['device_type']=='GPU' and info['version'].startswith('2026.4.1.0-') and info['core'].startswith('2026.4.1-'),'native runtime version')
        require(info['settings']==dict(cache_size=1,max_num_batched_tokens=1024,max_num_seqs=16,enable_prefix_caching=False,
                                    do_sample=False,apply_chat_template=False),'native settings')
        log=(path/'worker.log').read_text(errors='replace')
        require('ContinuousBatchingPipeline on GPU' in log and 'complete '+path.name in log,'native run incomplete')
    else:
        runtime='cascadia'
        require(info['engine']=='cascadia '+ENGINE['tag'][1:],'engine version')
        require(info['archive_sha256']==ENGINE['releases']['linux' if 'Ubuntu' in HW[dev]['os'] else 'windows']['sha256'],'archive')
        flags=info['flags']
        for name,value in {'--engine':'ov-genai','--device':'GPU','--cb-max-num-seqs':'16','--cb-max-batched-tokens':'1024','--cb-prefix-caching':'false','--cb-cache-size':'1','--total':'1','--rank':'0'}.items():
            require(flags.count(name)==1 and flags[flags.index(name)+1]==value,name)
        require('--cb' in flags and '--prompt-lookup' not in flags and '--draft-model' not in flags,'engine flags')
        log=(path/'worker.log').read_text(errors='replace')
        require('ContinuousBatchingPipeline on GPU' in log and 'continuous-batching warmup ok' in log,'no GPU start record')
    prompts=json.loads((path/'prompts.json').read_text())
    require(len(set(prompts))==len(prompts)==max(GRID),'prompts')
    for j,prompt in enumerate(prompts):
        require(any(text(j,n)==prompt for n in range(361)),'unexpected prompt')
    rows=[json.loads(l) for l in (path/'trace.jsonl').read_text().splitlines()]
    expected=[(r,c) for r in range(-1,REPEATS) for c in (GRID if r==-1 or r%2==0 else GRID[::-1])]
    require([(r['rep'],r['c']) for r in rows]==expected,'incomplete or duplicate cohort')
    series=defaultdict(list)
    cohorts=[]
    base=dict(device=dev,key=key,runtime=runtime,model=model['name'],source=model['source'],revision=model['revision'],prompt_sha256=digest(json.dumps(prompts,ensure_ascii=False).encode()),run=path.name)
    for row in rows:
        m=validate_cohort(row,model['repo'].split('/')[1])
        if runtime=='openvino-genai':
            for st in row['streams']:
                require(len(st['token_ids'])==row['cap'] and all(isinstance(i,int) and i>=0 for i in st['token_ids']),'native IDs')
        cohorts.append(dict(**base,utc=row['utc'],concurrency=row['c'],repeat=row['rep'],warmup=row['rep']==-1,
                     decode_tps=m['decode_tps'],wall_tps=m['wall_tps'],ttft_median_ms=stats.median(m['ttft_ms']),
                     shared_tokens=sum(m['counts']),shared_seconds=(m['end_us']-m['start_us'])/1e6))
        if row['rep']>=0: series[row['c']].append(m)
    points=[]
    for c,group in series.items():
        rates=[m['decode_tps'] for m in group]
        ttfts=[t for m in group for t in m['ttft_ms']]
        points.append(dict(**base,date=rows[4]['utc'][:10],concurrency=c,repeats=len(rates),input_tokens=PREFILL,output_tokens=OUTPUT,
                decode_tps=stats.median(rates),min_tps=min(rates),max_tps=max(rates),cv_pct=100*stats.stdev(rates)/stats.mean(rates),
                per_stream_share=stats.median(rates)/c,wall_tps=stats.median(m['wall_tps'] for m in group),
                median_ttft_ms=stats.median(ttfts),p95_ttft_ms=sorted(ttfts)[math.ceil(.95*len(ttfts))-1],
                requests=len(rates)*c,generated_tokens=len(rates)*c*OUTPUT))
    return points,cohorts

def csv_write(file,rows):
    with file.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

def collect():
    points=[]; cohorts=[]; seen=set(); prompts={}
    for path in sorted((ROOT/'raw').glob('*/run.json')):
        p,c=check_run(path.parent)
        print('verified',path.parent.name,' '.join(f"{x['concurrency']}={x['decode_tps']:.2f}" for x in p))
        for pt in p:
            ident=(pt['device'],pt['key'],pt['concurrency'])
            require(ident not in seen,'multiple primary runs for point')
            seen.add(ident)
            require(prompts.setdefault(pt['key'],pt['prompt_sha256'])==pt['prompt_sha256'],'prompt mismatch across hosts')
        points+=p
        cohorts+=c
    require(points,'no complete runs')
    return points,cohorts

def main():
    points,cohorts=collect()
    directory=ROOT/'derived'
    directory.mkdir(exist_ok=True)
    csv_write(directory/'cohorts.csv',cohorts)
    csv_write(directory/'summary.csv',points)
    (directory/'summary.json').write_text(json.dumps(points,indent=2)+'\n')
    print(sum(x['requests'] for x in points),'timed requests,',sum(x['generated_tokens'] for x in points),'generated tokens')
if __name__=='__main__': main()
