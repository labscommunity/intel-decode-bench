"""Sensitivity to higher CUDA concurrency. Never fold these runs into the matched table."""
from analyze import ROOT, require, csv_write
from score_reference import validate
from compare import replicas


def score_load(pcs,refs):
    higher=[]; cohorts=[]; capacity=[]
    seen=set()
    for file in sorted((ROOT/'raw/load-study').glob('*/run.json')):
        group,trials=validate(file.parent,load_study=True)
        g=group[0]
        key=g['key']
        gpu=g['device']
        require((gpu,key) not in seen,'duplicate higher-load capture')
        seen.add((gpu,key))
        anchor,=[r for r in refs if r['device']==gpu and r['key']==key and r['concurrency']==8]
        for row in group:
            require(row['input_ids_sha256']==anchor['input_ids_sha256'] and row['weights']==anchor['weights'],
                    'higher-load prompt or source changed')
            row['vs_matched_eight']=row['decode_tps']/anchor['decode_tps']
            row['vs_internal_eight']=row['decode_tps']/g['decode_tps']
            for pc in pcs:
                if pc['key']!=key or pc['concurrency']!=8: continue
                require(pc['input_ids_sha256']==row['input_ids_sha256'],'inconsistent prompt bank')
                count=replicas(row['decode_tps'],pc['decode_tps'])
                capacity.append(dict(model=row['model'],key=key,gpu=row['gpu'],gpu_streams=row['concurrency'],
                    gpu_tps=row['decode_tps'],pc=pc['device'],streams_per_pc=8,pc_tps=pc['decode_tps'],
                    hypothetical_pcs=count,total_pc_requests=8*count,
                    low=replicas(row['min_tps'],pc['max_tps']),high=replicas(row['max_tps'],pc['min_tps'])))
        print('verified separate load study',file.parent.name,[round(row['decode_tps'],2) for row in group])
        higher+=group; cohorts+=trials
    for name,rows in [('load-study',higher),('load-cohorts',cohorts),('load-scenarios',capacity)]:
        path=ROOT/'derived'/(name+'.csv')
        if rows: csv_write(path,rows)
        else: require(not path.exists(),'stale higher-load results')
    return higher,capacity
