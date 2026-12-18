"""Capacity projection. The inputs must refer to independent replicas at equal per-device load."""
import math
from analyze import require

def replicas(reference,device):
    for x in [reference,device]:
        require(isinstance(x,(int,float)) and math.isfinite(x) and x>0,'rates must be positive')
    return math.ceil(reference/device)

def compare(pc,reference):
    for k in ('source','prompt_sha256','input_tokens','output_tokens','concurrency'):
        require(pc[k]==reference[k],f'unmatched {k}')
    require(reference.get('gpu_count')==1 and reference.get('gpu'),'need a single identified GPU')
    require(reference.get('method')=='shared_decode','incompatible timing')
    require(reference.get('runtime') and reference.get('weights') and reference.get('revision'),'missing reference provenance')
    require(len(reference['rates'])>=5,'not enough repeats')
    import statistics
    rates=reference['rates']
    for r in rates: replicas(r,pc['decode_tps'])
    median=statistics.median(rates)
    count=replicas(median,pc['decode_tps'])
    return dict(gpu=reference['gpu'],model=pc['model'],device=pc['device'],streams=pc['concurrency'],
                reference_tps=median,pc_tps=pc['decode_tps'],raw_ratio=median/pc['decode_tps'],replicas=count,
                total_requests=count*pc['concurrency'],low=replicas(min(rates),pc['max_tps']),
                high=replicas(max(rates),pc['min_tps']),reference_format=reference['weights'])
