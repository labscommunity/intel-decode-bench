import sys,os,time
from pathlib import Path
sys.path.insert(0,str(Path('winov').resolve()))
import openvino_genai as gen
import openvino as ov
m=Path('models/Qwen3.6-35B-A3B-int4-ov')
cfg=gen.SchedulerConfig()
cfg.cache_size=1
cfg.max_num_seqs=16
cfg.max_num_batched_tokens=1024
cfg.enable_prefix_caching=False
print('loading',gen.__version__,ov.Core().get_property('GPU','FULL_DEVICE_NAME'),flush=True)
p=gen.ContinuousBatchingPipeline(m,cfg,'GPU',{'CACHE_DIR':'cache'})
print('loaded',flush=True)
gc=gen.GenerationConfig()
gc.max_new_tokens=12
gc.do_sample=False
gc.apply_chat_template=False
handles=[p.add_request(i,'List one hundred tips for a new garden. 1.'+str(i),[],gc) for i in range(2)]
allids=[[],[]]
while p.has_non_finished_requests():
 p.step()
 for j,h in enumerate(handles):
  if h.can_read():
   tr=h.read()
   for out in tr.values(): allids[j]+=out.generated_ids
print([(p.get_tokenizer().decode(ids),len(ids),str(h.get_status())) for ids,h in zip(allids,handles)])
