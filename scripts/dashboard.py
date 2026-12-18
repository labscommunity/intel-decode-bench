"""Build a self-contained calculator. No external fonts, network calls or persistence."""
import json
from compare import fixed_curve
from analyze import ROOT,HW,MODELS,collect

def build(points,refs=None,higher=None,paired=None,chat=None,wide=None,counts=None):
    if refs is None:
        from score_reference import score
        refs=score(points)[0]
    if higher is None:
        from load_study import score_load
        higher=score_load(points,refs)[0]
    if paired is None:
        from pair import scores
        paired=scores(points)
    if chat is None:
        from prompt_study import study
        chat=study(points,refs)[1]
    if wide is None or counts is None:
        from load_study import score_pc_load
        wide,counts=score_pc_load(points,higher)
    cases = {}
    for p in points:
        group = [q for q in points if q['run']==p['run']]
        cases.setdefault(p['run'],{})[p['concurrency']] = fixed_curve(group,p['concurrency'])
    dataset=dict(fixed=cases,references=refs,loadStudy=higher,paired=paired,chatControl=chat,widePc=wide,wideCounts=counts,hardware={d:HW[d] for d in HW if any(p['device']==d for p in points)},
                 models={k:v['name'] for k,v in MODELS.items() if any(p['key']==k for p in points)},rows=points)
    template=(ROOT/'scripts/dashboard.template.html').read_text()
    html=template.replace('/*MEASUREMENTS*/',json.dumps(dataset,ensure_ascii=False,separators=(',',':')).replace('</','<\\/'))
    (ROOT/'report/capacity.html').write_text(html)
if __name__=='__main__': build(collect()[0])
