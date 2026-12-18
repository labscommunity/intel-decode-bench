"""Render the private letter-size brief. Does not contact a network service."""
from datetime import date
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from analyze import collect,ROOT,MODELS

OUT=ROOT/'report'
URL='https://github.com/labscommunity/intel-decode-bench'
INK='#102a3b'; MUTED='#415c6a'; BLUE='#064dc0'; GREEN='#007262'; RULE='#cad7df'; TINT='#eff5fc'
LABEL={'qwen30':'Qwen3 30B-A3B Instruct 2507','gemma12':'Gemma 4 12B IT','qwen14':'Qwen3 14B','oss20':'gpt-oss-20b','qwen27':'Qwen3.6 27B','qwen35':'Qwen3.6 35B-A3B'}
for k,style in [('R','Regular'),('B','Bold'),('S','SemiBold')]:
    pdfmetrics.registerFont(TTFont(k,str(OUT/'fonts'/('IBMPlexSans-'+style+'.ttf'))))

def build(points,refs=None,pairs=None):
    c=canvas.Canvas(str(OUT/'intel-decode.pdf'),pagesize=(612,792),invariant=1,pageCompression=1)
    c.setTitle('Intel PC decode throughput per NVIDIA GPU')
    c.setAuthor('Cascadia')
    c.setSubject('Private device measurements at one to eight streams')
    def line(x1,y,x2,color=RULE,width=.6):
        c.setLineWidth(width);c.setStrokeColor(HexColor(color));c.line(x1,792-y,x2,792-y)
    def rect(x,y,w,h,col):
        c.setFillColor(HexColor(col));c.rect(x,792-y-h,w,h,fill=1,stroke=0)
    def tx(x,y,s,size=10,font='R',col=INK,align='left',maxw=None):
        if maxw and pdfmetrics.stringWidth(s,font,size)>maxw+.1:
            raise ValueError((s,pdfmetrics.stringWidth(s,font,size),maxw))
        c.setFillColor(HexColor(col));c.setFont(font,size)
        {'left':c.drawString,'right':c.drawRightString,'center':c.drawCentredString}[align](x,792-y,s)
    def para(x,y,w,s,sz=9.5,lh=12.2,col=MUTED):
        row=''
        for word in s.split():
            trial=(row+' '+word).strip()
            if pdfmetrics.stringWidth(trial,'R',sz)>w:
                tx(x,y,row,sz,'R',col);y+=lh;row=word
            else: row=trial
        if row: tx(x,y,row,sz,'R',col)
        return y
    def link(x,y,label,target):
        tx(x,y,label,8.5,'S',BLUE)
        w=pdfmetrics.stringWidth(label,'S',8.5)
        c.linkURL(target,(x,792-y-3,x+w,792-y+9),relative=0,thickness=0)
    if refs is None or pairs is None:
        from score_reference import score
        refs,_,pairs=score(points)
    allpoints=points+refs
    groups={(p['device'],p['key'],p['concurrency']):p for p in allpoints}
    ratios={(p['reference_run'].split('-')[0],p['device'],p['key'],p['streams']):p for p in pairs}
    order=[key for key in MODELS if any(p['key']==key for p in allpoints)]
    refs_order=[d for d in ('h100','b200') if any(p['device']==d for p in refs)]
    hosts=['alpha','beta','lunar']
    names={'alpha':'Alpha','beta':'Beta','lunar':'Lunar Lake','h100':'H100 SXM','b200':'B200 SXM'}
    devices=hosts+refs_order
    days=sorted({date.fromisoformat(p['date']) for p in allpoints})
    stamp=days[-1].strftime('%d %b %Y').upper()
    if len(days)>1: stamp=days[0].strftime('%d %b').upper()+' – '+stamp
    gpu=refs_order[0]
    focus=next(k for k in ['qwen30','qwen14','oss20','qwen35','gemma12','qwen27'] if (gpu,'alpha',k,8) in ratios)
    one=ratios[gpu,'alpha',focus,1]
    eight=ratios[gpu,'alpha',focus,8]
    rect(0,0,612,5,BLUE)
    tx(36,27,'CASCADIA    /    DECODE THROUGHPUT',9.1,'B',BLUE)
    tx(576,27,'PRIVATE     •     '+stamp,8.9,'S',MUTED,'right')
    line(36,37,576)
    title='How many Intel PCs match one '+('H100?' if refs_order==['h100'] else 'GPU?')
    tx(35,69,title,26.5,'B',INK,maxw=542)
    tx(36,89,LABEL[focus]+'    /    Eight independent requests per device',10.7,'S',MUTED,maxw=538)
    rect(36,101,540,71,INK)
    for x,val,desc,col in [(51,f"{eight['reference_tps']:.2f}",'tok/s on one '+names[gpu],'#ffffff'),
                           (226,f"{eight['pc_tps']:.2f}",'tok/s on one Alpha PC','#ffffff'),
                           (398,f"{eight['replicas']} PCs",f"at {eight['total_requests']} simultaneous requests",'#78f1d1')]:
        tx(x,137,val,27.4,'B',col,maxw=153)
        tx(x,157,desc,9.3,'S','#d3e6f1',maxw=164)
    for x in [209,381]:rect(x,114,.6,45,'#496271')
    tx(36,192,f"One {names[gpu]} decoded a single response {one['raw_ratio']:.2f}× as fast as Alpha. Adding PCs only helps separate requests.",9.7,'S',INK,maxw=540)
    tx(36,220,'Measured decode rates',14.4,'B')
    tx(576,219,'MEDIAN TOKENS / SECOND',8.4,'S',MUTED,'right')
    first=173
    width=(576-first)/len(devices)
    def model_label(key):
        return {'qwen30':'Qwen3 30B-A3B 2507'}.get(key,LABEL[key])
    def pair_columns(x0,span,top):
        for n,lab in enumerate(['1 stream','8 total']):
            tx(x0+span*(n+.5)/2,top,lab,7.8,'S',MUTED if not n else BLUE,'center',span/2-1)
    rect(36,230,540,32,TINT)
    tx(43,243,'Model',9.1,'B',INK)
    tx(43,255,'* OpenVINO direct',7.9,'S',MUTED)
    for j,d in enumerate(devices):
        x=first+width*j
        rect(x,235,.5,22,RULE)
        tx(x+width/2,243,names[d],9.1,'B',INK,'center',width-4)
        pair_columns(x,width,255)
    y=262
    h=19.5
    for i,k in enumerate(order):
        if i: line(36,y,576)
        mid=y+h/2+3
        asterisk=' *' if k in ['qwen27','qwen35','gemma12'] else ''
        tx(43,mid,model_label(k)+asterisk,9.25,'S',INK,maxw=128)
        for j,d in enumerate(devices):
            x=first+j*width
            for n,count in enumerate([1,8]):
                pt=groups.get((d,k,count))
                txt=f"{pt['decode_tps']:.2f}" if pt else '—'
                tx(x+width*(n+1)/2-4,mid,txt,9.15,'S' if n else 'R',(BLUE if n else INK) if pt else '#7f98a5','right',width/2-5)
        y+=h
    line(36,y,576)
    tx(36,y+13,'The eight-stream figure sums all active requests in a shared decode interval. A dash means no verified run.',8.8,'R',MUTED,maxw=540)
    ty=max(y+39,385)
    tx(36,ty,'Estimated PCs to match one GPU',14,'B')
    tx(576,ty-1,'ONE STREAM   /   EIGHT STREAMS PER PC',8,'S',GREEN,'right')
    top=ty+10
    left=173
    span=(576-left)/len(refs_order)
    rect(36,top,540,34,'#eaf6f2')
    tx(43,top+15,'Model',9,'B',INK)
    tx(43,top+27,'Whole PCs, rounded up',7.9,'R',MUTED)
    for j,d in enumerate(refs_order):
        x=left+span*j
        rect(x,top+5,.55,24,'#b4d6ce')
        tx(x+span/2,top+13.2,names[d]+'  /  '+('80 GB' if d=='h100' else '180 GB'),9.25,'B',GREEN,'center')
        for m,system in enumerate(hosts):
            tx(x+(m+.5)*span/3,top+26.4,names[system],8.3,'S',MUTED,'center')
    y=top+34
    for i,k in enumerate(order):
        if k==focus: rect(36,y,540,18,'#f2faf7')
        if i:line(36,y,576)
        tx(43,y+12,model_label(k),9.1,'S',INK,maxw=128)
        for j,d in enumerate(refs_order):
            x=left+span*j
            for m,system in enumerate(hosts):
                a,b=[ratios.get((d,system,k,cnt)) for cnt in [1,8]]
                val=f"{a['replicas']}  /  {b['replicas']}" if a and b else '—'
                tx(x+(m+.5)*span/3,y+12,val,9.7,'S',GREEN if a else '#7f98a5','center',span/3-4)
        y+=18
    line(36,y,576)
    t=para(36,y+14,540,'Each pair gives the count at one and eight streams per PC. Divide the GPU median by the matching PC median and round up. The projection assumes linear scaling with enough work to keep all PCs busy.',9.05,11.7,INK)
    y=max(583,t+21)
    tx(36,y,'How to read the comparison',11.8,'B')
    t=para(36,y+15,540,'Alpha and Beta are 32 GB Panther Lake PCs with Core Ultra X7 358H and Arc B390 graphics, on Ubuntu and Windows 11 respectively. Lunar Lake uses a 32 GB Core Ultra 7 258V with Arc 140V on Windows 11.',9.1,11.7)
    backend='vLLM '+refs[0]['version']+' on CUDA'
    t=para(36,t+16,540,'The deployments share model releases and input token IDs. Intel uses INT4 through Cascadia 0.2.7 with OpenVINO GenAI 2026.4.1, or direct OpenVINO for starred rows. NVIDIA uses '+backend+' with BF16 weights except for gpt-oss-20b, which uses MXFP4 experts. Format and runtime affect speed.',9.1,11.7)
    t=para(36,t+16,540,'Each stream has 512 input and 256 generated tokens. Five greedy runs follow a warm-up per load. Counts start after the latest first token and end at the earliest last token. Cascadia times local streaming. Direct OpenVINO and vLLM time engine steps. Eight streams do not establish peak server capacity.',9.1,11.7)
    if t>746: raise ValueError(('footer overlap',t))
    line(36,754,576)
    link(36,771,'Counts and ranges',URL+'/blob/main/derived/capacity.csv')
    link(134,771,'Raw data',URL+'/tree/main/raw')
    link(190,771,'Protocol',URL+'/blob/main/docs/PROTOCOL.md')
    link(244,771,'Sources',URL+'/blob/main/docs/RESEARCH.md')
    tx(576,771,f"{sum(x['requests'] for x in allpoints):,} timed requests   /   {sum(x['generated_tokens'] for x in allpoints):,} output tokens",8.5,'S',MUTED,'right')
    c.showPage();c.save()
if __name__=='__main__': build(collect()[0])
