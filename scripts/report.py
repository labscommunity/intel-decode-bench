"""Render the private letter-size brief. Does not contact a network service."""
from collections import defaultdict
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

def build(points):
    c=canvas.Canvas(str(OUT/'intel-decode.pdf'),pagesize=(612,792),invariant=1,pageCompression=1)
    c.setTitle('Intel PC decode throughput | Cascadia and OpenVINO')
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
    groups=defaultdict(dict)
    for pt in points: groups[(pt['device'],pt['key'])][pt['concurrency']]=pt
    order=[key for key in MODELS if any(k==key for _,k in groups)]
    days=sorted({date.fromisoformat(p['date']) for p in points})
    label=days[-1].strftime('%d %b %Y').upper()
    if len(days)>1: label=days[0].strftime('%d %b').upper()+' – '+label
    focal=groups[('beta','qwen30')]
    a=focal[1]['decode_tps']; b=focal[8]['decode_tps']
    rect(0,0,612,5,BLUE)
    tx(37,31,'CASCADIA    /    INFERENCE RESEARCH',9.2,'B',BLUE)
    tx(575,31,'PRIVATE     •     '+label,8.9,'S',MUTED,'right')
    line(37,42,575)
    tx(36,77,'Decode throughput on Intel AI PCs',28.3,'B',INK,maxw=542)
    tx(37,99,'Qwen3 30B-A3B Instruct 2507   /   Beta   /   Core Ultra X7 358H with Arc B390 graphics',10.9,'S',MUTED,maxw=538)
    rect(37,112,538,77,INK)
    for x,val,desc in [(53,f'{a:.2f}','tok/s for one request'),(223,f'{b:.2f}','tok/s total at eight requests'),(414,f'{b/8:.2f}','tok/s per request at eight')]:
        tx(x,152,val,29.7,'B','#ffffff')
        tx(x,174,desc,9.5,'S','#cce2ec')
    for x in (204,394):rect(x,126,.5,49,'#496271')
    tx(37,208,f'Beta decoded {b/a:.2f}× as many tokens per second in total with eight simultaneous requests.',11.3,'S',INK,maxw=538)
    tx(37,224,'Extra PCs can serve more independent requests. They cannot speed up one response in this setup.',9.9,'R',MUTED,maxw=537)
    tx(37,252,'One stream and eight concurrent streams',14,'B',INK)
    tx(575,251,'MEDIAN DECODE TOKENS / SECOND',8.1,'S',MUTED,'right')
    top=263
    rect(37,top,538,38,TINT)
    tx(44,top+16,'Model and execution path',9.2,'B',MUTED)
    tx(44,top+30,'Text only  /  INT4 weights',8.4,'R',MUTED)
    devices=[('alpha','Alpha  ·  Panther'),('beta','Beta  ·  Panther'),('lunar','Lunar Lake')]
    for j,(dev,lab) in enumerate(devices):
        x=215+120*j
        rect(x,top+7,.55,24,RULE)
        tx(x+60,top+15,lab,9.3,'B',INK,'center')
        tx(x+49,top+30,'1 stream',8.4,'S',MUTED,'right')
        tx(x+109,top+30,'8 total',8.4,'S',BLUE,'right')
    y=301
    for i,k in enumerate(order):
        height=min(38,174/len(order))
        paths={v[1]['runtime'] for (dev,key),v in groups.items() if key==k}
        if len(paths)!=1: raise ValueError('execution path differs within a model')
        rt='Cascadia' if paths=={'cascadia'} else 'OpenVINO direct'
        if i>0:line(37,y,575)
        mid=y+height/2
        tx(44,mid-1,LABEL[k],9.5,'S',INK,maxw=169)
        tx(44,mid+9,MODELS[k]['architecture']+'   /   '+rt,7.8,'R',MUTED)
        for j,(dev,_) in enumerate(devices):
            group=groups.get((dev,k))
            for idx,cnt in enumerate((1,8)):
                rate=f"{group[cnt]['decode_tps']:.2f}" if group else '—'
                tx(264+120*j+60*idx,mid+3.8,rate,11.1,'S',BLUE if idx and group else (INK if group else '#8ca2ae'),'right',53)
        y+=height
    line(37,y,575)
    tx(37,y+14,'Eight-stream rates sum all requests during their shared decode interval. A dash means no verified run.',8.8,'R',MUTED,maxw=538)
    tx(37,y+27,'MoE models activate a subset of experts per token. Comparing different model rows also changes the workload.',8.8,'R',MUTED,maxw=538)
    top=max(446,y+40)
    rect(37,top,538,83,TINT)
    rect(37,top,3,83,BLUE)
    tx(50,top+18,'How many PCs would match one NVIDIA GPU?',11.8,'B',BLUE)
    ey=para(50,top+34,510,'An H100 SXM or B200 count needs a measured rate for the same model and load. Neither GPU has been measured here. Divide that rate by the PC median and round up to whole PCs.',9.4,12.4,INK)
    ty=para(50,ey+15,510,
        f'For Qwen3 30B, two Beta systems would deliver about {2*b:.1f} tok/s with 16 independent requests, or {2*focal[4]["decode_tps"]:.1f} tok/s with eight split evenly. Both estimates assume ideal scaling.',9.4,12.4,INK)
    if ty>top+78: raise ValueError('callout exceeds box')
    ty=top+105
    tx(37,ty,'Systems and method',11.5,'B')
    t=para(37,ty+15,537,
        'Alpha and Beta are 32 GB Panther Lake PCs with Arc B390 graphics, running Ubuntu and Windows 11 respectively. The Lunar Lake PC uses a Core Ultra 7 258V with Arc 140V graphics and 32 GB on Windows 11.',9.1,11.7)
    t=para(37,t+16,537,'Cascadia 0.2.7 uses OpenVINO GenAI 2026.4.1 on the integrated GPU. Cascadia rates come from local streaming. OpenVINO direct times engine steps for split model exports. Each uses continuous batching and greedy decoding.',9.1,11.7)
    t=para(37,t+16,537,'Each stream has 512 input and 256 generated tokens. We count tokens after the latest first token through the earliest last token. Five timed cohorts follow a warm-up at each load. The data file includes two and four streams and the range across repeats.',9.1,11.7)
    if t>747: raise ValueError(('footer overlap',t))
    line(37,754,575)
    link(37,771,'Results CSV',URL+'/blob/main/derived/summary.csv')
    link(104,771,'Raw data',URL+'/tree/main/raw')
    link(158,771,'Protocol',URL+'/blob/main/docs/PROTOCOL.md')
    link(210,771,'Model sources',URL+'/blob/main/docs/RESEARCH.md')
    tx(575,771,f"{sum(x['requests'] for x in points):,} timed requests   /   {sum(x['generated_tokens'] for x in points):,} output tokens",8.5,'S',MUTED,'right')
    c.showPage();c.save()
if __name__=='__main__': build(collect()[0])
