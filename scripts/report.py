"""Render the private letter-size brief. Does not contact a network service."""
from collections import defaultdict
from datetime import date
from pathlib import Path
import json, math, os
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from analyze import collect,ROOT,HW,MODELS,GRID
from compare import replicas

OUT=ROOT/'report'
URL='https://github.com/labscommunity/intel-decode-bench'
INK='#102a3b'; MUTED='#415c6a'; BLUE='#064dc0'; GREEN='#007262'; RULE='#cad7df'; TINT='#eff5fc'
LABEL={'qwen30':'Qwen3 30B Instruct 2507','gemma12':'Gemma 4 12B IT','qwen14':'Qwen3 14B','oss20':'gpt-oss-20b','qwen27':'Qwen3.6 27B','qwen35':'Qwen3.6 35B-A3B'}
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
    keys=sorted(groups,key=lambda v:(list(MODELS).index(v[1]),['alpha','beta','lunar','charlie'].index(v[0])))
    today=date.fromisoformat(max(p['date'] for p in points)).strftime('%d %b %Y').upper()
    focal=groups[('beta','qwen30')]
    a=focal[1]['decode_tps'];b=focal[8]['decode_tps']
    rect(0,0,612,5,BLUE)
    tx(37,31,'CASCADIA   /   DECODE BENCHMARK',9.2,'B',BLUE)
    tx(575,31,'PRIVATE     •     '+today,8.9,'S',MUTED,'right')
    line(37,42,575)
    tx(36,78,'How much can one Intel PC decode?',29,'B',INK,maxw=542)
    tx(37,100,'Qwen3 30B-A3B Instruct 2507 on one Panther Lake NUC  /  Beta, 32 GB, Windows 11',11,'S',MUTED,maxw=538)
    rect(37,115,538,87,INK)
    for x,val,desc in [(53,f'{a:.1f}','tok/s at one stream'),(223,f'{b:.1f}','tok/s across eight streams'),(414,f'{b/8:.1f}','tok/s per stream at eight')]:
        tx(x,160,val,32,'B','#ffffff')
        tx(x,183,desc,9.6,'S','#cce2ec')
    for x in (204,394):rect(x,132,.5,53,'#496271')
    tx(37,224,f'Eight simultaneous requests delivered {b/a:.2f}× the total decode rate of one request.',11.4,'S',INK,maxw=538)
    tx(37,240,'Adding replicas increases capacity for independent requests. It does not shorten a single response.',10,'R',MUTED,maxw=537)
    tx(37,270,'Measured decode throughput',15.2,'B')
    tx(575,269,'MEDIAN TOKENS PER SECOND',8.3,'S',MUTED,'right')
    h= min(27,291/max(1,len(keys)))
    rect(37,280,538,24,TINT)
    for x,lab in [(44,'Model'),(204,'System'),(260,'Runtime')]: tx(x,296,lab,8.7,'S',MUTED)
    cols=[362,412,462,512]
    for x,num in zip(cols,GRID): tx(x,296,f'{num} str.',8.6,'B',BLUE if num in (1,8) else MUTED,'right')
    tx(568,296,'Gain',8.7,'S',GREEN,'right')
    y=304
    previous=None
    for device,key in keys:
        vals=groups[(device,key)]; mid=y+h*.50+3.2
        if previous: line(37,y,575,RULE if key!=previous else '#e2eaef',.6 if key!=previous else .3)
        tx(44,mid,LABEL[key],9.2,'S',INK,maxw=154)
        tx(204,mid,{'alpha':'Alpha','beta':'Beta','lunar':'Lunar','charlie':'Charlie'}[device],9.1)
        tx(260,mid,'Cascadia' if vals[1]['runtime']=='cascadia' else 'OV direct',8.9,'R',MUTED)
        for x,n in zip(cols,GRID):
            tx(x,mid,f"{vals[n]['decode_tps']:.2f}",9.5,'S' if n in (1,8) else 'R',BLUE if n in (1,8) else INK,'right',45)
        tx(568,mid,f"{vals[8]['decode_tps']/vals[1]['decode_tps']:.2f}×",9.3,'S',GREEN,'right')
        previous=key;y+=h
    line(37,y,575)
    tx(37,y+14,'Each column counts active streams per device. Gain compares eight streams with one.',8.6,'R',MUTED)
    top=max(465,y+30)
    if len(keys)<5:
        # Make the spread of the highlighted result visible even during the first run.
        sy=y+38
        tx(37,sy,'Observed range across five runs on Beta',10.1,'S')
        for idx,n in enumerate(GRID):
            z=focal[n]; x=37+idx*135
            tx(x,sy+16,f'{n} stream'+('s' if n!=1 else ''),8.4,'R',MUTED)
            tx(x,sy+34,f"{z['min_tps']:.2f} – {z['max_tps']:.2f}",11,'S',BLUE)
        top=sy+54
    rect(37,top,538,73,TINT)
    tx(48,top+18,'How many PCs would match one NVIDIA GPU?',11.7,'B',BLUE)
    para(48,top+34,514,
        'H100 SXM and B200 rates are pending. For the same model and stream count, divide the GPU rate by the PC rate and round up. For example, at eight streams, two Beta PCs would supply about '+f'{2*b:.1f} tok/s on Qwen3 30B with 16 independent requests, assuming linear scaling.',9.4,12.6,INK)
    ty=top+95
    tx(37,ty,'Test conditions',11.2,'B')
    hosts='Alpha and Beta are Core Ultra X7 358H systems with Arc B390 graphics on Linux and Windows, respectively.'
    if ('alpha','qwen14') not in groups: hosts='Beta uses a Core Ultra X7 358H and Arc B390 integrated graphics on Windows 11.'
    if any(d=='lunar' for d,k in keys):hosts+=' Lunar uses a Core Ultra 7 258V with Arc 140V on Windows.'
    t=para(37,ty+14,539,hosts,9,11.8)
    rt='Cascadia 0.2.7 uses OpenVINO GenAI 2026.4.1.'
    if any(p['runtime']=='openvino-genai' for p in points):rt+=' OV direct times OpenVINO steps without HTTP.'
    t=para(37,t+13,538,rt+' All use INT4 weights and greedy text generation. Each stream has 512 input and 256 output tokens. Rates count new tokens after the latest first token through the earliest last token. Five timed runs follow a warm-up at each load.',9,11.8)
    if t>747: raise ValueError(('footer overlap',t))
    line(37,754,575)
    link(37,771,'Raw measurements',URL+'/tree/main/raw')
    link(136,771,'Protocol',URL+'/blob/main/docs/PROTOCOL.md')
    link(193,771,'Model sources',URL+'/blob/main/docs/RESEARCH.md')
    tx(575,771,f"{sum(x['requests'] for x in points):,} timed requests   /   {sum(x['generated_tokens'] for x in points):,} output tokens",8.5,'S',MUTED,'right')
    c.showPage();c.save()
if __name__=='__main__': build(collect()[0])
