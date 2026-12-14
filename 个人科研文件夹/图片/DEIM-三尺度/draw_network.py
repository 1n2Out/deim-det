"""三尺度网络总图。Python 3 + reportlab，Windows 微软雅黑、Arial、Times New Roman。
从本目录运行 python draw_network.py。以 pdftoppm 导出 600 dpi PNG。
"""
from pathlib import Path
import math, base64, json, subprocess
from xml.sax.saxutils import escape
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor
from reportlab.lib.units import mm
out=Path(__file__).resolve().parent
root=out.parents[2]
data=root/'dataset/brisc2025_detection'
sample='test/brisc2025_test_00342_me_ax_t1.jpg'
jpg=data/'images'/sample
ann=json.loads((data/'annotations/instances_test.json').read_text(encoding='utf8'))
ex=next(i for i in ann['images'] if i['file_name']==sample)
bbox=next(i['bbox'] for i in ann['annotations'] if i['image_id']==ex['id'])
for f,file in zip(['cn','cnb','en','enb','mi'],['msyh.ttc','msyhbd.ttc','arial.ttf','arialbd.ttf','timesi.ttf']):
    fm.registerFont(TTFont(f,'C:/Windows/Fonts/'+file))
W=1850
k=180*mm/W
ink='#182737'; gray='#435569'; line='#394D60'; edge='#98A9B8'; pale='#F0F4F7'; white='#FFFFFF'
a=('#007B74','#D5F2EA'); b=('#B6560D','#FFE7CD'); d=('#5651A4','#E7E5FC')
base=('#738799',pale)
def start(name,height):
    global c,sv,H,dest
    dest=out/name
    H=height
    c=Canvas(str(dest)+'.pdf',pagesize=(W*k,H*k),initialFontName='en')
    c.setTitle("脑肿瘤检测网络的三尺度结构")
    c.scale(k,k)
    sv=[f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="180mm" height="{H*180/W:.4f}mm" viewBox="0 0 {W} {H}">']
    rect(0,0,W,H,white,None)
def finish():
    c.save()
    (Path(str(dest)+'.svg')).write_text('\n'.join(sv+['</svg>']),encoding='utf8')
    subprocess.run(['pdftoppm','-r','600','-singlefile','-png',str(dest)+'.pdf',str(dest)],check=True)
def group(id):sv.append(f'<g id="{id}">')
def end():sv.append('</g>')
def paint(fill,col,lw):
    if fill: c.setFillColor(HexColor(fill))
    if col: c.setStrokeColor(HexColor(col))
    c.setLineWidth(lw)
    return f'fill="{fill or "none"}" stroke="{col or "none"}" stroke-width="{lw}"'
def rect(x,y,w,h,fill=white,col=edge,r=0,lw=2):
    att=paint(fill,col,lw)
    c.roundRect(x,H-y-h,w,h,r,stroke=int(bool(col)),fill=int(bool(fill)))
    sv.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" {att}/>')
def dot(x,y,r=5,fill=line,col=None,lw=2):
    att=paint(fill,col,lw)
    c.circle(x,H-y,r,stroke=int(bool(col)),fill=int(bool(fill)))
    sv.append(f'<circle cx="{x}" cy="{y}" r="{r}" {att}/>')
def path(*pts,col=line,lw=2.6,fill=None):
    att=paint(fill,col,lw)
    p=c.beginPath()
    p.moveTo(pts[0][0],H-pts[0][1])
    for x,y in pts[1:]:p.lineTo(x,H-y)
    if fill:p.close()
    c.drawPath(p,stroke=int(bool(col)),fill=int(bool(fill)))
    tag='polygon' if fill else 'polyline'
    s=' '.join(f'{x},{y}' for x,y in pts)
    sv.append(f'<{tag} points="{s}" {att}/>')
def arr(*pts,col=line,lw=2.8,n=12):
    x,y=pts[-1];u,v=pts[-2]
    l=math.hypot(x-u,y-v)
    assert l>=n,(x,y,u,v)
    dx=(x-u)/l;dy=(y-v)/l
    path(*pts[:-1],(x-dx*n*.8,y-dy*n*.8),col=col,lw=lw)
    x1=x-dx*n;y1=y-dy*n
    path((x,y),(x1-dy*n*.46,y1+dx*n*.46),(x1+dy*n*.46,y1-dx*n*.46),fill=col,col=None)
def txt(x,y,s,size=25,bold=False,color=ink,italic=False,align='middle'):
    s=str(s)
    f='mi' if italic else ('cn' if any(ord(ch)>1000 and ch not in '−×′…' for ch in s) else 'en')+('b' if bold else '')
    baseline=y+size*(.365 if f.startswith('cn') else .345)
    w=fm.stringWidth(s,f,size)
    l=x-{'middle':.5,'start':0,'end':1}[align]*w
    assert 0<=l<=W-w,(s,l,w)
    c.setFont(f,size); c.setFillColor(HexColor(color));c.drawString(l,H-baseline,s)
    family='Times New Roman' if italic else 'Microsoft YaHei' if f.startswith('cn') else 'Arial'
    sv.append(f'<text x="{x}" y="{baseline}" text-anchor="{align}" font-family="{family}" font-weight="{700 if bold else 400}" font-style="{"italic" if italic else "normal"}" font-size="{size}" fill="{color}">{escape(s)}</text>')
def box(x,y,w,h,s,p=base,size=25,bold=False,r=7):
    rect(x-w/2,y-h/2,w,h,p[1],p[0],r,2.8 if p!=base else 2)
    txt(x,y,s,size,bold)
def mathlabel(x,y,letter,idx):
    txt(x-5,y,letter,30,italic=True)
    txt(x+10,y+9,idx,20)
def mri(x,y,w,show=False):
    c.drawImage(str(jpg),x,H-y-w,w,w)
    blob=base64.b64encode(jpg.read_bytes()).decode()
    sv.append(f'<image x="{x}" y="{y}" width="{w}" height="{w}" xlink:href="data:image/jpeg;base64,{blob}"/>')
    if show:
        xx,yy,ww,hh=[q*w/ex['width'] for q in bbox]
        rect(x+xx,y+yy,ww,hh,None,'#38F19A',0,3.6)
def join(x,y,s='C'):
    dot(x,y,20,white,line,2.5)
    txt(x,y,s,24,True)
def tensor(x,y,i):
    w,h=[(74,53),(59,42),(44,31)][i-3]
    for j in (2,1,0):
        xx=x-w/2-7+7*j; yy=y-h/2+7-7*j
        rect(xx,yy,w,h,['#EBF3FA','#C7DBEB','#93B3CD'][j],'#567891',1,1.8)
    if i<5:
        for j in range(1,6-i):
            dx=w*j/(6-i);dy=h*j/(6-i)
            path((xx+dx,yy+1),(xx+dx,yy+h-1),col='#ADC6DB',lw=1.25)
            path((xx+1,yy+dy),(xx+w-1,yy+dy),col='#ADC6DB',lw=1.25)
def heading(x1,x2,label):
    mid=(x1+x2)/2
    txt(mid,28,label,30,True)
    s=fm.stringWidth(label,'cnb',30)/2+18
    for x,y in [(x1,mid-s),(mid+s,x2)]:path((x,29),(y,29),col=edge,lw=2)

def main():
    group('backbone')
    heading(16,345,'骨干网络')
    heading(372,1435,'混合编码器')
    heading(1464,1834,'解码与检测')
    mri(14,65,146)
    txt(87,238,'MRI 切片',25,True)
    arr((160,87),(201,87))
    box(273,87,144,46,'Stem',size=26)
    for i,y in enumerate((158,240,400,560),1):
        arr((273,110 if i==1 else [0,0,188,270,430][i]),(273,y-30),n=10)
        rect(201,y-30,144,60,a[1],a[0],7,2.7)
        txt(273,y-13,f'Stage {i}',22)
        txt(273,y+13,'LGSR',26,True)
    txt(90,304,'HGNetv2-B0',24,True)
    path((16,339),(171,339),col=edge,lw=1.7)
    for y,s,cap in [(381,'C','通道拼接'),(445,'S','展平拼接'),(509,'','特征分流')]:
        if s:join(39,y,s)
        else:
            path((18,y),(60,y));path((39,y),(39,y-18));dot(39,y)
        txt(74,y,cap,23,align='start')
    end()
    group('encoder')
    for x,s in [(412,'特征层'),(550,'通道投影'),(849,'自顶向下融合'),(1225,'自底向上融合')]:
        txt(x,91,s,26,True)
    for x1,x2 in [(373,452),(484,616),(651,1047),(1070,1435)]:
        path((x1,120),(x2,120),lw=1.8,col=edge)
    for i,y in enumerate([240,400,560],3):
        off=[44,37,29][i-3]
        arr((345,y),(412-off,y))
        tensor(412,y,i)
        mathlabel(411,y-60,'S',i)
        txt(412,y+55,'1/'+str(2**i),23,color=gray)
        arr((412+off,y),(493,y))
        box(550,y,114,57,'1×1 卷积',size=23)
    arr((607,560),(628,560))
    box(671,560,86,55,'AIFI',size=24,bold=True)
    # Top-down fusion, then bottom-up aggregation. The middle row is sequential.
    arr((714,560),(1260,560))
    arr((607,400),(721,400))
    arr((607,240),(908,240))
    for x,y in [(741,560),(928,400)]:
        dot(x,y)
        arr((x,y),(x,y-51))
        box(x,y-80,140,58,'GDSU',b,28,True)
        arr((x,y-109),(x,y-140))
        txt(x-88,y-80,'×2',24,True,align='end')
    for x,y in [(1104,240),(1280,400)]:
        dot(x,y)
        arr((x,y),(x,y+53))
        box(x,y+80,148,54,'下采样 ×2',base,23)
        arr((x,y+107),(x,y+140))
    for x,y in [(741,400),(928,240),(1104,400),(1280,560)]:
        join(x,y)
        arr((x+20,y),(x+39,y))
        box(x+97,y,116,58,'MDCF',d,27,True)
    arr((896,400),(1084,400))
    arr((1083,240),(1485,240),(1485,380))
    arr((1259,400),(1465,400))
    arr((1435,560),(1485,560),(1485,420))
    # 对应第四章式 deim-flow 的尺度对为 1/16 → 1/8 → 1/16。
    txt(778,211,'L',30,italic=True)
    txt(968,371,'H',30,italic=True)
    for i,y,s in [(3,240,'T'),(4,400,'B')]:
        txt(1330,y-31,s,30,italic=True)
        txt(1356,y-31,'=',25)
        mathlabel(1386,y-31,'P',i)
    mathlabel(1460,526,'P',5)
    end()
    group('decoder')
    join(1485,400,'S')
    arr((1505,400),(1535,400),(1535,104),(1574,104))
    box(1700,104,252,66,'查询与参考框初始化',base,25,True)
    arr((1700,137),(1700,178))
    rect(1574,178,252,105,pale,base[0],8,2)
    txt(1700,208,'D-FINE 解码器',28,True)
    txt(1700,251,'逐层细化边界框',24)
    arr((1700,283),(1700,325))
    txt(1700,348,'类别、置信度与边界框',24)
    mri(1605,381,190,True)
    txt(1700,605,'脑膜瘤（标注框示意）',24)
    end()
def lower():
    path((14,655),(1836,655),col=edge,lw=2)
    for x in [621,1230]:
        path((x,685),(x,996),col='#CBD5DF',lw=2)
    for x,p,ab,cap in [(20,a,'LGSR','局部门控与空间重加权'),(647,b,'GDSU','分组定向移位上采样'),(1256,d,'MDCF','多膨胀率上下文融合')]:
        box(x+62,711,124,55,ab,p,28,True)
        txt(x+146,711,cap,27,True,align='start')
    group('local-gate')
    # Two parallel branches in a gated convolution.
    txt(45,820,'X′',32,italic=True)
    arr((69,820),(99,820),(99,782),(134,782),n=11)
    arr((99,820),(99,858),(134,858),n=11)
    dot(99,820)
    box(207,782,146,51,'DWConv',a,25)
    box(207,858,146,51,'Sigmoid',a,25)
    arr((280,782),(326,782),(326,801),n=10)
    arr((280,858),(326,858),(326,839),n=10)
    dot(326,820,18,white,line,2.4);txt(326,820,'×',30)
    arr((344,820),(373,820))
    box(427,820,108,52,'Conv',size=24)
    arr((481,820),(512,820))
    dot(531,820,18,white,line,2.4);txt(531,820,'+',30)
    dot(99,858)
    arr((99,858),(99,901),(531,901),(531,838))
    arr((549,820),(576,820))
    txt(592,820,'Y',29,italic=True)
    box(121,961,184,56,'GDSConv × n',a,24,True)
    arr((213,961),(251,961))
    box(339,961,176,56,'多层特征聚合',base,24)
    arr((427,961),(465,961))
    box(529,961,128,56,'SimAM',a,24,True)
    end()
    group('group-shift')
    # Each marked source moves to the centre in its channel group.
    for i,(dx,dy,lab) in enumerate([(0,-1,'下移'),(0,1,'上移'),(-1,0,'右移'),(1,0,'左移')]):
        x=711+i*143;y=821
        for u in (-1,0,1):
            for v in (-1,0,1):
                chosen=(u,v)==(dx,dy)
                rect(x+u*37-17,y+v*37-17,34,34,b[1] if chosen else '#F3F5F7',b[0] if chosen else edge,2,2 if chosen else 1.4)
        arr((x+dx*40,y+dy*40),(x,y),col=b[0],lw=4,n=14)
        mathlabel(x-32,909,'R',i+1)
        txt(x+22,909,lab,23)
    txt(935,965,'各组移位一格，拼接后经 1×1 卷积混合',24)
    end()
    group('parallel-dilation')
    for i,rate in enumerate([1,3,5]):
        x=1342+i*195;y=835;step=13
        for j in range(12):
            t=(j-5.5)*step
            path((x+t,y-step*5.5),(x+t,y+step*5.5),col='#BBC6D4',lw=1.25)
            path((x-step*5.5,y+t),(x+step*5.5,y+t),col='#BBC6D4',lw=1.25)
        for u in (-rate,0,rate):
            for v in (-rate,0,rate):
                dot(x+u*step,y+v*step,5.1,d[0] if u or v else ink)
        txt(x,936,'d = '+str(rate),26,True)
        txt(x,977,'跨度 '+str(2*rate+1)+' 格',23)
    end()
if __name__=='__main__':
    start('DEIM-overview',1020)
    main()
    lower()
    finish()
    start('DEIM-main',644)
    main()
    finish()
