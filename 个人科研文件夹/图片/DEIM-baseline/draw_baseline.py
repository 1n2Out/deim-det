"""DEIM-D-FINE 结构图。Python 3、ReportLab、Windows 字体及 Poppler 的 pdftoppm。"""
from pathlib import Path
import math, subprocess, base64
from xml.sax.saxutils import escape
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor
from reportlab.lib.units import mm
out=Path(__file__).resolve().parent
for f,file in zip(['cn','cnb','en','enb','mi'],['msyh.ttc','msyhbd.ttc','arial.ttf','arialbd.ttf','timesi.ttf']):
    fm.registerFont(TTFont(f,'C:/Windows/Fonts/'+file))
W=1800
k=180*mm/W
ink='#182737'; gray='#435569'; line='#394D60'; edge='#98A9B8'; pale='#F0F4F7'; white='#FFFFFF'
navy='#23547B'; blue='#39739E'; sky='#D7E8F4'; warm='#A75214'; amber='#E5A253'
base=('#738799',pale)
def start(name,height):
    global c,sv,H,dest
    dest=out/name
    H=height
    c=Canvas(str(dest)+'.pdf',pagesize=(W*k,H*k),initialFontName='en')
    c.setTitle("DEIM-D-FINE 基线检测流程与训练策略")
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
def blend(p,q,t):
    return '#'+''.join('%02X'%round(int(p[i:i+2],16)*(1-t)+int(q[i:i+2],16)*t) for i in [1,3,5])



# 图像仅作为检测器输入，图形化的分布和得分用于说明算法。
jpg=out.parents[2]/'dataset/brisc2025_detection/images/test/brisc2025_test_00347_me_ax_t1.jpg'
def mri(x,y,w):
    c.drawImage(str(jpg),x,H-y-w,w,w)
    blob=base64.b64encode(jpg.read_bytes()).decode()
    sv.append(f'<image x="{x}" y="{y}" width="{w}" height="{w}" xlink:href="data:image/jpeg;base64,{blob}"/>')

def section(y,name,label,col):
    txt(109,y-24,name,39,True)
    txt(109,y+26,label,28,True,color=gray)
    path((221,y-59),(221,y+59),col=col,lw=5)

def plane(x,y,w,h,depth,shade):
    dy=.27*w
    left=x-w/2
    right=x+w/2
    a=(left,y-h/2+dy/2)
    b=(right,y-h/2-dy/2)
    cc=(right,y+h/2-dy/2)
    d=(left,y+h/2+dy/2)
    off=lambda p:(p[0]+depth,p[1]+depth*.46)
    path(a,b,off(b),off(a),fill=blend(white,blue,.24),col=navy,lw=1.6)
    path(b,cc,off(cc),off(b),fill=blend(white,navy,shade+.21),col=navy,lw=1.6)
    path(off(a),off(b),off(cc),off(d),fill=blend(white,blue,shade),col=navy,lw=1.8)
    path(a,off(a),off(d),d,fill=blend(white,navy,shade+.12),col=navy,lw=1.6)

def backbone(x,y):
    group('HGNetv2')
    for dx,w,h,depth,t in [(-83,62,113,9,.14),(-30,52,91,13,.3),(15,42,69,19,.46),(56,33,48,25,.68)]:
        plane(x+dx,y-depth*.23,w,h,depth,t)
    end()

def tiled(x,y,n,s):
    # Two grids are a schematic of multiscale features.
    q=s/n
    for row in range(n):
        for col in range(n):
            level=.11+.74*math.exp(-((col/n-.47)**2+(row/n-.35)**2)/.075)
            rect(x-s/2+q*col,y-s/2+q*row,q,q,blend(white,blue,level),white,0,1.6)
    rect(x-s/2,y-s/2,s,s,None,navy,0,1.7)

def encoder(x,y):
    group('hybrid-encoder')
    tiled(x-70,y-39,5,74)
    tiled(x-70,y+47,3,52)
    arr((x-33,y-39),(x-4,y-39),(x+26,y-11),lw=2.5,n=11)
    arr((x-44,y+47),(x-4,y+47),(x+26,y+11),lw=2.5,n=11)
    for i,t in enumerate([.3,.75,.46,.85,.55,.24]):
        rect(x+37,y-67+i*23,68,18,blend(white,blue,t),navy,1,1.6)
    end()

def decoder(x,y):
    group('decoder-FDR')
    # 两阶段示意采用同一虚线参考框。柱形示意单条边的离散偏移分布。
    for j,weight in enumerate([[1,3,6,9,11,10,8,7,5,3,1],[0,1,2,3,5,9,21,17,5,1,0]]):
        cx=x+(-83 if not j else 83)
        for i,v in enumerate(weight):
            if v:
                value=135*v/sum(weight)
                rect(cx-54+10*i,y+58-value,8,value,blue if j else '#80A6C3',None)
        path((cx-57,y+59),(cx+57,y+59),lw=2.1)
        c.setDash([7,5])
        rect(cx-51,y-73,91,64,None,'#6A8398',0,2.6)
        c.setDash()
        sv[-1]=sv[-1].replace('/>',' stroke-dasharray="7 5"/>')
        if j: rect(cx-24,y-62,72,63,None,navy,0,3.5)
        else: rect(cx-42,y-65,90,65,None,blue,0,3.5)
    arr((x-23,y-8),(x+23,y-8),lw=3,n=13)
    end()

def output(x,y):
    group('predictions')
    for j,sz in enumerate([27,69,42]):
        rect(x-32,y-80+20*j,76,12,'#E4ECF2',None)
        rect(x-32,y-80+20*j,sz,12,navy if j==1 else '#749FBE',None)
    txt(x+68,y-54,'类别得分',29,True,align='start')
    rect(x-31,y+22,73,59,None,navy,0,3)
    for xx,yy in [(x-31,y+22),(x+42,y+22),(x-31,y+81),(x+42,y+81)]:
        rect(xx-4.5,yy-4.5,9,9,navy,None)
    txt(x+68,y+52,'边界框',29,True,align='start')
    end()

def inference():
    section(152,'D-FINE','检测流程',blue)
    y=113
    group('example-input')
    mri(272,32,162)
    end()
    arr((450,y),(500,y),n=15,lw=3.4)
    backbone(626,y)
    arr((756,y),(815,y),n=15,lw=3.4)
    encoder(937,y)
    arr((1061,y),(1120,y),n=15,lw=3.4)
    decoder(1274,y)
    path((1429,y),(1477,y),lw=3)
    dot(1477,y)
    for dy in [-54,52]: arr((1477,y),(1477,y+dy),(1542,y+dy),lw=3,n=14)
    output(1587,y)
    for x,title,note in [(353,'输入图像','脑部 MRI'),(626,'骨干网络','HGNetv2'),(937,'混合编码器','多尺度特征融合'),(1274,'Transformer 解码器','边界偏移分布逐层细化（FDR）')]:
        txt(x,234,title,30,True)
        txt(x,279,note,25,color=gray)
    txt(1650,234,'检测输出',30,True)

def training():
    group('DEIM-training-only')
    rect(9,326,1782,181,'#F5F7F9',None)
    section(416,'DEIM','仅用于训练',warm)
    group('dense-one-to-one')
    # Three ground-truth instances and five candidate queries.
    x=301
    y=416
    for i,j in enumerate([0,2,3]):
        path((x,y-39+i*39),(x+112,y-52+j*26),col=warm,lw=2.8)
    for i in range(3):
        rect(x-9,y-48+i*39,18,18,'#F8D7A9',warm,1,2.3)
    for j in range(5):
        hit=j in (0,2,3)
        dot(x+112,y-52+j*26,8,blue if hit else white,navy if hit else edge,1.8)
    txt(470,385,'稠密一对一匹配（Dense O2O）',29,True,align='start')
    txt(470,441,'通过数据增强提高单幅图像的目标密度',25,color=gray,align='start')
    end()
    path((983,360),(983,473),col='#B6C5D2',lw=2)
    group('MAL')
    rect(1044,382,99,85,sky,navy,0,3)
    rect(1074,362,96,78,None,warm,0,3)
    rect(1074,382,69,58,'#F9DBB4',None)
    path((1074,382),(1143,382),(1143,440),col=navy,lw=3)
    path((1074,382),(1074,440),(1143,440),col=warm,lw=3)
    txt(1220,385,'匹配质量感知损失（MAL）',29,True,align='start')
    txt(1220,441,'根据匹配框的 IoU 调整正样本分类目标',25,color=gray,align='start')
    end()
    end()

if __name__=='__main__':
    start('DEIM-D-FINE',516)
    inference()
    training()
    finish()
