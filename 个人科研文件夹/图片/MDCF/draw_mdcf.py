"""MDCF 结构图。Python 3、ReportLab、Windows 字体及 Poppler 的 pdftoppm。"""
from pathlib import Path
import math, subprocess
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
purple=('#5651A4','#E7E5FC')
base=('#738799',pale)
def start(name,height):
    global c,sv,H,dest
    dest=out/name
    H=height
    c=Canvas(str(dest)+'.pdf',pagesize=(W*k,H*k),initialFontName='en')
    c.setTitle("MDCF 多膨胀率上下文融合")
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
def sub(x,y,letter,idx):
    txt(x-5,y,letter,30,italic=True)
    txt(x+10,y+9,idx,21,italic=idx=='j')


def mi(x,y,s,sz=30):
    txt(x,y,s,sz,italic=True)

def title(x,y,k,tt):
    txt(x,y,k,38,True,align='start')
    txt(x+50,y+2,tt,30,True,align='start')

def op(x,y,s,r=21):
    dot(x,y,r,white,line,2.6)
    txt(x,y-1,s,r*1.57)

def blend(p,q,t):
    return '#'+''.join('%02X'%round(int(p[i:i+2],16)*(1-t)+int(q[i:i+2],16)*t) for i in [1,3,5])

def tensor(x,y,col):
    for i in [2,1,0]:
        xx=x-36+i*9
        yy=y-19-i*9
        rect(xx,yy,54,56,blend(white,col,[.14,.35,.6][i]),col,2,2)
    for i in (1,2):
        path((xx+18*i,yy+1),(xx+18*i,yy+55),col=blend(white,col,.53),lw=1.35)
        path((xx+1,yy+56*i/3),(xx+53,yy+56*i/3),col=blend(white,col,.53),lw=1.35)



rates=(1,3,5)
tones={1:'#5750AC',3:'#087E7B',5:'#BC560D'}
stride_pair=(16,32)
def node(x,y,width,top,bottom,palette=base,h=80):
    rect(x-width/2,y-h/2,width,h,palette[1],palette[0],8,2.6 if palette!=base else 2)
    txt(x,y-16,top,25,True)
    txt(x,y+16,bottom,24)

def conv(x,y):
    node(x,y,90,'1×1','Conv')

def channel_join(x,y):
    dot(x,y,21,white,line,2.5)
    txt(x,y,'C',24,True)

def symbol(x,y,rate,s=10):
    color=tones[rate]
    if rate==1:
        dot(x,y,s,color)
    elif rate==3:
        q=s*.93
        rect(x-q,y-q,2*q,2*q,color,None,1)
    else:
        q=s*1.23
        path((x-q,y),(x,y-q),(x+q,y),(x,y+q),fill=color,col=None)

def outer():
    group('a-MDCF')
    title(18,26,'a','MDCF 的跨尺度特征分流与聚合')
    txt(564,30,'以两个 C3k 处理单元为例',24,color=gray,align='start')
    y=146
    tensor(61,y,'#506F8B')
    mi(61,84,'J',31)
    txt(61,215,'2C',24)
    arr((97,y),(127,y))
    conv(172,y)
    arr((217,y),(245,y))
    node(290,y,90,'通道','均分')
    arr((290,y+40),(290,248))
    sub(254,214,'Q',0)
    arr((335,y),(410,y))
    for j in range(2):
        x=367+169*j
        dot(x,y)
        sub(x,105,'Q',j+1)
        arr((x,y),(x,248))
        rect(x+43,y-39,100,78,purple[1],purple[0],7,2.8)
        sub(x+93,y-18,'K',j+1)
        txt(x+93,y+17,'C3k',25,True)
    arr((510,y),(579,y))
    arr((679,y),(705,y),(705,248))
    sub(705,105,'Q',3)
    rect(239,248,505,60,pale,base[0],7,2.3)
    txt(350,278,'通道拼接',25,True)
    txt(439,278,'[',31)
    for i in range(4):
        sub(469+i*58,277,'Q',i)
        if i<3:txt(498+i*58,278,',',26)
    txt(674,278,']',31)
    mi(691,288,'c',22)
    arr((744,278),(770,278),(770,y),(794,y))
    conv(839,y)
    arr((884,y),(912,y))
    mi(946,y,'F(J)',29)
    txt(942,194,'C',24)
    txt(184,215,'短路径',23,color=gray)
    end()

def inner():
    group('b-C3k')
    title(1012,26,'b','C3k 处理单元')
    sub(1305,28,'K','j')
    channel_join(1593,30)
    txt(1684,30,'通道拼接',23)
    y=188
    sub(1028,y,'Q','j')
    arr((1050,y),(1080,y),(1080,121),(1108,121))
    arr((1080,y),(1080,257),(1108,257))
    dot(1080,y)
    conv(1153,121)
    conv(1153,257)
    arr((1198,121),(1226,121))
    node(1311,121,170,'多膨胀率','残差单元',purple,85)
    arr((1396,121),(1424,121))
    node(1509,121,170,'多膨胀率','残差单元',purple,85)
    arr((1594,121),(1623,121),(1623,167))
    arr((1198,257),(1623,257),(1623,209))
    txt(1400,230,'短路径',24,color=gray)
    channel_join(1623,y)
    arr((1644,y),(1673,y))
    conv(1718,y)
    arr((1718,y+40),(1718,264))
    mi(1705,288,'Q')
    mi(1737,297,'j+1',21)
    end()

def residual():
    group('c-residual')
    title(18,373,'c','多膨胀率残差单元')
    op(646,375,'+',17)
    txt(733,375,'逐元素加法',23)
    dot(849,375,5)
    txt(913,375,'特征分流',23)
    y=615
    mi(37,y,'Z',34)
    mi(38,y+43,'C′',26)
    arr((61,y),(115,y))
    dot(87,y)
    node(183,y,136,'共享卷积','3×3 Conv')
    arr((251,y),(282,y))
    tensor(318,y,'#6966AF')
    mi(318,y-69,'A',32)
    mi(318,y+69,'C′/2',27)
    path((354,y),(387,y))
    dot(387,y)
    # 拼接条带的高度按三个分支的输出通道数绘制，比例为 2:1:1。
    txt(733,425,'通道拼接',24,True)
    for i,d in enumerate(rates):
        yy=y+(i-1)*94
        col=tones[d]
        group('conv-d'+str(d))
        arr((387,y),(387,yy),(424,yy))
        rect(424,yy-37,178,74,blend(white,col,.115),col,8,2.5)
        txt(513,yy-14,'3×3 Conv',24,True)
        mi(510,yy+17,f'd = {d}',27)
        arr((602,yy),(679,yy))
        sub(639,yy-25,'V',d)
        end()
    for d,yy,hh,lab in [(1,452,144,'C′'),(3,596,72,'C′/2'),(5,668,72,'C′/2')]:
        col=tones[d]
        rect(679,yy,108,hh,blend(white,col,.18),col,0,2.3)
        mi(733,yy+hh/2,lab,27)
    mi(733,764,'2C′',26)
    arr((787,y),(818,y))
    conv(863,y)
    arr((908,y),(931,y))
    op(952,y,'+')
    arr((87,y),(87,794),(952,794),(952,y+21))
    rect(455,776,130,36,white,None)
    txt(520,794,'残差连接',24,color=gray)
    arr((952,y-21),(952,512))
    mi(952,482,'Z′',33)
    mi(916,535,'C′',26)
    end()

def sample_grid(x,y,step):
    # Each branch uses the same local feature map A and the same centre.
    h=step*5.5
    rect(x-h,y-h,2*h,2*h,'#FCFDFE',edge,0,1.8)
    for j in range(1,11):
        v=(j-5.5)*step
        path((x+v,y-h),(x+v,y+h),col='#BBC9D6',lw=1.4)
        path((x-h,y+v),(x+h,y+v),col='#BBC9D6',lw=1.4)
    combined=set()
    for d in reversed(rates):
        group('grid-d'+str(d))
        coords={(u*d,v*d) for u in [-1,0,1] for v in [-1,0,1]}
        assert len(coords)==9
        combined.update(coords)
        for u,v in sorted(coords-{(0,0)}):
            symbol(x+step*u,y+step*v,d,step*.34)
        end()
    assert len(combined)==25
    dot(x,y,step*.39,ink)
    txt(x,y-2,'p',22,color=white,italic=True)

def sample_view():
    group('d-sampling')
    title(1012,373,'d','同一特征图 A 上的三组九点采样')
    sample_grid(1199,604,31)
    for idx,d in enumerate(rates):
        y=465+idx*125
        symbol(1418,y,d,11)
        txt(1485,y,'d = '+str(d),26,True)
        txt(1649,y,'间隔 '+str(d)+' 格',24)
        step=25; cx=1575; cy=y+44
        for u in range(-5,6):
            rect(cx+(u-.5)*step,cy-step/2,step,step,blend(white,tones[d],.105) if abs(u)<=d else white,'#B4C4D1',0,1.25)
        for u in [-d,d]:
            symbol(cx+u*step,cy,d,8)
        dot(cx,cy,7.8,ink)
        txt(cx,cy+36,'单轴跨度 '+str(2*d+1)+' 格',23)
    dot(1060,807,8,ink)
    txt(1199,807,'三组共用中心位置 p',23)
    end()

def pitch():
    group('e-spacings')
    title(18,884,'e','双向融合时的采样中心间距')
    txt(507,887,'以膨胀率 d = 3 为例',24,color=gray,align='start')
    for i,stride in enumerate(stride_pair):
        y=990+105*i
        txt(125,y,('细尺度' if i==0 else '粗尺度')+f'  步幅 {stride}',24,True)
        dx=stride*3.25
        cx=605
        for j in range(-6//(i+1),6//(i+1)+1):
            rect(cx+(j-.5)*dx,y-19,dx,38,'#F1F5F9','#94AABD',0,1.6)
        for j in [-3,3]:
            symbol(cx+j*dx,y,3,12)
        dot(cx,y,12,ink)
        path((cx,y-23),(cx,y-46),(cx+3*dx,y-46),(cx+3*dx,y-23),lw=2)
        rect(cx+1.5*dx-49,y-62,98,31,white,None)
        txt(cx+1.5*dx,y-46,str(3*stride)+' 像素',23)
    path((994,906),(994,1134),col='#BDCBD6',lw=1.7)
    txt(1394,884,'相邻采样中心在输入图像上的间距（像素）',25,True)
    for j,d in enumerate(rates):
        x=1310+j*181
        symbol(x-53,961,d,9)
        txt(x+12,961,'d = '+str(d),25,True)
    txt(1119,961,'特征步幅',24,True)
    path((1032,992),(1771,992),col=edge,lw=2)
    for i,s in enumerate(stride_pair):
        y=1026+i*68
        txt(1119,y,s,25)
        for j,d in enumerate(rates):
            txt(1310+j*181,y,s*d,26,j==1)
    path((1032,1060),(1771,1060),col='#D1DBE4',lw=1.8)
    path((1032,1128),(1771,1128),col=edge,lw=2)
    end()

def build(detailed):
    start('MDCF' if detailed else 'MDCF-compact',1160 if detailed else 842)
    outer()
    inner()
    path((15,332),(1785,332),col=edge,lw=2)
    path((991,15),(991,309),col='#BFCBD5',lw=1.8)
    path((991,361),(991,819),col='#BFCBD5',lw=1.8)
    residual()
    sample_view()
    if detailed:
        path((15,843),(1785,843),col=edge,lw=2)
        pitch()
    finish()

if __name__=='__main__':
    build(True)
    build(False)
