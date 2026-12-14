"""LGSR 结构图。Python 3、ReportLab、Windows 字体及 Poppler 的 pdftoppm。"""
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
a=('#007B74','#D5F2EA'); b=('#2C649F','#E0EDFF')
base=('#738799',pale)
def start(name,height):
    global c,sv,H,dest
    dest=out/name
    H=height
    c=Canvas(str(dest)+'.pdf',pagesize=(W*k,H*k),initialFontName='en')
    c.setTitle("LGSR 局部门控与空间重加权")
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
    txt(x+10,y+9,idx,20)


def mi(x,y,s,sz=30):
    txt(x,y,s,sz,italic=True)

def ut(x,y):
    mi(x,y,'U',31)
    txt(x,y-16,'~',27)

def title(x,y,k,tt):
    txt(x,y,k,38,True,align='start')
    txt(x+50,y+2,tt,30,True,align='start')

def op(x,y,s,r=21):
    dot(x,y,r,white,line,2.6)
    txt(x,y-1,s,r*1.57)

def dashed(*pts):
    # Optional block shortcut. Keep this as an editable polyline in SVG.
    c.setDash([12,8])
    path(*pts,col=gray,lw=2.6)
    sv[-1]=sv[-1].replace('/>',' stroke-dasharray="12 8"/>')
    c.setDash()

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

def aggregate():
    group('a-LGSR')
    title(18,26,'a','LGSR 的逐层传递与多层特征聚合')
    txt(545,30,'（以三个 GDSConv 单元为例）',24,color=gray,align='start')
    y=172
    dashed((91,135),(91,82),(1644,82),(1644,141))
    arr((1644,135),(1644,151),n=12,col=gray)
    rect(754,62,225,38,white,None)
    txt(866,82,'块级残差（可选）',24,color=gray)
    for i in range(4):
        x=91+i*266
        group('stage-feature-'+str(i))
        tensor(x,y,'#586F83' if not i else a[0])
        sub(x-33,y+60,'F',i)
        if i<3:
            arr((x+36,y),(x+59,y))
            box(x+133,y,148,62,'GDSConv',a,27,True)
            arr((x+207,y),(x+230,y))
        arr((x,y+37),(x,263))
        end()
    rect(46,263,884,64,pale,base[0],8,2.2)
    txt(358,295,'沿通道拼接',26,True)
    txt(462,294,'[',33)
    for j in range(4):
        sub(492+54*j,294,'F',j)
        if j<3: txt(520+54*j,295,',',25)
    txt(682,294,']',33)
    mi(700,305,'c',23)
    arr((930,295),(971,295),(971,y),(1005,y))
    rect(1005,y-31,154,62,pale,base[0],7,2.1)
    txt(1065,y,'通道映射',24)
    mi(1131,y-2,'φ',32)
    arr((1159,y),(1190,y))
    tensor(1226,y,'#506F8B')
    mi(1226,235,'U')
    arr((1262,y),(1305,y))
    box(1384,y,158,62,'SimAM',b,29,True)
    arr((1463,y),(1501,y))
    tensor(1537,y,b[0])
    ut(1537,237)
    arr((1573,y),(1623,y))
    op(1644,y,'+')
    arr((1665,y),(1704,y))
    tensor(1740,y,b[0])
    txt(1740,236,'输出',25)
    for x,s,desc in [(1050,'×','逐元素乘法'),(1310,'+','逐元素加法'),(1570,'','特征分流')]:
        if s: op(x,298,s,18)
        else:
            path((x-20,298),(x+20,298))
            path((x,298),(x,279))
            dot(x,298)
        txt(x+35,298,desc,24,align='start')
    end()

def conv(x,y,subscript):
    rect(x-55,y-28,110,56,pale,base[0],7,2)
    txt(x-12,y,'Conv',25)
    txt(x+32,y+10,subscript,19)

def gated():
    group('b-GDSConv')
    title(18,394,'b','GDSConv 对局部响应的门控调节')
    y=549
    mi(34,y,'X',32)
    arr((57,y),(85,y))
    box(127,y,84,56,'BN',size=26)
    arr((169,y),(197,y))
    conv(252,y,'in')
    arr((307,y),(343,y),(343,480),(396,480))
    arr((343,y),(343,618),(396,618))
    dot(343,y)
    mi(310,495,'X′',31)
    box(471,480,150,59,'DWConv',a,26,True)
    box(471,618,150,59,'Sigmoid',a,26,True)
    arr((546,480),(603,480),(603,528))
    arr((546,618),(603,618),(603,570))
    mi(575,454,'V')
    mi(575,649,'G')
    op(603,y,'×')
    arr((624,y),(653,y))
    conv(708,y,'out')
    arr((763,y),(796,y))
    op(817,y,'+')
    arr((838,y),(859,y))
    mi(875,y,'Y',32)
    arr((343,618),(343,688),(817,688),(817,570))
    dot(343,618)
    rect(498,671,159,34,white,None)
    txt(556,688,'单元残差',24,color=gray)
    mi(633,687,'X′',29)
    end()

def spatial():
    group('c-SimAM')
    title(924,394,'c','SimAM 对聚合特征的空间重加权')
    y=549
    mi(948,y,'U',32)
    arr((971,y),(1010,y),(1010,480),(1062,480))
    dot(1010,y)
    rect(1062,449,239,62,b[1],b[0],8,2.5)
    txt(1181,480,'通道内均值与方差',25,True)
    arr((1301,480),(1388,480),(1388,530))
    mi(1349,451,'μ',29)
    mi(1362,460,'c',20)
    txt(1377,451,',',23)
    mi(1397,451,'s',29)
    mi(1409,460,'c',20)
    txt(1410,439,'2',18)
    arr((1010,y),(1010,594),(1192,594))
    mi(1067,564,'t',28)
    txt(1088,564,'=',24)
    mi(1114,564,'U',28)
    mi(1138,573,'c,p',19)
    rect(1192,530,288,128,b[1],b[0],7,2.5)
    # 1/2 + (t-mu_c)^2 / [4(s_c^2+lambda)]
    txt(1219,571,'1',26)
    path((1204,594),(1234,594),col=ink,lw=1.8)
    txt(1219,616,'2',26)
    txt(1255,594,'+',28)
    mi(1369,568,'(t − μ   )',29)
    mi(1393,578,'c',20)
    txt(1423,554,'2',20)
    path((1284,594),(1455,594),col=ink,lw=1.8)
    txt(1314,620,'4(',27)
    mi(1340,620,'s',30)
    mi(1354,630,'c',20)
    txt(1354,610,'2',18)
    txt(1382,620,'+',27)
    mi(1409,620,'λ',30)
    txt(1428,620,')',27)
    arr((1480,594),(1507,594))
    box(1574,594,134,58,'Sigmoid',b,25,True)
    arr((1641,594),(1683,594))
    mi(1661,562,'A')
    op(1704,594,'×')
    arr((1725,594),(1754,594))
    ut(1772,594)
    arr((1010,594),(1010,688),(1704,688),(1704,615))
    dot(1010,594)
    rect(1084,667,58,40,white,None)
    mi(1113,687,'U')
    end()

def matrix(x,y,vals,col,vmax,digits):
    # Left and right entries of the middle row are the two positions compared.
    for row in range(3):
        for j in range(3):
            v=vals[row*3+j]
            cx=x+(j-1)*65
            cy=y+(row-1)*51
            selected=row==1 and j!=1
            rect(cx-31,cy-24,62,48,blend(white,col,.045+.33*v/vmax),col if selected else None,2,2.7)
            txt(cx,cy,f'{v:.{digits}f}',24,selected)

def examples():
    group('numerical-examples')
    v=[1,2,1,2,2,2,1,2,1]
    g=[.3,.4,.6,.2,.5,.8,.4,.6,.7]
    vg=[x*y for x,y in zip(v,g)]
    u=[1,1,1,.5,1,1.5,1,1,1]
    mu=sum(u)/len(u)
    var=sum((z-mu)**2 for z in u)/(len(u)-1)
    weights=[1/(1+math.exp(-.5-(t-mu)**2/(4*(var+1e-4)))) for t in u]
    output=[x*y for x,y in zip(weights,u)]
    assert mu==1 and var==.0625 and weights[3]==weights[5] and round(output[5],2)==1.23
    for offset,color,labels,values in [
        (0,a[0],['邻域响应 V','门控系数 G','门控后响应'],[(v,2,0),(g,1,1),(vg,2,1)]),
        (904,b[0],['聚合特征 U','空间权重 A','加权后特征'],[(u,1.5,1),(weights,1,2),(output,1.5,2)])]:
        for idx,(vals,vmax,digits) in enumerate(values):
            xx=offset+146+302*idx
            txt(xx,776,labels[idx],25,True)
            matrix(xx,884,vals,color,vmax,digits)
        op(297+offset,884,'×',18)
        txt(599+offset,884,'=' if not offset else '≈',35)
    txt(448,1010,'数值示例　相同响应经不同门值调节，分别得到 0.4 和 1.6',24)
    txt(1352,1010,'数值示例　0.5 和 1.5 与均值 1 等距，权重均约为 0.82',24)
    end()

def build(detail):
    start('LGSR' if detail else 'LGSR-compact',1050 if detail else 728)
    aggregate()
    path((15,354),(1785,354),col=edge,lw=2)
    path((900,380),(900,H-20),col='#BAC7D1',lw=1.8)
    gated()
    spatial()
    if detail:
        for x in [20,925]:
            path((x,734),(x+855,734),col='#C4CFD9',lw=1.7)
        examples()
    finish()
if __name__=='__main__':
    build(True)
    build(False)
