"""GDSU 结构图。Python 3、ReportLab、Windows 字体及 Poppler 的 pdftoppm。"""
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
accent=('#B6560D','#FFE7CD')
base=('#738799',pale)
def start(name,height):
    global c,sv,H,dest
    dest=out/name
    H=height
    c=Canvas(str(dest)+'.pdf',pagesize=(W*k,H*k),initialFontName='en')
    c.setTitle("GDSU 分组定向移位上采样")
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

def title(x,y,k,tt):
    txt(x,y,k,38,True,align='start')
    txt(x+50,y+2,tt,30,True,align='start')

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



# 行号向下递增，列号向右递增。位移为正时，读取负方向的邻点。
colors=['#C15B09','#2368AE','#007F77','#7853A5']
moves=[(1,0),(-1,0),(0,1),(0,-1)]
directions=['下移','上移','右移','左移']
sources=['上方','下方','左侧','右侧']
p=(1,1)
def origin(row,col,shift=(0,0),h=4,w=4):
    dr,dc=shift
    return (row-dr)%h,(col-dc)%w
def index(pos):
    return pos[0]*4+pos[1]+1
ids=[index(origin(*p,m)) for m in moves]
assert ids==[2,10,5,7] and index(p)==6

def stage(x,y,w,top,bottom,palette=base):
    rect(x-w/2,y-46,w,92,palette[1],palette[0],8,2.2)
    txt(x,y-17,top,26,True)
    txt(x,y+18,bottom,24)

def arrow_shift(x,y,n,half=18):
    dy,dx=moves[n]
    arr((x-dx*half,y-dy*half),(x+dx*half,y+dy*half),col=colors[n],lw=4,n=14)

def replicate(x,y,repeats):
    # A 2×2 input and its 4×4 nearest-neighbour replication.
    step=46 if repeats==1 else 36
    n=2*repeats
    x0=x-n*step/2
    y0=y-n*step/2
    for i in range(n):
        for j in range(n):
            k=2*(i//repeats)+j//repeats
            u,v=x0+j*step,y0+i*step
            rect(u,v,step,step,[accent[1],'#E9F1F8','#CDDEEC','#F2F5F7'][k],edge,0,1.35)
            mi(u+step/2,v+step/2-2,'abcd'[k],26)
    rect(x0,y0,step*repeats,step*repeats,None,accent[0],0,2.8)

def overview():
    group('a-GDSU')
    title(18,27,'a','GDSU 的上采样与跨尺度拼接')
    y=162
    group('nearest-neighbor')
    replicate(83,y,1)
    mi(83,83,'H',31)
    mi(90,261,'C × h × w',25)
    arr((129,y),(291,y))
    txt(210,y-31,'最近邻',25,True)
    txt(210,y+31,'上采样 ×2',23)
    replicate(363,y,2)
    mi(363,67,'P',31)
    mi(363,261,'C × 2h × 2w',25)
    end()
    group('depthwise')
    arr((435,y),(466,y))
    stage(558,y,184,'3×3 DWConv','逐通道卷积')
    arr((650,y),(676,y))
    box(716,y,80,62,'BN',size=26,bold=True)
    arr((756,y),(788,y))
    box(844,y,112,62,'ReLU',size=26,bold=True)
    arr((900,y),(980,y))
    mi(939,y-30,'R')
    end()
    group('shift-and-mix')
    rect(980,y-60,208,120,accent[1],accent[0],9,3)
    txt(1084,y-27,'分组定向移位',28,True)
    for k in range(4):
        arrow_shift(1015+46*k,y+21,k,17)
    arr((1188,y),(1225,y))
    stage(1305,y,160,'1×1 Conv','逐点卷积')
    arr((1385,y),(1445,y))
    tensor(1481,y,accent[0])
    mi(1481,92,'U(H)',31)
    mi(1481,261,'C × 2h × 2w',25)
    end()
    group('fusion-outside-GDSU')
    arr((1517,y),(1584,y))
    dot(1606,y,22,white,line,2.6)
    txt(1606,y,'C',25,True)
    arr((1606,85),(1606,140))
    txt(1581,62,'横向特征',24,True,align='end')
    mi(1606,62,'L',30)
    txt(1631,62,'（不移位）',23,align='start')
    arr((1628,y),(1661,y))
    box(1723,y,124,60,'MDCF',('#5651A4','#E7E5FC'),27,True)
    txt(1635,219,'跨尺度拼接',23,color=gray)
    end()
    end()

def shift_grid(cx,cy,k=None):
    # Cell numbers are source positions, not channel values.
    step=48
    x0,y0=cx-2*step,cy-2*step
    shift=(0,0) if k is None else moves[k]
    for i in range(4):
        for j in range(4):
            pos=origin(i,j,shift)
            label=index(pos)
            x,y=x0+j*step,y0+i*step
            at_p=(i,j)==p
            is_source=(k is None and label in ids)
            if is_source:
                col=colors[ids.index(label)]
                fill=blend(white,col,.23)
            elif at_p and k is not None:
                col=colors[k]
                fill=blend(white,col,.23)
            else:
                col=None
                fill='#EFF3F7'
            rect(x+1.5,y+1.5,step-3,step-3,fill,None,2)
            if is_source:
                rect(x+2,y+2,step-4,step-4,None,col,2,2.4)
            txt(x+step/2,y+step/2,label,26 if (at_p or is_source) else 23,at_p or is_source,ink if (at_p or is_source) else gray)
    rect(x0+step+1.5,y0+step+1.5,step-3,step-3,None,ink,2,3.4)

def four_groups():
    group('b-circular-shift')
    title(18,331,'b','四组特征的定向循环移位')
    txt(489,332,'每组含 C/4 个通道，各移一格',24,color=gray,align='start')
    rect(1064,317,28,28,white,ink,2,3)
    txt(1105,331,'目标位置',24,align='start')
    mi(1220,330,'p')
    txt(1290,331,'数字表示移位前的空间位置编号',24,align='start',color=gray)
    y=553
    group('input-location-indices')
    txt(145,410,'移位前',26,True)
    mi(211,410,'R')
    shift_grid(167,y)
    mi(166,675,'C × 2h × 2w',24)
    txt(196,725,'目标位置 p 的通道拼接',24,True)
    end()
    # Equal channel split into four branches, then concatenation in R1..R4 order.
    arr((266,y),(314,y))
    rect(314,445,63,204,pale,base[0],7,2)
    for j,t in enumerate('通道均分'):
        txt(345,489+j*38,t,26,True)
    xs=[577,921,1265,1609]
    path((377,y),(417,y),(417,378),(xs[-1],378))
    for k,x in enumerate(xs):
        group('shift-'+str(k+1))
        if k<3: dot(x,378,4.5)
        arr((x,378),(x,399),n=10)
        sub(x-66,425,'R',k+1)
        arrow_shift(x-12,425,k,15)
        txt(x+47,425,directions[k],24,True)
        shift_grid(x,y,k)
        arr((x,650),(x,689))
        rect(x-172,689,344,61,blend(white,colors[k],.13),colors[k],0,2.2)
        txt(x,719,'取自'+sources[k]+'位置 '+str(ids[k]),25,True)
        end()
    end()

def receiver(x,y,shifted):
    # Three-by-three neighbourhood around p, with four C/4 slices.
    step=58
    for i in range(-1,2):
        for j in range(-1,2):
            u=x+j*step
            v=y+i*step
            rect(u-27,v-27,54,54,'#EEF3F7',None,3)
            if shifted and (-i,-j) in moves:
                k=moves.index((-i,-j))
                rect(u-27,v-27,54,54,blend(white,colors[k],.22),colors[k],3,2.4)
    if shifted:
        for k,(dy,dx) in enumerate(moves):
            arr((x-65*dx,y-65*dy),(x-21*dx,y-21*dy),col=colors[k],lw=3.8,n=13)
        dot(x,y,19,white,ink,2.4)
        mi(x,y-3,'p',28)
    else:
        for k,(dy,dx) in enumerate(moves):
            xx=x-13*dx;yy=y-13*dy
            rect(xx-12,yy-12,24,24,blend(white,colors[k],.4),None,0)
        rect(x-27,y-27,54,54,None,ink,3,2.5)
        dot(x,y,18,white,ink,2)
        mi(x,y-3,'p',27)

def point_input(x,y,shifted):
    group('pointwise-input-shifted' if shifted else 'pointwise-input-unshifted')
    receiver(x+130,y,shifted)
    arr((x+239,y),(x+304,y))
    coords=['(i−1, j)','(i+1, j)','(i, j−1)','(i, j+1)'] if shifted else ['(i, j)']*4
    for k in range(4):
        xx=x+374+k*137
        rect(xx-68.5,y-43,137,86,blend(white,colors[k],.13),colors[k],0,2.3)
        sub(xx,y-20,'R',k+1)
        mi(xx,y+17,coords[k],25)
        txt(xx,y+69,'C/4',22,color=gray)
    end()

def compare():
    group('c-pointwise-comparison')
    title(18,827,'c','同一位置的逐点卷积输入对比')
    mi(562,829,'p = (i, j)',29)
    txt(959,829,'拼接后的通道数保持为 C',24,color=gray,align='start')
    path((900,875),(900,1139),col='#BBCAD6',lw=1.8)
    for k,tt in enumerate(['无移位　四组均取自当前位置','定向移位　四组分别取自上、下、左、右']):
        txt(450+900*k,905,tt,26,True)
        point_input(900*k,1042,bool(k))
    end()

def build(detail):
    start('GDSU' if detail else 'GDSU-compact',1163 if detail else 775)
    overview()
    path((16,294),(1784,294),col=edge,lw=2)
    four_groups()
    if detail:
        path((16,782),(1784,782),col=edge,lw=2)
        compare()
    finish()

if __name__=='__main__':
    build(True)
    build(False)
