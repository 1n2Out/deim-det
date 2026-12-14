"""DEIM-D-FINE 主体结构图（N 和 S）。Python 3、ReportLab、Windows 字体及 Poppler 的 pdftoppm。"""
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
    c.setTitle(name+' 网络结构与训练策略')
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
    path(a,b,off(b),off(a),fill=blend(white,blue,.20),col=navy,lw=1.6)
    path(off(a),off(b),off(cc),off(d),fill=blend(white,blue,shade),col=navy,lw=1.8)
    path(a,off(a),off(d),d,fill=blend(white,navy,shade+.12),col=navy,lw=1.6)

def tiled(x,y,n,s):
    # Two grids are a schematic of multiscale features.
    q=s/n
    for row in range(n):
        for col in range(n):
            level=.11+.74*math.exp(-((col/n-.47)**2+(row/n-.35)**2)/.075)
            rect(x-s/2+q*col,y-s/2+q*row,q,q,blend(white,blue,level),white,0,1.6)
    rect(x-s/2,y-s/2,s,s,None,navy,0,1.7)



# 结构依据 configs/dfine/dfine_hgnetv2_{n,s}_custom.yml 及其公共基类。
# 两个版本均为 HGNetv2-B0、3 层解码器。图中不显示归一化、激活和部分横向投影。
shade='#ECF4FA'
dark='#1F4569'
def label(x,y,w,h,s,fill=shade,border=blue,size=25,bold=False,col=ink):
    rect(x-w/2,y-h/2,w,h,fill,border,6,2.2)
    txt(x,y,s,size,bold,color=col)

def heading(x,y,s,stop):
    txt(x,y,s,31,True,align='start')
    length=fm.stringWidth(s,'cnb',31)
    path((x+length+23,y+1),(stop,y+1),col='#A8BDCF',lw=2)

def upper_left(variant):
    group('HGNetv2-backbone')
    heading(21,32,'HGNetv2-B0 骨干网络',877)
    y=138
    mri(18,y-54,108)
    txt(72,217,'MRI 切片',23)
    pts=[198,332,472,620,811] if variant=='N' else [192,312,447,629,811]
    sizes=[(49,79,8,.11),(48,73,11,.2),(46,68,15,.35),(42,57,22,.51),(34,43,30,.70)]
    prev=126
    for idx,(xx,(w,h,dep,t)) in enumerate(zip(pts,sizes)):
        arr((prev+5,y),(xx-w/2-dep/2-5,y),n=11)
        plane(xx-dep/2,y-dep*.23,w,h,dep,t)
        txt(xx,72,'Stage '+str(idx) if idx else 'Stem',24,True)
        prev=xx+w/2+dep/2
    end()
    group('hybrid-encoder')
    levels=pts[3:] if variant=='N' else pts[2:]
    for x,st in zip(levels,[16,32] if variant=='N' else [8,16,32]):
        arr((x,180),(x,235))
        txt(x+16,207,'1/'+str(st),23,color=gray,align='start')
        label(x,258,126,46,'1×1 投影',white,edge,23)
    heading(21,269,'混合编码器',levels[0]-102)
    txt(21,316,'AIFI 通过自注意力融合尺度内信息',22,color=gray,align='start')
    y1,y2=387,499
    for Y,title,sub in [(y1,'自顶向下融合（FPN）','最近邻上采样'),(y2,'自底向上融合（PAN）','步幅为 2 的下采样')]:
        txt(21,Y-15,title,26,True,align='start')
        txt(21,Y+21,sub,23,color=gray,align='start')
    label(61,590,82,42,'融合',sky,navy,22,True)
    txt(123,589,'=',26)
    txt(155,572,'通道拼接',22,color=gray,align='start')
    txt(155,604,'+ RepNCSPELAN4',22,True,color=dark,align='start')
    for idx,x in enumerate(levels):
        coarse=(x==levels[-1])
        fine=(x==levels[0])
        if coarse:
            arr((x,281),(x,297),n=10)
            label(x,318,125,42,'AIFI',sky,navy,24,True)
            arr((x,339),(x,363),n=10)
            tiled(x,y1,3,48)
        else:
            arr((x,281),(x,y1-24))
            label(x,y1,103,48,'融合',sky,navy,25,True)
        if fine:
            tiled(x,y2,5,56)
        else:
            label(x,y2,103,48,'融合',sky,navy,25,True)
        arr((x,y1+24),(x,y2-(28 if fine else 24)))
        if idx:
            prev=levels[idx-1]
            arr((x-(24 if coarse else 52),y1),(prev+52,y1),n=12)
            arr((prev+(28 if idx==1 else 52),y2),(x-52,y2),n=12)
            mid=(x+prev)/2
            txt(mid,y1-37,'上采样',22,color=gray)
            txt(mid,y2+36,'下采样',22,color=gray)
        arr((x,y2+(28 if fine else 24)),(x,563))
    x0=levels[0]-66 if variant=='S' else levels[0]-122
    label((x0+873)/2,590,873-x0,54,'多尺度特征展平与拼接',shade,navy,25,True)
    end()

def queries():
    group('memory-and-topk')
    heading(952,32,'D-FINE 的查询选择与 Transformer 解码',1778)
    # The full memory goes to cross-attention, while the top-scoring subset initializes queries.
    arr((873,590),(988,590),(988,458))
    for i,t in enumerate([.3,.75,.46,.85,.55,.24,.5,.87,.43]):
        rect(955,245+i*24,66,18,blend(white,blue,t),navy,2,1.5)
    arr((988,245),(988,115),(1082,115))
    label(1236,115,308,64,'Top-K 查询选择',sky,navy,28,True)
    rect(937,492,102,35,white,None)
    txt(988,509,'特征序列',22,color=gray)

    txt(1252,175,'查询与参考框',23,color=gray,align='start')
    end()
    group('decoder-layers')
    for n in [2,1,0]:
        rect(1089+n*7,211+n*7,294,354,white if n==0 else '#D5E3F0',navy if not n else '#7998B0',11,2.5)
    arr((1236,147),(1236,236))
    # 单层只展开主操作，省略归一化、残差与门控旁路。
    for i,s in enumerate(['查询自注意力','多尺度交叉注意力','目标门控','前馈网络']):
        y=262+84*i
        label(1236,y,248,51,s,shade if i!=2 else sky,blue,24,i==2)
        if i:arr((1236,y-58),(1236,y-26))
    arr((1021,346),(1112,346))
    txt(1237,606,'解码层 × 3',26,True)
    end()

def heads():
    group('classification-and-FDR')
    # 顶层分类与分布回归并列展示。虚线为同一初始框，实线为细化框。
    path((1360,514),(1431,514),(1431,209))
    dot(1431,343)
    arr((1431,209),(1473,209))
    arr((1431,343),(1473,343))
    label(1623,209,300,56,'分类头',shade,blue,26,True)
    arr((1623,181),(1623,126))
    for j,length in enumerate([26,76,46]):
        rect(1492,71+18*j,82,11,'#E2EBF2',None)
        rect(1492,71+18*j,length,11,navy if j==1 else '#86ADC8',None)
    txt(1668,93,'类别得分',28,True)
    label(1623,343,300,56,'分布回归头（FDR）',sky,navy,26,True)
    arr((1623,371),(1623,402))
    y=475
    for j,wt in enumerate([[1,3,6,9,11,10,8,7,5,3,1],[0,1,2,3,5,9,21,17,5,1,0]]):
        cx=1623+(-86 if not j else 86)
        for i,v in enumerate(wt):
            if v:
                height=136*v/sum(wt)
                rect(cx-54+10*i,y+61-height,8,height,blue if j else '#80A6C3',None)
        path((cx-56,y+62),(cx+56,y+62),lw=2.1)
        c.setDash([7,5])
        rect(cx-51,y-63,91,59,None,'#6A8398',0,2.4)
        c.setDash()
        sv[-1]=sv[-1].replace('/>',' stroke-dasharray="7 5"/>')
        if j: rect(cx-24,y-53,72,58,None,navy,0,3.3)
        else: rect(cx-42,y-56,90,57,None,blue,0,3.3)
    arr((1596,y),(1650,y),lw=3,n=13)
    txt(1623,588,'逐层细化边界框',27,True)
    end()
def training():
    c.saveState()
    c.translate(0,-315)
    sv.append('<g transform="translate(0 315)">')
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


    c.restoreState()
    end()

def build(variant):
    start('DEIM-D-FINE-'+variant,831)
    upper_left(variant)
    queries()
    heads()
    training()
    finish()

if __name__=='__main__':
    for variant in ('N','S'):
        build(variant)
