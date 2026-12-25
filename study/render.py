"""所有图共用黑色文字、双编码线型、矢量 PDF 和 360 dpi PNG；服务器端几何审计。"""
import warnings,subprocess,itertools,json
from pathlib import Path
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.text import Text
from matplotlib.colors import to_rgba
from PIL import Image
from .stats import OUT
from src.run import write

FIG=OUT/'figures'
FIG.mkdir(parents=True,exist_ok=True)
warnings.filterwarnings('error',message='Glyph .* missing.*')
warnings.filterwarnings('error',message='constrained_layout not applied.*')
mpl.rcParams.update({'font.family':['DejaVu Sans','Droid Sans Fallback'],'font.size':10,
  'axes.labelcolor':'black','axes.titlecolor':'black','axes.edgecolor':'black',
  'xtick.color':'black','ytick.color':'black','text.color':'black','legend.labelcolor':'black',
  'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.8,'pdf.fonttype':42,
  'axes.titlepad':10,'axes.titlesize':11,'legend.frameon':False,'xtick.labelsize':9,
  'ytick.labelsize':9,'legend.fontsize':9,'axes.unicode_minus':True})
COL=['#222222','#576EA4','#A85A13','#237454','#785497','#A51D35','#247487']
LS=['-','--',':','-.',(0,(5,2,1,2,1,2)),(0,(6,2)),(0,(1,1))]
MK=['o','s','^','D','v','P','X']
LABEL=['A 固定均匀','B 均匀重采样','C 固定 RAD','D 原版','E 原版无记忆','F 改进版','G 改进版无记忆']


def panels(h=1,w=1,size=(8,4)):
    fig,axes=plt.subplots(h,w,figsize=size,layout='constrained',dpi=125)
    fig.get_layout_engine().set(w_pad=.12,h_pad=.12,wspace=.065,hspace=.08)
    for a in fig.axes:
        a.set_axisbelow(True)
        a.grid(axis='y',color='.88',lw=.55)
    return fig,axes


def line(ax,x,y,i,label,step=1):
    ax.plot(x,y,ls=LS[i],marker=MK[i],markevery=step,color=COL[i],mfc='white',
            ms=4.2,lw=1.45,markeredgewidth=1.1,label=label)


def save(fig,key):
    # 渲染器逐项检查刻度、坐标、标题和图例的包围盒；PDF 额外核验字体嵌入与可提取文字。
    fig.canvas.draw()
    renderer=fig.canvas.get_renderer()
    labels=[]
    hidden=set()
    for ax in fig.axes:
        for axis in (ax.xaxis,ax.yaxis):
            # findobj 也包含坐标范围外、未送入渲染器的备用刻度。
            visible={t for tic in axis._update_ticks() for t in (tic.label1,tic.label2)}
            for tick in axis.get_major_ticks()+axis.get_minor_ticks():
                hidden.update({tick.label1,tick.label2}-visible)
    for t in fig.findobj(Text):
        if t in hidden:continue
        if not t.get_visible() or not t.get_text().strip() or t.get_alpha()==0:continue
        box=t.get_window_extent(renderer)
        if box.height<1 or box.width<1:continue
        assert to_rgba(t.get_color())[:3]==(0.,0.,0.),t.get_text()
        labels.append((t.get_text(),box))
    problems=[]
    for text,b in labels:
        if b.x0<0 or b.y0<0 or b.x1>fig.bbox.x1 or b.y1>fig.bbox.y1:problems.append(['edge',text])
    for (x,b),(y,d) in itertools.combinations(labels,2):
        if min(b.x1,d.x1)-max(b.x0,d.x0)>1 and min(b.y1,d.y1)-max(b.y0,d.y0)>1:
            problems.append([x,y])
    for ext in ('png','pdf'):
        fig.savefig(FIG/f'{key}.{ext}',dpi=360,bbox_inches='tight',pad_inches=.12,facecolor='white')
    plt.close(fig)
    with Image.open(FIG/f'{key}.png') as im:
        pixels=im.size
        assert min(im.info['dpi'])>=300
        im.verify()
    pdf=FIG/f'{key}.pdf'
    fonts=subprocess.check_output(['pdffonts',pdf],text=True).splitlines()[2:]
    flags=[l for l in fonts if 'yes' not in l or 'Type 3' in l]
    text=subprocess.check_output(['pdftotext',pdf,'-'],text=True)
    assert len(text.strip()) and not flags
    write(FIG/f'{key}.check.json',dict(pixels=pixels,nlabels=len(labels),problems=problems,fonts=fonts))
    print(key,pixels,problems,flush=True)
