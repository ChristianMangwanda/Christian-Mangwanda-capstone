"""Static architecture diagrams for paper_ideas.ipynb. No data or GPU required."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

INK = '#17263c'
LINE = '#53647a'
BLUE = '#e7f0fb'
ORANGE = '#fff0dd'
PURPLE = '#eee8fa'
GREEN = '#e5f4ed'
GRAY = '#f2f4f7'


def canvas(title, subtitle, width=17, height=7, xmax=18, ymax=8):
    fig, ax = plt.subplots(figsize=(width, height))
    fig.patch.set_facecolor('white')
    ax.set(xlim=(0, xmax), ylim=(0, ymax))
    ax.axis('off')
    ax.text(.35, ymax-.4, title, fontsize=20, weight='bold', color=INK, va='top')
    ax.text(.35, ymax-1.0, subtitle, fontsize=11.5, color=LINE, va='top')
    return fig, ax


def box(ax, x, y, text, width=2.05, height=1.0, fill=GRAY, fontsize=11):
    ax.add_patch(FancyBboxPatch((x-width/2, y-height/2), width, height,
                              boxstyle='round,pad=0.04,rounding_size=0.10',
                              linewidth=1.3, edgecolor=LINE, facecolor=fill, zorder=2))
    ax.text(x, y, text, ha='center', va='center', fontsize=fontsize, color=INK, zorder=3)


def arrow(ax, start, end, color=LINE, dashed=False):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle='-|>', mutation_scale=13,
                                linewidth=1.5, color=color, linestyle='--' if dashed else '-', zorder=1))


def path(ax, points, color=LINE, dashed=False):
    for first, second in zip(points[:-2], points[1:-1]):
        ax.plot([first[0], second[0]], [first[1], second[1]], color=color,
                linewidth=1.5, linestyle='--' if dashed else '-', zorder=1)
    arrow(ax, points[-2], points[-1], color=color, dashed=dashed)


def save(fig, folder, name):
    for extension in ['png', 'svg']:
        fig.savefig(folder / f'{name}.{extension}', dpi=170, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def model_overview(folder):
    fig, ax = canvas('Where DKA and mHC sit in our CNN',
                     'Each feature-map label is channels × height × width. The batch dimension is omitted.', height=7)
    xs = [1.45, 4.25, 7.05, 9.85, 12.65, 15.45]
    top = ['RGB image\n3 × 224 × 224', 'CNN block 1\n32 × 112 × 112',
           'CNN block 2\n64 × 56 × 56', 'CNN block 3\n128 × 28 × 28',
           'CNN block 4\n256 × 14 × 14', 'DKA (optional)\n256 × 14 × 14']
    for i, (x, text) in enumerate(zip(xs, top)):
        box(ax, x, 5.5, text, width=2.25, fill=ORANGE if i==5 else BLUE)
        if i: arrow(ax, (xs[i-1]+1.15,5.5),(x-1.15,5.5))
    bottom = ['5 independent\nprobabilities', 'Classifier\n256 → 5 logits', 'Dropout\np = 0.3',
              'mHC (optional)\n256 → 256', 'Global average\npool → 256', 'CNN block 5\n256 × 7 × 7']
    for i,(x,text) in enumerate(zip(xs,bottom)):
        box(ax,x,3.0,text,width=2.25,fill=PURPLE if i==3 else GREEN if i==0 else BLUE)
        if i: arrow(ax,(x-1.15,3.0),(xs[i-1]+1.15,3.0))
    arrow(ax,(xs[-1],4.95),(xs[-1],3.55))
    ax.text(2.85,2.15,'sigmoid at evaluation',ha='center',fontsize=10,color=LINE)
    ax.text(.4,1.35,'Each CNN block: Conv 3×3 → BatchNorm → ReLU → Conv 3×3 → BatchNorm → ReLU → MaxPool 2×2.',fontsize=12,color=INK)
    ax.text(.4,.7,'DKA adds spatial processing before block 5. mHC updates the pooled feature vector before the classifier.',fontsize=12,color=INK)
    ax.text(.4,.15,'Variants enable neither module, DKA only, mHC only, or both. All CNN weights train from scratch.',fontsize=11,color=LINE)
    save(fig,folder,'cnn_module_locations')


def dka_structure(folder):
    fig,ax=canvas('Inside our DKA: one residual adapter',
                  'Four convolution layers in total. The two depthwise layers run in parallel.',height=7.1,ymax=8.4)
    box(ax,1.45,4.5,'Input x\n256 × 14 × 14',width=2.2,fill=BLUE)
    box(ax,4.2,4.5,'1×1 down\n256 → 16',fill=ORANGE)
    box(ax,7.1,5.65,'Depthwise 51×51\n16 channels',width=2.45,fill=ORANGE)
    box(ax,7.1,3.35,'Depthwise 5×5\n16 channels',width=2.45,fill=ORANGE)
    box(ax,9.5,4.5,'Add\nlarge + small',width=1.55,fill=ORANGE)
    box(ax,11.3,4.5,'GELU',width=1.3,fill=ORANGE)
    box(ax,13.35,4.5,'1×1 up\n16 → 256',fill=ORANGE)
    box(ax,16.15,4.5,'Add input x\n256 × 14 × 14',width=2.4,fill=GREEN)
    arrow(ax,(2.6,4.5),(3.13,4.5))
    path(ax,[(5.27,4.5),(5.55,4.5),(5.55,5.65),(5.83,5.65)])
    path(ax,[(5.55,4.5),(5.55,3.35),(5.83,3.35)])
    path(ax,[(8.37,5.65),(8.6,5.65),(8.6,4.5),(8.69,4.5)])
    path(ax,[(8.37,3.35),(8.6,3.35),(8.6,4.5),(8.69,4.5)])
    arrow(ax,(10.31,4.5),(10.61,4.5))
    arrow(ax,(11.99,4.5),(12.28,4.5))
    arrow(ax,(14.42,4.5),(14.91,4.5))
    path(ax,[(1.45,5.05),(1.45,6.65),(16.15,6.65),(16.15,5.05)],color='#b26f17')
    ax.text(9,6.8,'Unchanged input follows the shortcut',ha='center',fontsize=11,color='#925d17')
    ax.text(.45,2.05,'Down/up projections mix channels. Depthwise convolutions process each of the 16 channels separately.',fontsize=12,color=INK)
    ax.text(.45,1.4,'Both branches preserve the 14×14 grid using padding (25 for the large filter and 2 for the small filter).',fontsize=12,color=INK)
    ax.text(.45,.75,'The up-projection starts at zero, so the complete adapter initially returns x. Total added parameters: 50,512.',fontsize=12,color=INK)
    ax.text(.45,.15,'Longest added path: down → one depthwise branch → GELU → up → residual add. The two kernels are not stacked.',fontsize=11,color=LINE)
    save(fig,folder,'dka_structure')


def mhc_neck(folder):
    fig,ax=canvas('Our mHC neck: four blocks operating on four streams',
                  'A stream is a 256-number feature vector. These are feature streams, not separate CNNs.',height=5.8,ymax=6.8)
    xs=[1.3,3.5,5.7,7.9,10.1,12.3,14.5,16.7]
    texts=['Pooled input\n256 numbers','Repeat into\n4 × 256','mHC block 1\n4 × 256','mHC block 2\n4 × 256',
           'mHC block 3\n4 × 256','mHC block 4\n4 × 256','Average the\n4 streams','Neck output\n256 numbers']
    for i,(x,text) in enumerate(zip(xs,texts)):
        box(ax,x,3.8,text,width=1.8,height=1.2,fill=BLUE if i==0 else GREEN if i==7 else PURPLE,fontsize=10.5)
        if i:arrow(ax,(xs[i-1]+.94,3.8),(x-.94,3.8))
    ax.text(.4,2.35,'Each block contains one shared 256 → 64 → 256 feature-update MLP and one 1024 → 24 routing projection.',fontsize=12,color=INK)
    ax.text(.4,1.65,'Four blocks total: 8 feature-update linear layers + 4 router linear layers; also 4 LayerNorms and 4 non-affine RMSNorms.',fontsize=11.3,color=INK)
    ax.text(.4,.95,'The four streams start equal. Zero-initialized MLP output layers make the neck preserve its input at initialization.',fontsize=11.5,color=INK)
    ax.text(.4,.25,'Total added parameters: 232,812. Pooling and stream averaging add no trainable parameters.',fontsize=11.5,color=LINE)
    save(fig,folder,'mhc_neck_structure')


def mhc_block(folder):
    fig,ax=canvas('Inside one mHC block: combine, update, distribute, and mix',
                  'The router computes three input-dependent maps from the current four streams.',width=17,height=8.3,ymax=9)
    box(ax,1.55,5.2,'Streams X\n4 × 256',width=2.2,fill=BLUE)
    box(ax,5.0,6.0,'H_pre\nCombine 4 → 1',width=2.25,fill=PURPLE)
    box(ax,9.05,6.0,'LayerNorm → Linear 256→64\n→ GELU → Linear 64→256',width=4.35,height=1.15,fill=GRAY,fontsize=11)
    box(ax,13.3,6.0,'H_post\nDistribute 1 → 4',width=2.35,fill=PURPLE)
    box(ax,16.2,5.2,'Add both paths',width=2.4,fill=GREEN)
    box(ax,9.05,3.5,'H_res\nMix 4 streams → 4 streams',width=4.35,fill=PURPLE)
    box(ax,16.2,3.5,'Output\n4 × 256',width=2.4,fill=GREEN)
    path(ax,[(2.69,5.2),(3.15,5.2),(3.15,6.0),(3.83,6.0)])
    arrow(ax,(6.17,6.0),(6.83,6.0))
    arrow(ax,(11.27,6.0),(12.08,6.0))
    path(ax,[(14.52,6.0),(16.2,6.0),(16.2,5.75)])
    path(ax,[(1.55,4.65),(1.55,3.5),(6.83,3.5)])
    path(ax,[(11.27,3.5),(13.8,3.5),(13.8,5.2),(14.96,5.2)])
    arrow(ax,(16.2,4.65),(16.2,4.05))
    box(ax,8.9,1.9,'Router: flatten 4×256 → 1024 → RMSNorm → Linear 1024→24 → split into 4 pre + 4 post + 16 residual values',
        width=16.5,height=.8,fill=PURPLE,fontsize=11)
    ax.text(.6,.95,'pre: sigmoid weights     post: 2 × sigmoid weights     residual: 4×4 matrix, normalized with 20 Sinkhorn iterations in float32.',fontsize=11.5,color=INK)
    ax.text(.6,.3,'The constrained residual map mixes the shortcut streams. The MLP supplies a learned update; it starts with a zero output.',fontsize=11.5,color=LINE)
    save(fig,folder,'mhc_block_structure')


def make_architecture_diagrams(folder):
    folder=Path(folder)
    folder.mkdir(parents=True,exist_ok=True)
    for function in [model_overview,dka_structure,mhc_neck,mhc_block]:function(folder)
    return [folder/f'{name}.png' for name in ['cnn_module_locations','dka_structure','mhc_neck_structure','mhc_block_structure']]


if __name__=='__main__':
    for path in make_architecture_diagrams(Path(__file__).parent/'figures/paper_ideas'):
        print(path)
