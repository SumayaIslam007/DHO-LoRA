"""Architecture figure, version 2 (fig2_architecture_v3.pdf).
Changes from the version in draw_figures.py: the three parts are connected by arrows, the equations are
removed (the formulas are in the text), and a key at the bottom explains every symbol.
Usage: python draw_architecture_v2.py <npz with X (scans) and P (probabilities)> <output folder>"""
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon, Circle, Rectangle

SRC, OUT = sys.argv[1:3]
plt.rcParams.update({'font.family': 'Arial', 'mathtext.fontset': 'stix', 'pdf.fonttype': 42})
INK, GREY = '#1F2933', '#5B6773'
TRAIN, FROZEN = ('#FBE3D0', '#C0641A'), ('#DCE7F3', '#466A94')
PLAIN = ('white', '#4A5560')
W, KEY = 7.16, .52          # KEY: height of the symbol key below the three parts
H = 5.0 + KEY
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(-KEY, 5.0); ax.axis('off')


def T(x, y, s, fs=7, c=INK, w='normal', ha='center', va='center', rot=0, z=8, **k):
    ax.text(x, y, s, fontsize=fs, color=c, weight=w, ha=ha, va=va, rotation=rot, zorder=z, linespacing=1.2, **k)


def box(x, y, w, h, s='', col=PLAIN, fs=7, r=.03, lw=.8, z=3):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle=f'round,pad=0,rounding_size={r}', fc=col[0],
                                ec=col[1], lw=lw, zorder=z))
    if s:
        T(x, y, s, fs)


def line(*p, c=INK, lw=.9, z=2, ls='-'):
    ax.plot([a for a, _ in p], [b for _, b in p], color=c, lw=lw, zorder=z, ls=ls, solid_joinstyle='miter', solid_capstyle='butt')


def arrow(*p, c=INK, lw=.9, ls='-'):
    if len(p) > 2:
        line(*p[:-1], c=c, lw=lw, ls=ls)
    ax.annotate('', p[-1], p[-2], arrowprops=dict(arrowstyle='-|>,head_width=.13,head_length=.26', color=c, lw=lw, shrinkA=0,
                                                  shrinkB=0, ls=ls), zorder=4)


def picture(a, x, y, s, ec=INK, **k):
    if a.ndim == 2 and 'cmap' not in k:
        k.update(cmap='gray', vmin=0, vmax=255)
    xl, yl = ax.get_xlim(), ax.get_ylim()
    ax.imshow(a, extent=(x - s / 2, x + s / 2, y - s / 2, y + s / 2), aspect='auto', zorder=5, interpolation='lanczos', **k)
    ax.add_patch(Rectangle((x - s / 2, y - s / 2), s, s, fc='none', ec=ec, lw=.8, zorder=6))
    ax.set_xlim(xl); ax.set_ylim(yl)


def panel(x, y, w, h, letter, title):
    ax.add_patch(Rectangle((x, y), w, h, fc='white', ec='none', lw=0, zorder=0))   # no border, white only
    T(x + .08, y + h - .13, f'({letter})', 8, w='bold', ha='left')
    T(x + .32, y + h - .13, title, 8, w='bold', ha='left')


def cuboid(x, y, s, d, col, k=.35):
    o = s * k
    f = [(x, y - s / 2 - o / 2), (x, y + s / 2 - o / 2), (x + o, y + s / 2 + o / 2), (x + o, y - s / 2 + o / 2)]
    ax.add_patch(Polygon([f[1], f[2], (f[2][0] + d, f[2][1]), (f[1][0] + d, f[1][1])], closed=True, fc='#FDF0E5', ec=col[1], lw=.7, zorder=3))
    ax.add_patch(Polygon([(f[0][0] + d, f[0][1]), (f[1][0] + d, f[1][1]), (f[2][0] + d, f[2][1]), (f[3][0] + d, f[3][1])], closed=True,
                         fc='#F3C8A4', ec=col[1], lw=.7, zorder=3))
    ax.add_patch(Rectangle((f[0][0], f[0][1]), d, s, fc=col[0], ec=col[1], lw=.7, zorder=4))
    return x + d + o


def plus(x, y, s='+', r=.075):
    ax.add_patch(Circle((x, y), r, fc='white', ec=INK, lw=.8, zorder=5))
    T(x, y - .004, s, 8 if s == '+' else 7)


z = np.load(SRC)
X, P = z['X'][15], z['P'][15]

# (a) one member --------------------------------------------------------------------------------------------
panel(.02, 2.42, 7.12, 2.56, 'a', 'One ensemble member: frozen encoder with LoRA adapters and a light decoder')
ye = 4.02
ax.add_patch(Rectangle((.93, 3.58), 2.93, 1.05, fc=FROZEN[0], ec=FROZEN[1], lw=.8, alpha=.45, zorder=1))
T(2.395, 4.52, 'DINOv2 ViT-B/14 encoder (frozen)', 7, FROZEN[1], 'bold')
picture(X, .46, ye, .66)
T(.46, 3.58, 'Input image\n$336\\times336\\times3$', 6.5)
arrow((.79, ye), (1.02, ye))
box(1.175, ye, .31, .68, '', FROZEN)
T(1.175, ye, 'Patch\nembedding', 6.2, rot=90)
gx = [1.72, 2.31, 2.90, 3.49]
prev = 1.33
for i, x in enumerate(gx):
    arrow((prev, ye), (x - .22, ye))
    box(x, ye, .44, .68, '', FROZEN)
    T(x, ye + .17, f'Blocks\n{3 * i + 1}\u2013{3 * i + 3}', 6.5)
    box(x, ye - .17, .36, .18, 'LoRA', TRAIN, 6.2, z=5)
    prev = x + .22
    arrow((x, ye - .34), (x, 3.40))
    box(x, 3.28, .5, .24, '$1\\times1$ conv', TRAIN, 6.2)
    line((x, 3.16), (x, 2.98))
yd = 3.5
line((gx[0], 2.98), (4.12, 2.98)); arrow((4.12, 2.98), (4.12, yd - .085))
plus(4.12, yd, 'C', .085)
T(2.6, 2.89, 'four feature maps, $768\\to128$ channels, $24\\times24$', 6.3, GREY)
T(5.22, 4.52, 'Decoder (trained)', 7, TRAIN[1], 'bold')
xs, info = 4.36, ((.30, .30, '$24\\times24$\n$\\times256$'), (.46, .19, '$48\\times48$\n$\\times128$'), (.70, .11, '$96\\times96$\n$\\times64$'))
arrow((4.205, yd), (xs, yd))
for i, (s, d, t) in enumerate(info):
    e = cuboid(xs, yd, s, d, TRAIN)
    T((xs + e) / 2, 2.89, t, 6.3, GREY)
    nxt = e + .27 if i < 2 else 6.36
    arrow((e - s * .175, yd), (nxt, yd))
    if i < 2:
        T((e + nxt) / 2 - s * .04, yd + .09, '$\\uparrow$2', 6.5)
    xs = nxt
T(6.2, 4.17, '$1\\times1$ conv,\n$\\uparrow$ to $352\\times352$', 6.3)
L = np.log(np.clip(P, 1e-6, 1 - 1e-6) / (1 - np.clip(P, 1e-6, 1 - 1e-6)))
picture(L, 6.69, yd, .66, cmap='RdBu_r', vmin=-8, vmax=8)
T(6.69, 3.04, 'Logit map $z_k$', 6.5)

# (b) transformer block with LoRA ---------------------------------------------------------------------------
panel(.02, .02, 3.5, 2.32, 'b', 'Transformer block with LoRA')
yc = 1.24
rows = [(yc + .42, 'Q', True), (yc, 'K', False), (yc - .42, 'V', True)]
arrow((.1, yc), (.27, yc)); box(.36, yc, .18, .6, '', FROZEN); T(.36, yc, 'LayerNorm', 6.2, rot=90)
line((.45, yc), (.56, yc)); line((.56, yc + .42), (.56, yc - .42))
for y, n, lora in rows:
    if not lora:
        arrow((.56, y), (.74, y)); box(.98, y, .48, .2, f'$W_{n}$', FROZEN, 7.5); arrow((1.22, y), (1.98, y))
        continue
    u, v = y + .12, y - .12
    line((.56, y), (.64, y)); line((.64, u), (.64, v))
    arrow((.64, u), (.74, u)); box(.98, u, .48, .19, f'$W_{n}$', FROZEN, 7.5)
    arrow((.64, v), (.74, v)); box(.85, v, .22, .19, '$A$', TRAIN, 7.5); box(1.11, v, .22, .19, '$B$', TRAIN, 7.5)
    line((1.22, u), (1.5, u)); line((1.22, v), (1.5, v)); line((1.5, u), (1.5, y + .07)); line((1.5, v), (1.5, y - .07))
    plus(1.5, y); arrow((1.575, y), (1.98, y)); T(1.77, y + .08, n, 6.5, GREY)
T(1.77, yc + .08, 'K', 6.5, GREY)
box(2.1, yc, .24, 1.14, '', FROZEN); T(2.1, yc, 'Multi-head attention', 6.3, rot=90)
arrow((2.22, yc), (2.365, yc)); plus(2.44, yc)
arrow((2.515, yc), (2.64, yc)); box(2.73, yc, .18, .6, '', FROZEN); T(2.73, yc, 'LayerNorm', 6.2, rot=90)
arrow((2.82, yc), (2.92, yc)); box(3.02, yc, .2, .6, '', FROZEN); T(3.02, yc, 'MLP', 6.3, rot=90)
arrow((3.12, yc), (3.205, yc)); plus(3.28, yc); arrow((3.355, yc), (3.49, yc))
arrow((.17, yc), (.17, 1.96), (2.44, 1.96), (2.44, yc + .075)); arrow((2.575, yc), (2.575, .60), (3.28, .60), (3.28, yc - .075))
T(1.77, .30, 'LoRA adds a small trainable update ($B$ after $A$) to $W_Q$ and $W_V$\nin all 12 blocks; $W_K$ and the rest of the block stay frozen.', 6.3, GREY)

# (c) ensemble ----------------------------------------------------------------------------------------------
panel(3.62, .02, 3.52, 2.32, 'c', 'DHO-LoRA ensemble at inference')
yc = 1.30
picture(X, 3.95, yc, .5)
T(3.95, .93, 'New scan $x$', 6.5)
line((4.2, yc), (4.27, yc)); line((4.27, yc + .5), (4.27, yc - .5))
for k, (y, h) in enumerate(((yc + .5, 'BUS-BRA'), (yc, 'BUSI_WHU'), (yc - .5, 'BUS-UC'))):
    arrow((4.27, y), (4.39, y))
    box(4.855, y, .93, .36, f'Member {k + 1}\n(without {h})', TRAIN, 6.2)
    arrow((5.32, y), (5.43, y)); box(5.64, y, .42, .25, f'Calibrate\nwith $T_{k + 1}$', TRAIN, 6.2)
    line((5.85, y), (5.92, y))
line((5.92, yc + .5), (5.92, yc - .5)); arrow((5.92, yc), (6.03, yc))
box(6.13, yc, .2, .6, '', PLAIN); T(6.13, yc, 'Average', 6.5, rot=90)
yp, ym = yc + .36, yc - .42
line((6.23, yc), (6.33, yc)); arrow((6.33, yc), (6.33, yp), (6.49, yp))
picture(P, 6.74, yp, .5, cmap='magma', vmin=0, vmax=1)
T(6.74, yp + .33, 'Probability $p$', 6.5)
M = P > .5
g = np.repeat(X[..., None], 3, 2).astype(float)
g[M] = g[M] * .6 + np.array([46, 139, 87]) * .4
arrow((6.74, yp - .25), (6.74, ym + .25))
picture(g.astype('uint8'), 6.74, ym, .5)
T(6.74, ym - .33, 'Mask ($p > 0.5$)', 6.5)
box(5.0, .31, 2.1, .42, '', ('#F5F7F9', '#8A96A3'))
T(5.0, .31, 'Soft Dice Confidence (SDC): how well $p$ agrees\nwith the mask $\\rightarrow$ accept, or refer to a radiologist', 6.3)
arrow((6.49, ym), (6.26, ym), (6.26, .31), (6.05, .31))

# connections between the three parts ----------------------------------------------------------------------
# (a) -> (b): every encoder block has the structure shown in (b)
arrow((1.2, 3.58), (1.2, 2.36), ls=(0, (3, 2)), c=FROZEN[1])
T(1.13, 3.0, 'each of the\n12 blocks', 6.3, FROZEN[1], ha='right')
# (a) -> (c): the member in (a) is used three times, once per held-out dataset
arrow((6.69, 2.95), (6.69, 2.36), ls=(0, (3, 2)), c=TRAIN[1])
T(6.62, 2.62, '$\\times3$: one member per held-out dataset', 6.3, TRAIN[1], ha='right')

# key: every symbol in the figure ---------------------------------------------------------------------------
y1, y2, y3 = -.10, -.26, -.42
ax.add_patch(Rectangle((.10, y1 - .045), .14, .09, fc=FROZEN[0], ec=FROZEN[1], lw=.7)); T(.29, y1, 'Frozen', 6.3, ha='left')
ax.add_patch(Rectangle((.80, y1 - .045), .14, .09, fc=TRAIN[0], ec=TRAIN[1], lw=.7))
T(.99, y1, 'Trained: 3.01 M parameters (LoRA 0.29 M, decoder 2.72 M)', 6.3, ha='left')
T(4.10, y1, 'C: concatenation      $\\uparrow$2: two-fold upsampling', 6.3, ha='left')
T(.10, y2, '$W_Q$, $W_K$, $W_V$: frozen weight matrices that make the queries (Q), keys (K) and values (V) of attention'
           '      $A$, $B$: the two small trainable LoRA matrices (rank 8)', 6.3, ha='left')
T(.10, y3, '$z_k$: logit map of member $k$      $T_k$: temperature of member $k$, fitted on its held-out dataset'
           '      $p$: lesion probability of each pixel      $x$: input scan', 6.3, ha='left')

fig.savefig(f'{OUT}/fig2_architecture_v3.pdf', dpi=600)
fig.savefig(f'{OUT}/fig2_architecture_v3.png', dpi=300)
