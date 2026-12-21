"""Draws the two method figures of the paper as vector PDFs:
fig1_flowchart.pdf (workflow of the study) and fig2_architecture.pdf (the model).
Usage: python draw_figures.py <npz with X (scans) and P (probabilities)> <output folder>"""
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon, Circle, Rectangle

SRC, OUT = sys.argv[1:3]
plt.rcParams.update({'font.family': 'Arial', 'mathtext.fontset': 'stix', 'pdf.fonttype': 42})
INK, GREY = '#1F2933', '#5B6773'
DATA, TRAIN, FROZEN, DEC, OKC, BADC = ('#E9EDF1', '#6B7885'), ('#FBE3D0', '#C0641A'), ('#DCE7F3', '#466A94'), \
    ('#FFF4CC', '#A9851A'), ('#DDF0E3', '#2E8B57'), ('#F8DEDB', '#B83A30')
PLAIN = ('white', '#4A5560')
W = 7.16


def canvas(h):
    global fig, ax
    fig = plt.figure(figsize=(W, h))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, h)
    ax.axis('off')


def T(x, y, s, fs=7, c=INK, w='normal', ha='center', va='center', rot=0, z=8):
    ax.text(x, y, s, fontsize=fs, color=c, weight=w, ha=ha, va=va, rotation=rot, zorder=z, linespacing=1.2)


def box(x, y, w, h, s='', col=PLAIN, fs=7, r=.03, lw=.8, z=3, ls='-', bold=False):
    """Process: rectangle with centre x, y."""
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle=f'round,pad=0,rounding_size={r}', fc=col[0],
                                ec=col[1], lw=lw, zorder=z, ls=ls))
    if s:
        T(x, y, s, fs, w='bold' if bold else 'normal')


def oval(x, y, w, h, s):
    box(x, y, w, h, s, ('#3C4853', '#3C4853'), r=h / 2)
    ax.texts[-1].set(color='white', weight='bold')


def para(x, y, w, h, s, col=DATA, fs=7, k=.09):
    """Data: parallelogram."""
    ax.add_patch(Polygon([(x - w / 2 + k, y + h / 2), (x + w / 2 + k, y + h / 2), (x + w / 2 - k, y - h / 2),
                          (x - w / 2 - k, y - h / 2)], closed=True, fc=col[0], ec=col[1], lw=.8, zorder=3))
    T(x, y, s, fs)


def diamond(x, y, w, h, s, fs=7):
    ax.add_patch(Polygon([(x, y + h / 2), (x + w / 2, y), (x, y - h / 2), (x - w / 2, y)], closed=True, fc=DEC[0], ec=DEC[1],
                         lw=.8, zorder=3))
    T(x, y, s, fs)


def line(*p, c=INK, lw=.9, z=2, ls='-'):
    ax.plot([a for a, _ in p], [b for _, b in p], color=c, lw=lw, zorder=z, ls=ls, solid_joinstyle='miter', solid_capstyle='butt')


def arrow(*p, c=INK, lw=.9, ls='-'):
    """Straight segments through the points, arrow head at the end."""
    if len(p) > 2:
        line(*p[:-1], c=c, lw=lw, ls=ls)
    ax.annotate('', p[-1], p[-2], arrowprops=dict(arrowstyle='-|>,head_width=.13,head_length=.26', color=c, lw=lw, shrinkA=0,
                                                  shrinkB=0, ls=ls), zorder=4)


def picture(a, x, y, s, ec=INK, **k):
    """Square picture with centre x, y."""
    if a.ndim == 2 and 'cmap' not in k:
        k.update(cmap='gray', vmin=0, vmax=255)
    xl, yl = ax.get_xlim(), ax.get_ylim()
    ax.imshow(a, extent=(x - s / 2, x + s / 2, y - s / 2, y + s / 2), aspect='auto', zorder=5, interpolation='lanczos', **k)
    ax.add_patch(Rectangle((x - s / 2, y - s / 2), s, s, fc='none', ec=ec, lw=.8, zorder=6))
    ax.set_xlim(xl)
    ax.set_ylim(yl)


def save(name):
    fig.savefig(f'{OUT}/{name}.pdf', dpi=600)
    fig.savefig(f'{OUT}/{name}.png', dpi=300)


# ===================================================================== Figure 1: flowchart
H = 6.72
canvas(H)


def stage(y0, y1, n, s, col):
    ax.add_patch(Rectangle((.02, y0), W - .04, y1 - y0, fc=col[0], ec='none', alpha=.28, zorder=0))
    ax.add_patch(Rectangle((.02, y0), .27, y1 - y0, fc=col[1], ec='none', zorder=1))
    T(.155, (y0 + y1) / 2, f'{n}  {s}', 7.5, 'white', 'bold', rot=90)


stage(5.13, 6.70, 'A', 'Data preparation', ('#DDE3EA', '#55626F'))
stage(2.73, 5.07, 'B', 'Training and calibration', ('#FBE3D0', '#B25C18'))
stage(1.29, 2.67, 'C', 'Inference', ('#DCE7F3', '#466A94'))
stage(.02, 1.23, 'D', 'Evaluation', ('#DDF0E3', '#3B7F58'))

# A
ya, yb = 6.28, 5.50
oval(.72, ya, .56, .27, 'Start')
para(1.86, ya, 1.08, .46, 'Five public breast\nultrasound datasets')
box(3.22, ya, 1.12, .46, 'Convert to grayscale,\nresize to $352\\times352$')
diamond(4.66, ya, 1.02, .66, 'Source\ndataset?')
para(6.27, ya, 1.24, .46, 'Unseen datasets\nBUS-UCLM, BrEaST')
box(4.66, yb, 1.2, .46, 'Split by patient\n70 / 10 / 20 %')
para(1.62, yb, 1.96, .46, 'Training and validation images\nBUS-BRA, BUSI_WHU, BUS-UC')
para(6.27, yb, 1.24, .46, 'Test images')
arrow((1.0, ya), (1.31, ya)); arrow((2.41, ya), (2.66, ya)); arrow((3.78, ya), (4.15, ya))
arrow((5.17, ya), (5.64, ya)); T(5.37, ya + .08, 'No', 6.5)
arrow((4.66, ya - .33), (4.66, yb + .23)); T(4.78, yb + .335, 'Yes', 6.5)
arrow((6.27, ya - .23), (6.27, yb + .23))
arrow((5.26, yb), (5.64, yb)); T(5.43, yb + .08, 'test', 6.5)
arrow((4.06, yb), (2.61, yb)); T(3.35, yb + .08, 'training, validation', 6.5)

# B
px = 1.62
ax.add_patch(Rectangle((.4, 2.8), 3.98, 2.02, fc='white', ec=TRAIN[1], lw=.9, ls=(0, (4, 2)), zorder=1))
ax.add_patch(Rectangle((4.56, 2.8), 1.72, 2.02, fc='white', ec=GREY, lw=.9, ls=(0, (4, 2)), zorder=1))
T(4.3, 4.72, 'Proposed: DHO-LoRA', 7, TRAIN[1], 'bold', ha='right')
T(4.64, 4.72, 'Comparison models', 7, GREY, 'bold', ha='left')
y1, y2, y3 = 4.36, 3.62, 3.0
box(px, y1, 1.5, .42, 'Hold out source dataset $\\mathcal{D}_k$\n(start with $k=1$)')
box(3.46, y1, 1.56, .42, 'Train LoRA adapters and decoder\non the other two datasets', TRAIN, fs=6.7)
box(3.46, y2, 1.56, .42, 'Fit temperature $T_k$ on the\nvalidation images of $\\mathcal{D}_k$', TRAIN)
diamond(px, y2, .86, .5, '$k=3$ ?', 7.5)
box(px, y3, 1.9, .28, 'Three calibrated members', TRAIN, bold=True)
arrow((px, yb - .23), (px, y1 + .21))
arrow((2.37, y1), (2.68, y1)); arrow((3.46, y1 - .21), (3.46, y2 + .21)); arrow((2.68, y2), (px + .43, y2))
arrow((px, y2 + .25), (px, y1 - .21)); T(px + .07, 4.01, 'No, $k\\leftarrow k+1$', 6.5, ha='left')
arrow((px, y2 - .25), (px, y3 + .14)); T(px + .07, 3.25, 'Yes', 6.5, ha='left')
cx = 5.42
box(cx, y1, 1.56, .42, 'Train U-Net, frozen DINOv2 and\nLoRA on all three datasets', fs=6.7)
box(cx, y2, 1.56, .42, 'Fit temperature on validation\nimages of the same datasets', fs=6.7)
box(cx, y3, 1.56, .28, 'Single models, ensembles', bold=True)
line((px, 4.95), (5.98, 4.95)); ax.add_patch(Circle((px, 4.95), .022, fc=INK, zorder=5))
arrow((5.98, 4.95), (5.98, y1 + .21)); arrow((cx, y1 - .21), (cx, y2 + .21)); arrow((cx, y2 - .21), (cx, y3 + .14))

# C
yp, yq = 2.36, 1.68
box(3.78, yp, 6.1, .3, 'Predict every test image and average the calibrated member probabilities:  '
    '$p=\\frac{1}{K}\\sum_{k}\\,\\sigma(z_k/T_k)$', FROZEN, 7.3)
for x, y in ((px, y3 - .14), (cx, y3 - .14), (6.62, yb - .23)):
    arrow((x, y), (x, yp + .15))
para(1.62, yq, 1.6, .42, 'Lesion mask and\nSoft Dice Confidence')
diamond(3.78, yq, 1.16, .62, 'Confidence\nhigh?')
box(5.7, yq + .17, 1.4, .26, 'Accept the mask', OKC)
box(5.7, yq - .17, 1.4, .26, 'Refer to radiologist', BADC)
arrow((1.62, yp - .15), (1.62, yq + .21)); arrow((2.43, yq), (3.2, yq))
line((4.36, yq), (4.6, yq)); arrow((4.6, yq), (4.6, yq + .17), (5.0, yq + .17)); arrow((4.6, yq), (4.6, yq - .17), (5.0, yq - .17))
T(4.77, yq + .25, 'Yes', 6.5); T(4.77, yq - .25, 'No', 6.5)

# D
ym, yr = .86, .28
xs = [1.18, 2.9, 4.62, 6.34]
for x, a, b in zip(xs, ('Segmentation accuracy', 'Calibration', 'Error detection', 'False positives'),
                   ('Dice, IoU', 'Confidence gap, ECE, NLL', 'AURC', '419 lesion-free images')):
    box(x, ym, 1.5, .38)
    T(x, ym + .045, a, 7, w='bold', va='baseline')
    T(x, ym - .115, b, 6.7, GREY, va='baseline')
    arrow((x, 1.14), (x, ym + .19))
    line((x, ym - .19), (x, .57))
line((1.62, yq - .21), (1.62, 1.14)); line((xs[0], 1.14), (xs[-1], 1.14)); ax.add_patch(Circle((1.62, 1.14), .022, fc=INK, zorder=5))
line((xs[0], .57), (xs[-1], .57)); arrow((3.5, .57), (3.5, yr + .17))
box(3.5, yr, 4.5, .34, 'Robustness: three training seeds, patient-level bootstrap,\nand each of the five datasets once as the unseen one')
oval(6.5, yr, .56, .27, 'End')
arrow((5.75, yr), (6.22, yr))
save('fig1_flowchart')

# ===================================================================== Figure 2: architecture
z = np.load(SRC)
X, P = z['X'][15], z['P'][15]
H = 5.0
canvas(H)


def panel(x, y, w, h, letter, title):
    ax.add_patch(Rectangle((x, y), w, h, fc='white', ec='#B8C1CA', lw=.8, zorder=0))
    T(x + .08, y + h - .13, f'({letter})', 8, w='bold', ha='left')
    T(x + .32, y + h - .13, title, 8, w='bold', ha='left')


def cuboid(x, y, s, d, col, k=.35):
    """Feature map: front face s x s drawn in perspective, depth d to the right. x is the left edge, y the centre."""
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


# (a) one member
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
T(1.42, 3.28, '768 $\\to$ 128', 6.3, GREY, ha='right')
yd = 3.5
line((gx[0], 2.98), (4.12, 2.98)); arrow((4.12, 2.98), (4.12, yd - .085))
plus(4.12, yd, 'C', .085)
T(2.6, 2.89, 'four feature maps of $24\\times24\\times128$', 6.3, GREY)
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
ax.add_patch(Rectangle((.14, 2.72), .15, .1, fc=FROZEN[0], ec=FROZEN[1], lw=.7)); T(.34, 2.77, 'Frozen', 6.5, ha='left')
ax.add_patch(Rectangle((.14, 2.54), .15, .1, fc=TRAIN[0], ec=TRAIN[1], lw=.7)); T(.34, 2.59, 'Trained: 3.01 M parameters (LoRA 0.29 M, decoder 2.72 M)', 6.5, ha='left')
T(7.06, 2.59, '$\\uparrow$2: bilinear upsampling;  C: concatenation', 6.5, GREY, ha='right')

# (b) transformer block with LoRA
panel(.02, .02, 3.5, 2.32, 'b', 'Transformer block with LoRA')
yc = 1.30
rows = [(yc + .42, 'Q', True), (yc, 'K', False), (yc - .42, 'V', True)]
arrow((.1, yc), (.27, yc)); box(.36, yc, .18, .6, '', FROZEN); T(.36, yc, 'LayerNorm', 6.2, rot=90)
line((.45, yc), (.56, yc)); line((.56, yc + .42), (.56, yc - .42))
for y, n, lora in rows:
    if not lora:
        arrow((.56, y), (.74, y)); box(.98, y, .48, .2, f'$W_{n}$', FROZEN, 7.5); arrow((1.22, y), (1.98, y))
        continue
    u = y + .1 if n == 'Q' else y - .1
    v = y - .13 if n == 'Q' else y + .13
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
arrow((.17, yc), (.17, 2.02), (2.44, 2.02), (2.44, yc + .075)); arrow((2.575, yc), (2.575, .66), (3.28, .66), (3.28, yc - .075))
T(1.77, .44, '$W = W_0 + \\frac{\\alpha}{r}\\,B A$', 9)
T(1.77, .17, 'for $W_Q$ and $W_V$ in all 12 blocks, rank $r=8$, $\\alpha=16$', 6.5, GREY)

# (c) ensemble
panel(3.62, .02, 3.52, 2.32, 'c', 'DHO-LoRA ensemble at inference')
picture(X, 3.95, yc, .5)
T(3.95, .93, 'New scan $x$', 6.5)
line((4.2, yc), (4.27, yc)); line((4.27, yc + .5), (4.27, yc - .5))
for k, (y, h) in enumerate(((yc + .5, 'BUS-BRA'), (yc, 'BUSI_WHU'), (yc - .5, 'BUS-UC'))):
    arrow((4.27, y), (4.39, y))
    box(4.855, y, .93, .36, f'Member {k + 1}\n(without {h})', TRAIN, 6.2)
    arrow((5.32, y), (5.43, y)); box(5.64, y, .42, .25, f'$\\sigma(z_{k + 1}/T_{k + 1})$', TRAIN, 6.8)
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
T(6.74, ym - .33, 'Mask $\\hat{y}=[p>0.5]$', 6.5)
box(5.0, .31, 2.1, .42, '', ('#F5F7F9', '#8A96A3'))
T(4.36, .31, 'Soft Dice\nConfidence', 6.5)
T(5.35, .31, '$\\mathrm{SDC}=\\frac{2\\,\\sum_{i}\\; p_i\\,\\hat{y}_i}{\\sum_{i}\\; p_i\\;+\\;\\sum_{i}\\;\\hat{y}_i}$', 8.5)
arrow((6.49, ym), (6.26, ym), (6.26, .31), (6.05, .31))
save('fig2_architecture')