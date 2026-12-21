# Workflow figure, version 4 (= version 3 plus the key results highlighted in the evaluation stage). Version 3: no panel letters, arrows that connect the four stages,
# and an evaluation stage written as text. Based on fig1_workflow_v2_source.py.
# Run from the folder "Q journal materials":  python fig1_workflow_v3_source.py <folder with uclm.npz> <output name>
import numpy as np,sys
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mp
from matplotlib.patches import FancyBboxPatch,Polygon,Circle,Rectangle
S,OUT=sys.argv[1:3]
plt.rcParams.update({'mathtext.fontset':'custom','mathtext.it':'Arial:italic','mathtext.rm':'Arial','font.family':'Arial','pdf.fonttype':42})
W,H=7.16,5.75
SH=.5   # extra height of the evaluation stage; everything above it moves up by SH
BRA,WHU,UC,UN='#2F6DB5','#D97B1E','#3C8D4F','#7D55A3'
INK,GR,ACC,OK,BAD='#1F2933','#66727F','#C8443A','#2E8B57','#C8443A'
fig=plt.figure(figsize=(W,H))
def layer(dy,z):
    a=fig.add_axes([0,0,1,1]); a.set_xlim(0,W); a.set_ylim(-dy,H-dy); a.axis('off'); a.patch.set_alpha(0); a.set_zorder(z); return a
def box(x,y,w,h,fc='white',ec=GR,lw=.8,r=.05,ls='-',z=2): ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle=f'round,pad=0,rounding_size={r}',fc=fc,ec=ec,lw=lw,ls=ls,zorder=z))
def T(x,y,s,fs=7.5,c=INK,w='normal',ha='center',va='center',z=6,**k): ax.text(x,y,s,fontsize=fs,color=c,weight=w,ha=ha,va=va,zorder=z,linespacing=1.15,**k)
def arr(x0,y0,x1,y1,c=INK,lw=1.1): ax.annotate('',(x1,y1),(x0,y0),arrowprops=dict(arrowstyle='-|>,head_width=.16,head_length=.3',color=c,lw=lw,shrinkA=0,shrinkB=0),zorder=5)
def img(a,x,y,s,ec='white',lw=.8,z=3,**k):
    if a.ndim==2 and 'cmap' not in k: k.update(cmap='gray',vmin=0,vmax=255)
    xl,yl=ax.get_xlim(),ax.get_ylim()
    ax.imshow(a,extent=(x,x+s,y,y+s),aspect='auto',zorder=z,interpolation='lanczos',**k); ax.add_patch(Rectangle((x,y),s,s,fc='none',ec=ec,lw=lw,zorder=z+.1)); ax.set_xlim(xl); ax.set_ylim(yl)
def panel(x,y,w,h,t,tx=None,fc='#F5F7F9'):
    box(x,y,w,h,fc=fc,ec='#C9D1D9',r=.07,z=0); T(x+.1 if tx is None else tx,y+h-.14,t,8.5,w='bold',ha='left')
def chip(x,y,s,c,w=.72,h=.23,fs=7): box(x,y-h/2,w,h,fc=c,ec=c,r=.05,z=4); T(x+w/2,y-.005,s,fs,'white','bold')
def thermo(x,y,c):
    ax.add_patch(FancyBboxPatch((x-.035,y-.1),.07,.27,boxstyle='round,pad=0,rounding_size=.035',fc='white',ec=INK,lw=.8,zorder=4)); ax.add_patch(Circle((x,y-.13),.07,fc=c,ec=INK,lw=.8,zorder=5)); ax.add_patch(Rectangle((x-.014,y-.1),.028,.17,fc=c,ec='none',zorder=6))
g=lambda a:np.repeat(a[...,None],3,2)
def outline(X,M,c):
    a=g(X).astype(float); col=np.array(matplotlib.colors.to_rgb(c))*255
    a[M]=a[M]*.65+col*.35; e=M.copy()
    for k in range(1,5): e&=np.roll(M,k,0)&np.roll(M,-k,0)&np.roll(M,k,1)&np.roll(M,-k,1)
    a[M&~e]=col; return a.astype('uint8')
u=np.load(S+'/uclm.npz'); A,B=15,20
zb=np.load('experiments/cache/BUS-BRA.npz'); zc=np.load('experiments/cache/BUS-UC.npz')
def good(z,lo=.08,hi=.16,n=3):
    a=(z['Y']>0).mean((1,2)); c=[i for i in range(len(a)) if lo<a[i]<hi]; return z['X'][c[len(c)//n]]
sb,sc=good(zb),good(zc)

# ----------------------------------------------------------------- data + training (drawn in the old coordinates, shifted down)
DAB=-.39; ax=layer(DAB+SH,1)
y0=3.1; h=2.5
panel(.02,y0,1.86,h,'Data')
img(sb,.14,4.56,.66); img(sc,.26,4.42,.66)
for i,(n,c) in enumerate((('BUS-BRA',BRA),('BUSI_WHU',WHU),('BUS-UC',UC))): chip(1.06,5.1-i*.27,n,c)
T(.14,4.28,'3 source datasets',7.5,w='bold',ha='left')
xb,wb=.14,1.64
for a,f,c,t in ((0,.7,'#4A5A6A','Train 70%'),(.7,.1,'#8E9BA8',''),(.8,.2,'#B9C3CC','Test')):
    ax.add_patch(Rectangle((xb+a*wb,4.0),f*wb-.012,.16,fc=c,ec='none',zorder=3)); T(xb+(a+f/2)*wb,4.078,t,6.5,'white' if a==0 else INK)
T(xb+.75*wb,3.93,'Validation',6.5,va='center')
ax.plot([.14,1.76],[3.84,3.84],color='#C9D1D9',lw=.8); T(.14,3.74,'2 unseen datasets',7.5,w='bold',ha='left'); T(1.76,3.74,'test only',7,GR,ha='right')
img(u['X'][A],.2,3.16,.5)
chip(1.06,3.54,'BUS-UCLM',UN); chip(1.06,3.27,'BrEaST',UN)

panel(1.98,y0,5.16,h,'Train and calibrate DHO-LoRA')
ys=[4.82,4.22,3.62]; D=dict(B=('BUS-BRA',BRA),W=('BUSI_WHU',WHU),U=('BUS-UC',UC))
T(2.83,5.2,'Train on two datasets',7.5,w='bold'); T(6.33,5.2,'Calibrate on the third',7.5,w='bold')
ax.add_patch(Polygon([(3.83,5.08),(3.83,3.36),(4.55,3.62),(4.55,4.82)],closed=True,fc='#DCE6F0',ec='#54708C',lw=1,zorder=3))
T(4.19,4.47,'DINOv2\nencoder',7.5,w='bold'); T(4.19,3.95,'frozen',7,'#54708C')
for i,(tr,ho) in enumerate((('WU','B'),('BU','W'),('BW','U'))):
    y=ys[i]; yy=y if i==1 else (4.74 if i==0 else 3.70)
    chip(2.07,y,*D[tr[0]]); chip(2.83,y,*D[tr[1]]); arr(3.58,y,3.82,y)
    arr(4.56,yy,4.79,yy)
    box(4.81,yy-.15,.83,.3,fc='#FBE3D0',ec='#C56A1B',lw=1); T(5.225,yy,'Decoder %d'%(i+1),7); box(3.93,yy-.105,.52,.21,fc='#FBE3D0',ec='#C56A1B',z=4); T(4.19,yy,'LoRA %d'%(i+1),7)
    arr(5.65,yy,5.9,yy); thermo(6.02,yy,D[ho][1]); T(6.2,yy+.12,'$T_%d$'%(i+1),8.5); arr(6.36,yy-.05,6.13,yy-.05,D[ho][1]); chip(6.37,yy-.05,*D[ho],w=.7)
T(2.07,3.24,'Three members, each calibrated on a dataset it never saw',7,GR,ha='left')
for x,c,e,t in ((5.1,'#DCE6F0','#54708C','Frozen'),(5.75,'#FBE3D0','#C56A1B','Trained')):
    ax.add_patch(Rectangle((x,3.19),.12,.1,fc=c,ec=e,lw=.8,zorder=3)); T(x+.17,3.24,t,7,ha='left')

# ----------------------------------------------------------------- prediction (old coordinates, shifted down)
DC=-.51; ax=layer(DC+SH,1)
panel(.02,1.68,7.12,1.34,'Predict on a new scanner',tx=2.3); yc=2.28; s=.76
img(u['X'][A],.14,yc-s/2,s); T(.14+s/2,1.75,'New scan',7,va='bottom')
for k in range(3):
    yk=yc+(1-k)*.28; arr(.95,yc,1.26,yk); box(1.28,yk-.11,.72,.22,fc='#FBE3D0',ec='#C56A1B'); T(1.64,yk,'Member %d, $T_%d$'%(k+1,k+1),7); arr(2.01,yk,2.28,yc)
box(2.3,yc-.14,.58,.28); T(2.59,yc,'Average',7); arr(2.89,yc,3.08,yc)
img(u['P'][A],3.1,yc-s/2,s,cmap='magma',vmin=0,vmax=1); T(3.1+s/2,1.75,'Probability map',7,va='bottom'); arr(3.9,yc,4.16,yc)
gx,gy,R=4.56,yc-.08,.34
for a0,a1,c in ((120,180,BAD),(60,120,'#E6B34A'),(0,60,OK)): ax.add_patch(mp.Wedge((gx,gy),R,a0,a1,width=.1,fc=c,ec='white',lw=.6,zorder=4))
ax.plot([gx,gx+.2],[gy,gy+.15],color=INK,lw=1.4,zorder=6); ax.add_patch(Circle((gx,gy),.035,fc=INK,zorder=6))
T(gx,1.75,'Confidence (SDC)',7,va='bottom')
arr(4.98,yc,5.2,yc)
for x,i,c,t1,t2 in ((5.24,A,OK,'High confidence','Accept'),(6.2,B,BAD,'Low confidence','Ask radiologist')):
    img(outline(u['X'][i],u['P'][i]>.5,c),x,yc-s/2,s,ec=c,lw=1.6); T(x+s/2,2.77,t1,7,c,'bold'); T(x+s/2,1.75,t2,7,c,'bold',va='bottom')

# ----------------------------------------------------------------- evaluation, as text (final coordinates)
ax=layer(0,1)
panel(.02,.02,7.12,.95+SH,'Evaluate on the test images')
T(7.04,.83+SH,'Compared with U-Net, frozen DINOv2, seed ensembles, MC dropout, TTA, P-TS and a constant offset',6.5,GR,ha='right')
HI=dict(fc='#FFF1B8',ec='none',pad=1.6,boxstyle='round,pad=0.25'); HB=dict(fc='#FBE0DD',ec='none',boxstyle='round,pad=0.25')
cw,gap=1.66,.087
# (header, metric, highlighted result, colour, highlight, comparison line(s))   values: BUS-UCLM / BrEaST
for k,(q,m,r,c,hb,cmp) in enumerate((
        ('Segmentation accuracy','Dice on unseen scanners','LoRA: 80.3% / 83.0%',BRA,HI,'U-Net: 78.6% / 77.8%\nin distribution: LoRA 90.7%, U-Net 90.6%'),
        ('Calibration','Confidence gap (Dice points)','DHO-LoRA: 2.3 / 2.5',OK,HI,'seed ensemble: 7.2 / 6.6\nall 5 datasets: 1.7 vs 4.3'),
        ('Referral of uncertain scans','Dice of the 80% most confident','85.1% / 87.7%',BRA,HI,'81.9% / 82.5% without referral\nfailure detection AUC 0.82 / 0.94'),
        ('False positives','419 lesion-free BUS-UCLM scans','85–99% flagged',BAD,HB,'in all models\n(a limitation)'))):
    x=.12+k*(cw+gap); box(x,.27,cw,.93); xm=x+cw/2
    T(xm,1.09,q,7.2,w='bold'); T(xm,.96,m,6.4,GR)
    T(xm,.77,r,8,c,'bold',bbox=hb); T(xm,.50,cmp,6.4,GR)
T(W/2,.145,'Values: BUS-UCLM / BrEaST  •  Patient-level bootstrap 95% CI  •  Wilcoxon signed-rank test  •  3 training repeats  •  Leave-one-dataset-out over 5 datasets',6.4,INK)

# ----------------------------------------------------------------- connections between the stages (final coordinates, on top)
ax=layer(SH,5)
L=dict(color=INK,lw=1.1,zorder=5,solid_capstyle='round',solid_joinstyle='round')
# data -> training: the three source datasets feed the three training rows
ax.plot([1.81,1.81],[4.06+DAB,4.82+DAB],**L); ax.plot([1.81,1.95],[4.44,4.44],**L); ax.plot([1.95,1.95],[4.44,3.23],**L)
for y in (4.43,3.83,3.23): arr(1.95,y,2.065,y)
# training -> prediction: the three calibrated members are used at inference
xs=6.72; ym=2.61
ax.plot([xs,xs],[3.135,ym],**L); ax.plot([xs,1.64],[ym,ym],**L); arr(1.64,ym,1.64,2.165)
T(4.2,ym,'three calibrated members',6.5,GR,bbox=dict(fc='white',ec='none',pad=1.2))
# unseen datasets -> new scan
arr(.45,2.765,.45,2.515); T(.52,2.62,'unseen scans',6.5,GR,ha='left')
# prediction -> evaluation
arr(6.1,1.18,6.1,.975); T(6.03,1.075,'mask and confidence of every test scan',6.5,GR,ha='right')

fig.savefig(OUT+'.png',dpi=600); fig.savefig(OUT+'.pdf',dpi=600)
fig.savefig(S+'/prev4.png',dpi=270)

