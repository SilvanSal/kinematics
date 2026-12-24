from layout import *
from trig2 import run
import warnings;warnings.filterwarnings("ignore")
C=Clip("yt_0vnOfawuQF4_5-13",480,60)
def rep(n,im):cv2.imwrite(n,im,[1,90]);h,w=im.shape[:2];print(n,w,h,"patches",patches(w,h),"tok",tok(w,h))
W=lambda ms:round(ms*60/1000)
# 1) same punch at 10 fps, two unlucky/lucky phases, 256 cells
f=296;b=C.box(np.arange(f-12,f+13))
rows=[]
for ph in(0,50):
    ms=[ph+100*k for k in(-2,-1,0,1)]
    rows.append(sheet([C.crop(f-2+W(m),b,256) for m in ms],4,[f"{m:+d}ms" for m in ms]))
rep("uniform10fps_296.jpg",np.vstack(rows))
# 2) two-scale: 4 context cells (192) + 8 zoom cells (192) on the TARGET head, fixed window
tgt={264:(1,'jab by athlete'),284:(1,''),296:(0,''),373:(0,''),402:(1,'')}
for f,(t,_) in tgt.items():
    b=C.box(np.arange(f-12,f+13))
    hd=C.X[t][f-6:f+7,:5].reshape(-1,2);hd=np.nanmedian(hd,0);z=(hd[0],hd[1],b[2]*.46)
    ms=[-200,-67,33,200];ctx=sheet([C.crop(f+W(m),b,192) for m in ms],4,[f"{m:+d}" for m in ms])
    mz=[-100,-67,-33,0,17,33,67,133];zo=sheet([C.crop(f+W(m),z,192) for m in mz],4,[f"{m:+d}" for m in mz])
    rep(f"twoscale_{f}.jpg",np.vstack([ctx,zo]))
# 3) time-coded colour: B=t-50, G=t, R=t+50 grey
o=[]
for f in(264,296,373,402):
    b=C.box(np.arange(f-12,f+13));g=[cv2.cvtColor(C.crop(f+W(m),b,384),6) for m in(-50,0,50)];o.append(cv2.merge(g))
rep("timecolour_4moments.jpg",np.hstack(o))
# 4) skeleton only
BN=[(5,6),(5,7),(7,9),(6,8),(8,10),(5,11),(6,12),(11,12),(0,5),(0,6)]
def skel(i,b,s):
    im=np.zeros((s,s,3),np.uint8);k=s/b[2]
    for x,c in zip(C.X,((60,60,255),(80,220,80))):
        p=(x[i]-[b[0]-b[2]/2,b[1]-b[2]/2])*k
        for a,d in BN:
            if np.isfinite(p[[a,d]]).all():cv2.line(im,tuple(p[a].astype(int)),tuple(p[d].astype(int)),c,2,16)
        for w in(9,10):
            if np.isfinite(p[w]).all():cv2.circle(im,tuple(p[w].astype(int)),4,c,-1,16)
        if np.isfinite(p[0]).all():cv2.circle(im,tuple(p[0].astype(int)),int(.05*s),c,1,16)
    return im
f=296;b=C.box(np.arange(f-12,f+13));ms=[-200,-133,-67,-33,0,33,100,200]
rep("skeleton_296.jpg",sheet([skel(f+W(m),b,192) for m in ms],4,[f"{m:+d}" for m in ms]))
# 5) triage mosaic: 16 candidate moments, 3 cells each (-83,0,+83), 128px
k=run("yt_0vnOfawuQF4_5-13",480,60.,.45,1.0,1)[:16];cs=[];lb=[]
for j,(p,r,h,s) in enumerate(k):
    b=C.box(np.arange(p-8,p+9))
    for m in(-83,0,83):cs.append(C.crop(p+W(m),b,128));lb.append(f"{j+1}"+"abc"[(m+83)//83])
rep("triage_16x3_128.jpg",sheet(cs,12,lb))
# 6) continuous exchange 4.2-5.2 s at 15 fps, 16 cells 256
fr=list(range(250,314,4));b=C.box(np.array(fr));rep("exchange_15fps_256.jpg",sheet([C.crop(i,b,256) for i in fr],4,[f"{i/60:.2f}s" for i in fr]))
# old film
import json
D=Clip("yt_isLkzN3d7rA",2448,60);tb=json.load(open(R+"out/yt_isLkzN3d7rA/timebase.json"));cv=np.interp(np.arange(2448),np.arange(len(tb["curve"]))*tb["curve_every"],tb["curve"])
k=run("yt_isLkzN3d7rA",2448,248.,.3,1.0,4);k=sorted(k,key=lambda x:-x[3])[:4];print("ali cands",k)
for p,r,h,s in k:
    fac=cv[p];ms=[-200,-133,-67,-33,0,33,100,200];fr=[p+round(m*60*fac/1000) for m in ms];b=D.box(np.arange(max(0,min(fr)),max(fr),4))
    rep(f"ali_{p}_{r}_{h}_256.jpg",sheet([D.crop(i,b,256) for i in fr],4,[f"{m:+d}ms" for m in ms]));print("factor",round(fac,2))
