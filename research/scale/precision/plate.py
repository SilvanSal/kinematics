"""clean background per target frame (pure camera rotation -> homography) + textured fighters"""
from core import *
import cv2
def Kmat(f): F=cam(f)[1];return np.array([[F,0,W/2],[0,F,H/2],[0,0,1.]])
def Hom(a,b): Ra,Rb=cam(a)[0],cam(b)[0];return Kmat(b)@Rb@Ra.T@np.linalg.inv(Kmat(a))
SRC=[62,75,90,105,120,135,150,165,180,195,210,225,240,255,270,285,300,315,330,345,360,375,390,405,420,435,450,465,478]
def load(D_=D):
    v=cv2.VideoCapture(D+"video.mp4");f=-1;im={}
    while True:
        ok,x=v.read();f+=1
        if not ok:break
        if f in SRC: im[f]=x
    bx={}
    for t in tracks().values():
        for f,b in zip(t["frames"],t["boxes"]):
            if int(f) in im: bx.setdefault(int(f),[]).append(b)
    return im,bx
def med(st):
    a=np.sort(st,0);n=(~np.isnan(a[...,0])).sum(0);i=np.clip((n-1)//2,0,None);return np.take_along_axis(a,i[None,...,None],0)[0]
def plate(f,im,bx,fast=0):
    st=[];ms=[]
    for g in (SRC[1::3] if fast else SRC):
        A=Hom(g,f);x=cv2.warpPerspective(im[g],A,(W,H),flags=cv2.INTER_AREA);m=np.full((H,W),255,np.uint8)
        for b in bx.get(g,[]):
            x1,y1,x2,y2=b;pw=.12*(x2-x1);m[max(0,int(y1-20)):int(y2+25),max(0,int(x1-pw)):int(x2+pw)]=0
        if 100<g<330: m[850:,780:1180]=0     # round badge
        st.append(x);ms.append(cv2.warpPerspective(m,A,(W,H),flags=cv2.INTER_NEAREST)>0)
    st=np.stack(st).astype(np.float32);ms=np.stack(ms);st[~ms]=np.nan
    with np.errstate(all="ignore"): p=np.nanmedian(st,0) if not fast else med(st)
    bad=np.isnan(p[...,0]);p=np.nan_to_num(p).astype(np.uint8);return cv2.inpaint(p,bad.astype(np.uint8),5,cv2.INPAINT_TELEA) if bad.any() else p,bad.mean()
if __name__=="__main__":
    im,bx=load();T=[]
    for f in(130,264,300): p,b=plate(f,im,bx);print(f,"unseen share",b);T.append(cv2.resize(p,(960,540)))
    cv2.imwrite("plate.jpg",np.hstack(T))
