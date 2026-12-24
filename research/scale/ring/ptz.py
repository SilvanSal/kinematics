"""Fixed camera position from one named frame; then only pan, tilt, zoom per frame, from KLT ray landmarks (CPU)."""
import cv2,sys,pickle,time,numpy as np
S=sys.argv[1];sys.path.insert(0,S)
from solve import *
cv2.setNumThreads(4)
D="out/yt_0vnOfawuQF4_5-13/"
m=fit(P90);c=m["c"];roll=m["a"][2]
tr=pickle.load(open(D+"cache_tracks.pkl","rb"));bx={}
for t in tr.values():
    for f,b in zip(t["frames"],t["boxes"]): bx.setdefault(int(f),[]).append(b)
sc=.5
def pr(d,th):
    q=d@rot(th[0],th[1],roll).T;return np.stack([W/2+np.exp(th[2])*q[:,0]/q[:,2],Hh/2+np.exp(th[2])*q[:,1]/q[:,2]],1)
def ray(uv,th):
    q=np.c_[(uv-[W/2,Hh/2])/np.exp(th[2]),np.ones(len(uv))];return q@rot(th[0],th[1],roll)
def gn(d,uv,th,it=8):
    th=th.copy()
    for _ in range(it):
        r0=pr(d,th)-uv;J=np.stack([(pr(d,th+e)-uv-r0)/1e-5 for e in np.eye(3)*1e-5],2)
        n=np.linalg.norm(r0,axis=1);w=1/(1+(n/2.)**2)**2
        A=np.einsum("nij,n,nik->jk",J,w,J);b=np.einsum("nij,n,ni->j",J,w,r0)
        s=np.linalg.solve(A,b);th-=s
        if np.abs(s).max()<1e-8:break
    return th,np.linalg.norm(pr(d,th)-uv,axis=1)
def grab(frames):
    v=cv2.VideoCapture(D+"video.mp4");out={};v.set(1,min(frames))
    for f in range(min(frames),max(frames)+1):
        ok,im=v.read()
        if not ok:break
        if f in frames: out[f]=cv2.cvtColor(cv2.resize(im,None,fx=sc,fy=sc,interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2GRAY)
    return out
def run(seq):
    t0=time.time();G=grab(set(seq));tg=time.time()-t0;t0=time.time()
    th=np.r_[m["a"][0],m["a"][1],np.log(m["f"])];out={seq[0]:th};info={}
    p=np.zeros((0,1,2),np.float32);d=np.zeros((0,3));prev=None
    for f in seq:
        g=G[f]
        mask=np.full(g.shape,255,np.uint8);mask[:8]=0;mask[-8:]=0;mask[:,:8]=0;mask[:,-8:]=0
        for b in bx.get(f,[]):
            x1,y1,x2,y2=(np.array(b[:4])*sc).astype(int);mask[max(0,y1-5):y2+5,max(0,x1-10):x2+10]=0
        if prev is not None:
            p1,st,_=cv2.calcOpticalFlowPyrLK(prev,g,p,None,winSize=(15,15),maxLevel=3)
            ok=st.ravel()==1;p,d=p1[ok],d[ok]
            A,inl=cv2.estimateAffinePartial2D(pr(d,th).astype(np.float32),(p[:,0]/sc).astype(np.float32),ransacReprojThreshold=4)
            k=inl.ravel()==1
            th,_=gn(d[k],p[k,0]/sc,th)
            e=np.linalg.norm(pr(d,th)-p[:,0]/sc,axis=1);keep=e<4
            xy=p[:,0].astype(int);keep&=(xy[:,0]>=0)&(xy[:,1]>=0)&(xy[:,0]<g.shape[1])&(xy[:,1]<g.shape[0])
            q=np.zeros(len(p),bool);q[keep]=mask[xy[keep,1],xy[keep,0]]>0;keep=q
            p,d=p[keep],d[keep];out[f]=th;info[f]=(int(k.sum()),float(np.median(e[keep])))
        if len(p)<220:
            mk=mask.copy()
            for x,y in p[:,0]: cv2.circle(mk,(int(x),int(y)),7,0,-1)
            n=cv2.goodFeaturesToTrack(g,400-len(p),.01,7,mask=mk)
            if n is not None: p=np.r_[p,n];d=np.r_[d,ray(n[:,0]/sc,out[f])]
        prev=g
    return out,info,tg,time.time()-t0
if __name__=="__main__":
    a,ia,t1,t2=run(list(range(90,480)));b,ib,_,_=run(list(range(90,59,-1)))
    a.update(b);print(f"decode {t1:.1f}s track {t2:.1f}s for 390 frames = {t2/390*1000:.1f} ms/frame")
    pickle.dump(dict(m=m,th=a,c=c,roll=roll),open(S+"/ptz.pkl","wb"))
    CK={210:{("FR",0):(1800,222),("FR",1):(1795,360),("FR",2):(1805,515),("FR",3):(1803,677)},
        330:{("FR",0):(1248,42),("FR",1):(1245,212),("FR",2):(1253,400),("NR",0):(1568,722),("NR",1):(1575,932)},
        420:{("FR",0):(1358,60),("FR",1):(1350,213),("NR",0):(1680,742),("NR",1):(1690,952)},
        470:{("FR",0):(1782,22),("FR",1):(1778,195),("FR",2):(1785,390),("FR",3):(1783,590)}}
    for f,P in CK.items():
        X=world(list(P),m["h"]);e=pr(X-c,a[f])-np.array(list(P.values()),float)
        print(f,"focal",round(float(np.exp(a[f][2]))),"n,res",ia[f],"err px",e.round(0).tolist())
