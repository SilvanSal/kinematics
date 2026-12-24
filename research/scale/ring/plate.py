"""'Plate solving': pretend every query frame comes right after a cut (no tracking). Match SIFT to ONE map frame (f90, wide), solve pan/tilt/zoom."""
import sys,time,cv2,numpy as np
S=sys.argv[1];sys.path.insert(0,S)
import ptz
from ptz import *
from cmp import CK
v=cv2.VideoCapture(D+"video.mp4");sift=cv2.SIFT_create(4000,contrastThreshold=.02)
def feat(f,s=.5):
    v.set(1,f);ok,im=v.read();g=cv2.cvtColor(cv2.resize(im,None,fx=s,fy=s,interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2GRAY)
    mk=np.full(g.shape,255,np.uint8)
    for b in bx.get(f,[]): x1,y1,x2,y2=(np.array(b[:4])*s).astype(int);mk[max(0,y1):y2,max(0,x1):x2]=0
    k,d=sift.detectAndCompute(g,mk);return np.array([q.pt for q in k])/s,d
def solve2(mapf,th0,q):
    A,da=feat(mapf,1.0);B,db=feat(q);t=time.time()
    m2=cv2.BFMatcher().knnMatch(db,da,k=2);g=[a for a,b in m2 if a.distance<.8*b.distance]
    a=A[[x.trainIdx for x in g]];b=B[[x.queryIdx for x in g]]
    M,inl=cv2.estimateAffinePartial2D(a,b,ransacReprojThreshold=12,maxIters=5000);k=inl.ravel()==1
    d=ray(a,th0);sc_=np.hypot(M[0,0],M[1,0])
    ctr=(np.linalg.inv(M[:,:2])@(np.array([960,540])-M[:,2]));dd=ray(ctr[None],th0)[0]
    pan=th0[0];th=np.r_[th0[0],th0[1],th0[2]+np.log(sc_)]
    from scipy.optimize import least_squares as LS
    f0=th0[2]+np.log(sc_)
    p0=LS(lambda x:(pr(dd[None],np.r_[x,f0])-[960,540]).ravel()/1e3,th0[:2],x_scale=[1e-2,1e-2]).x
    th=LS(lambda x:np.r_[pr(d[k],x)-b[k]].ravel(),np.r_[p0,f0],x_scale=[1e-3,1e-3,1e-2],loss="soft_l1",f_scale=3,bounds=(np.r_[p0-.05,f0-.15],np.r_[p0+.05,f0+.15])).x
    return th,len(g),int(k.sum()),time.time()-t
th0=np.r_[m["a"][0],m["a"][1],np.log(m["f"])]
for f in (150,210,270,330,420,470):
    th,n,k,t=solve2(90,th0,f);s=f"f{f}: matches {n}, inliers {k}, {t*1000:.0f} ms, focal {np.exp(th[2]):.0f}"
    if f in CK: P=CK[f];s+=", corner err median %.0f px"%np.median(np.linalg.norm(pr(world(list(P),m["h"])-c,th)-np.array(list(P.values()),float),axis=1))
    print(s)
A,da=feat(90,1.0)
