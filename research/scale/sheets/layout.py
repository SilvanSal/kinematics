import cv2,numpy as np,math,sys
from trig import load,R
def patches(w,h):return math.ceil(w/32)*math.ceil(h/32)
def tok(w,h):return math.ceil(patches(w,h)*1.2)
class Clip:
    def __init__(s,c,n,fps):
        s.v=cv2.VideoCapture(R+f"out/{c}/video.mp4");s.X=load(c,n);s.n=n;s.fps=fps;s.c={}
    def f(s,i):
        i=int(np.clip(i,0,s.n-1))
        if i not in s.c:
            s.v.set(1,i);s.c[i]=s.v.read()[1]
        return s.c[i]
    def box(s,fr,both=True,mar=.10,upper=True):
        """square window around both upper bodies (nose..hip + wrists) for the frames"""
        P=[]
        for x in s.X:
            q=x[fr][:, [0,3,4,5,6,7,8,9,10,11,12] if upper else slice(None)].reshape(-1,2);P.append(q[np.isfinite(q).all(1)])
        P=np.vstack(P);a,b=np.percentile(P,[2,98],axis=0);cx,cy=(a+b)/2;sz=max(b-a)*(1+2*mar)
        a[1]-=0
        return cx,cy,sz
    def crop(s,i,box,size):
        cx,cy,sz=box;im=s.f(i);x0,y0=cx-sz/2,cy-sz/2;k=size/sz
        M=np.float32([[k,0,-x0*k],[0,k,-y0*k]])
        if k<1: im=cv2.GaussianBlur(im,(0,0),max(.01,.45/k-.3)) if k<.6 else im
        return cv2.warpAffine(im,M,(size,size),flags=cv2.INTER_AREA if k<1 else cv2.INTER_CUBIC)
def sheet(cells,cols,labels):
    H=[]
    for i,(c,l) in enumerate(zip(cells,labels)):
        c=c.copy();cv2.rectangle(c,(0,0),(9*len(l)+6,17),(0,0,0),-1);cv2.putText(c,l,(3,13),0,.45,(255,255,255),1,cv2.LINE_AA)
        c[:,-1]=255;c[-1]=255;H.append(c)
    while len(H)%cols:H.append(np.zeros_like(H[0]))
    return np.vstack([np.hstack(H[i:i+cols]) for i in range(0,len(H),cols)])
