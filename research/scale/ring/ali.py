import sys,json,cv2,numpy as np
S=sys.argv[1];sys.path.insert(0,S)
from solve import *
P={("FL",0):(840,200),("FL",1):(845,385),("FL",2):(830,560),("FL",3):(830,740),("NL",0):(172,300),("NL",1):(190,553),("NL",2):(180,790),("NL",3):(175,1010)}
LN={("F",0):203,("F",1):388,("F",3):752,("N",0):318,("N",1):577,("N",2):812,("N",3):1046}  # rope height in the picture at x=1850
def solve(P,LN,sd=1):
    keys=list(P);uv=np.array([P[k] for k in keys],float)
    def un(q): return q[:3],np.exp(q[3]),q[4:7],q[7:11]
    def r(q):
        c,f,a,h=un(q);o=[(proj(world(keys,h),c,f,a)-uv).ravel()]
        for (s,i),y in LN.items():
            z=-H if s=="F" else H
            p=proj(np.array([[-H,h[i],z],[H*.2,h[i],z]]),c,f,a);t=(1850-p[0,0])/(p[1,0]-p[0,0])
            o.append([p[0,1]+t*(p[1,1]-p[0,1])-y])
        o.append([(h.mean()-.92)/.001]);return np.concatenate(o)
    best=None
    for d in (8,14,25):
        for y0 in (1,2.5):
          for x0 in (-2,0,2):
            q0=np.r_[x0,y0,d,np.log(180/.305*d),0,-np.arctan2(y0-1,d),0,1.37,1.07,.76,.46]
            s=least_squares(r,q0,x_scale=np.r_[1,1,1,.1,.01,.01,.01,.1,.1,.1,.1],max_nfev=2000)
            if best is None or s.cost<best.cost:best=s
    c,f,a,h=un(best.x);return c,f,a,h,r(best.x)[:-1]
c,f,a,h,e=solve(P,LN);print("Ali f1200 cam",c.round(2),"f",round(float(f)),"heights",h.round(2),"spacing",(-np.diff(h)).round(3),"rms px",np.sqrt((e**2).mean()).round(1))
rng=np.random.default_rng(0);B=[]
for _ in range(25):
    q=solve({k:np.array(v)+rng.normal(0,6,2) for k,v in P.items()},{k:v+rng.normal(0,4) for k,v in LN.items()});B.append(np.r_[q[0],q[1]])
print("sd (6 px clicks)",np.std(B,0).round(2))
v=cv2.VideoCapture("out/yt_isLkzN3d7rA/video.mp4");v.set(1,1200);ok,im=v.read()
E=[(-1,-1),(1,-1),(1,1),(-1,1)]
for hh in list(h)+[0]:
    for s in ((3.05,) if hh else (3.05,3.66)):
        for i in range(4):
            q=np.linspace([E[i][0]*s,hh,E[i][1]*s],[E[(i+1)%4][0]*s,hh,E[(i+1)%4][1]*s],40);p=proj(q,c,f,a)
            cv2.polylines(im,[np.clip(p,-9e3,9e3).round().astype(np.int32)],False,(0,255,255) if hh else (255,120,0),2,cv2.LINE_AA)
cv2.putText(im,"Ali-Frazier f1200: camera solved from ropes + corner pads (hand-named points)",(20,50),0,1.1,(0,255,255),3)
cv2.imwrite(S+"/ali_ring.jpg",im)
