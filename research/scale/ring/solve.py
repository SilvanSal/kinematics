"""PnP on rope corners, one hand-named frame: free focal, position, rotation, rope heights. Ring half size H fixes scale."""
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rn
W,Hh=1920,1080
H=3.05
C={"FL":(-1,-1),"FR":(1,-1),"NL":(-1,1),"NR":(1,1)}   # x right, z toward the camera
P90={("FL",0):(197,497),("FL",1):(200,568),("FL",2):(203,648),("FL",3):(205,724),
     ("FR",0):(1772,498),("FR",1):(1770,570),("FR",2):(1772,650),("FR",3):(1768,729),
     ("NL",0):(79,779),("NL",1):(78,862),("NL",2):(83,954),("NL",3):(85,1045),
     ("NR",0):(1901,779),("NR",1):(1897,866),("NR",2):(1899,957),("NR",3):(1899,1046)}
def world(keys,h,half=H): return np.array([[C[c][0]*half,h[r],C[c][1]*half] for c,r in keys])
def rot(pan,tilt,roll):   # world(y up, z to camera) -> cam (x right,y down,z fwd)
    base=np.diag([1.,-1,-1])
    return Rn.from_euler("zxy",[roll,tilt,pan]).as_matrix()@base
def proj(X,c,f,ang):
    q=(X-c)@rot(*ang).T
    return np.stack([W/2+f*q[:,0]/q[:,2],Hh/2+f*q[:,1]/q[:,2]],1)
def fit(P,half=H,x0=None,loss="linear"):
    keys=list(P);uv=np.array([P[k] for k in keys],float)
    def un(q): return q[0:3],np.exp(q[3]),q[4:7],np.r_[q[7:11]]
    def r(q):
        c,f,a,h=un(q)
        return np.r_[(proj(world(keys,h,half),c,f,a)-uv).ravel(), 0.3*(np.mean(h)-0.92)/0.01]   # gauge: mean rope height (floor not seen by ropes)
    best=None
    for d,ht in ((12,3),(25,5),(40,8)):
        q0=np.r_[0,ht,d,np.log(1500/6.1*d),0,-np.arctan2(ht-1,d),0,1.37,1.07,.76,.46]
        s=least_squares(r,q0,x_scale=np.r_[1,1,1,.1,.01,.01,.01,.1,.1,.1,.1],max_nfev=3000,loss=loss)
        if best is None or s.cost<best.cost: best=s
    c,f,a,h=un(best.x);e=(proj(world(keys,h,half),c,f,a)-uv)
    return dict(c=c,f=f,a=a,h=h,rms=np.sqrt((e**2).mean()),e=dict(zip(keys,e.round(1).tolist())))
if __name__=="__main__":
    m=fit(P90);print({k:(np.round(v,3) if k!="e" else v) for k,v in m.items()})
    rng=np.random.default_rng(0);B=[]
    for _ in range(60):
        b=fit({k:np.array(v)+rng.normal(0,4,2) for k,v in P90.items()});B.append(np.r_[b["c"],b["f"],b["h"]-b["h"][3]])
    print("sd with 4 px click noise: cx cy cz f h..",np.std(B,0).round(3))
