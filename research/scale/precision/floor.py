from core import *
from scipy.signal import savgol_filter
def kpd(t):
    tr=tracks();d={};b={}
    for u in ((10,) if t==10 else (9,48)):
        for f,k,bb in zip(tr[u]["frames"],tr[u]["kp"],tr[u]["boxes"]): d[int(f)]=k;b[int(f)]=bb
    return d,b
def planted(t):
    """frames where both YOLO ankles, cast on the canvas (y=.09), stand still; -> {f:(L,R) world}"""
    K,_=kpd(t);fr=[f for f in sorted(K) if f in TH];out={}
    A={f:cast(K[f][[15,16],:2],f,.09) for f in fr if K[f][[15,16],2].min()>.6 and K[f][[15,16],1].max()<1060}
    for f in A:
        n=[g for g in range(f-5,f+6) if g in A]
        if len(n)<9: continue
        P=np.array([A[g] for g in n]);tt=np.array(n)-f
        v=np.array([[np.polyfit(tt,P[:,i,a],1)[0]*60 for a in (0,2)] for i in (0,1)]);sp=np.linalg.norm(v,axis=1)
        res=P.std(0)[:,[0,2]].max()
        if sp.max()<.35: out[f]=np.median(P,0)
    return out
def rayrot(uvc,f_from,f_to):
    """rotation taking the viewing ray under focal f_from to the ray under f_to (camera frame x right,y down,z fwd)"""
    a=np.r_[(uvc-[W/2,H/2])/f_from,1];b=np.r_[(uvc-[W/2,H/2])/f_to,1];a/=np.linalg.norm(a);b/=np.linalg.norm(b)
    v=np.cross(a,b);c=a@b;V=np.array([[0,-v[2],v[1]],[v[2],0,-v[0]],[-v[1],v[0],0]]);return np.eye(3)+V+V@V/(1+c)
def center(X,cam_t,F): # pelvis pixel
    p=X[[9,10]].mean(0)+cam_t;return np.array([W/2+F*p[0]/p[2],H/2+F*p[1]/p[2]])
