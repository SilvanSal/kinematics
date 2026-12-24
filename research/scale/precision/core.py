import sys,os,pickle,numpy as np,json
sys.dont_write_bytecode=True
S=os.path.dirname(os.path.abspath(__file__)); R=r"C:\Users\Admin\Documents\Programming\Movement_Analysis"
sys.path[:0]=[S,S+r"\..\frozen",R,R+r"\third_party\sam-3d-body"]; D=R+r"\out\yt_0vnOfawuQF4_5-13"+"\\"
from solve import rot
W,H=1920,1080
_z=pickle.load(open(S+"/ptz.pkl","rb"));TH=_z["th"];_b=pickle.load(open(S+"/ba.pkl","rb"));_q,_F=_b["q"],_b["F"]
C,RO=_q[:3],_q[3]; _KT={f:_q[8+3*i:11+3*i] for i,f in enumerate(_F)}
def cam(f):
    """R (world y-up -> cam x right,y down,z fwd), focal, centre"""
    d=np.array([np.interp(f,_F,[_KT[g][j]-TH[g][j] for g in _F]) for j in range(3)]);th=TH[f]+d
    return rot(th[0],th[1],RO),float(np.exp(th[2])),C
def project(X,f):
    Rm,F,c=cam(f);q=(X-c)@Rm.T;return np.stack([W/2+F*q[...,0]/q[...,2],H/2+F*q[...,1]/q[...,2]],-1)
def cast(uv,f,y=0.):
    Rm,F,c=cam(f);d=np.concatenate([(np.asarray(uv,float)-[W/2,H/2])/F,np.ones(np.shape(uv)[:-1]+(1,))],-1)@Rm
    return c+d*((y-c[1])/d[...,1:2])
COCO=[0,1,2,3,4,5,6,7,8,62,41,9,10,11,12,13,14]
CN=["nose","leye","reye","lear","rear","lsho","rsho","lelb","relb","lwri","rwri","lhip","rhip","lkne","rkne","lank","rank"]
def tracks(): return pickle.load(open(D+"cache_tracks.pkl","rb"))
def raw(): return pickle.load(open(D+"cache_sam_raw_10_9+948.pkl","rb"))
def refined(): return pickle.load(open(D+"cache_3d_sam3d_10_9+948.pkl","rb"))
