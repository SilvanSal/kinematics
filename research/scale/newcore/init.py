"""Start values for ShotFit from raw SAM 3D Body output + 2D keypoints + the ring camera; puts both fighters on one gap-free frame grid."""
import numpy as np,torch
from scipy.spatial.transform import Rotation as Ro,Slerp
from scipy.ndimage import median_filter
from scipy.signal import savgol_filter
from body import Body
FLIP=np.array([1.,-1,-1])
def rayrot(uv,c,f0,f1):
    """turns a body estimated under focal f0 so that it is seen from the same side under focal f1"""
    a=np.r_[(uv-c)/f0,1]; b=np.r_[(uv-c)/f1,1]; a/=np.linalg.norm(a); b/=np.linalg.norm(b); v=np.cross(a,b); V=np.array([[0,-v[2],v[1]],[v[2],0,-v[0]],[-v[1],v[0],0]]); return np.eye(3)+V+V@V/(1+a@b)
def weights(kp,size):
    """detector confidence -> weight: below .35 ignored, clipped at the picture edge ignored"""
    o=np.array(kp,float); c=np.clip(o[...,2],0,1); o[...,2]=np.where(c>.35,c**2,0)*(o[...,1]<size[1]-12)*(o[...,0]>5)*(o[...,0]<size[0]-5); return o
def from_sam(r,kp_by_frame,grid,f,R,C,c,size,height,mhr,H,occluded=(),pitch=0.):
    """r: raw SAM arrays of one fighter (frames, global_rot, body_pose, hand_pose, shape, scale, kp3d, cam_t, focal); kp_by_frame {frame: (17,3)};
    grid: consecutive frame numbers; f (T), R (T,3,3), C (3), c (2): ring camera on the grid"""
    g=np.asarray(grid); have={int(x):i for i,x in enumerate(r["frames"])}; k=np.array([i for i,x in enumerate(g) if int(x) in have and int(x) not in occluded]); s=np.array([have[int(g[i])] for i in k]); t=np.arange(len(g))
    kc=r["kp3d"][s]+r["cam_t"][s][:,None]; F0=np.ravel(r["focal"])[s].astype(float); pel=kc[:,[9,10]].mean(1); uv=c+F0[:,None]*pel[:,:2]/pel[:,2:]
    Rm=Ro.from_euler("ZYX",r["global_rot"][s]).as_matrix(); Rw=np.stack([R[i].T@rayrot(uv[n],c,F0[n],f[i])@np.diag(FLIP)@Rm[n] for n,i in enumerate(k)])
    if pitch: Rw=np.stack([R[i].T@Ro.from_rotvec([pitch,0,0]).as_matrix()@R[i]@Rw[n] for n,i in enumerate(k)])     # measured mean tilt error of the network, about the picture's horizontal axis
    tc=t.clip(k[0],k[-1]); lin=lambda v:np.stack([np.interp(t,k,q) for q in np.asarray(v,float).reshape(len(k),-1).T],1)
    d=dict(R0=Slerp(k,Ro.from_matrix(Rw))(tc).as_matrix(),pose0=lin(np.unwrap(r["body_pose"][s].astype(float),axis=0)),hand=lin(r["hand_pose"][s]),shape=np.median(r["shape"],0),scale=np.median(r["scale"],0),height=height)
    T=lambda a:torch.as_tensor(np.asarray(a),dtype=torch.float32); b=Body(mhr,H,T(d["shape"])[None],T(d["scale"])[None],[height] if height else None); z=torch.zeros(len(g),dtype=torch.long)
    X=b.points(b.params(T(d["R0"]),T(d["pose0"]),T(d["hand"]),b.sc0[z]),z).numpy(); pe=X[:,[9,10]].mean(1); low=X[:,15:21,1].min(1); uvg=lin(uv); P=[]
    for i in t: ray=np.r_[(uvg[i]-c)/f[i],1]@R[i]; y=pe[i,1]-low[i]; P.append(C+ray*(y-C[1])/ray[1]-pe[i])          # pelvis on its viewing ray, lowest sole on the canvas
    P=np.array(P); d["T0"]=savgol_filter(median_filter(P,(9,1)),15,2,axis=0) if len(P)>30 else P
    from body import BODY; q=kc[:,BODY]; d["uv3"]=lin(c+F0[:,None,None]*q[...,:2]/q[...,2:]).reshape(len(g),-1,2)                  # the network's own 2D points: same point definitions as the body
    d["kp"]=weights(np.array([kp_by_frame.get(int(x),np.zeros((17,3))) for x in g]),size); d["valid"]=np.isin(t,k).astype(float); return d
