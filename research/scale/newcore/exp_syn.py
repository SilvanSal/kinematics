"""known truth: a fitted fight as truth; SAM and detector errors = the REAL errors of this clip, shifted in time (so size, jitter, outliers and
their duration are real, but independent of the truth). Compares raw SAM, today's refine (frozen copy, Adam 150) and the new core, in mm."""
from tyson import *
import json
from types import SimpleNamespace as NS
from scipy.spatial.transform import Rotation as Ro
import importlib.util
def mod(n,p): sp=importlib.util.spec_from_file_location(n,p); m=importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m
sys.path.append(HERE+r"\..\..\frozen"); os.chdir(HERE+r"\.."); RB=mod("redbody",HERE+r"\..\redbody.py"); from ma import refine as RF
dev,dt="cuda",torch.float32; D0,cam,g,mhr,H=load(); C=Camera(*cam,dev,dt); f,R,Cc,c=cam; n=len(g); tr=torch.load(HERE+"/truth.pt",weights_only=False); s0=ShotFit(D0,C,60.,mhr,H,dev,dt); x,sc=tr["x"].to(dev),tr["sc"].to(dev)
Xt=s0.points(x,sc).view(n,2,25,3).cpu().numpy(); Rt=(rv(x[:,:3])@s0.R0).view(n,2,3,3).cpu().numpy(); Pt=s0.pose0.index_add(1,s0.b.pcol,x[:,3:s0.nd]).view(n,2,133).cpu().numpy(); real=pickle.load(open(HERE+"/tyson_in.pkl","rb"))["raw"]
cw=lambda X,i:(X-Cc)@R[i].T
def proj(X): q=np.einsum("nij,nkj->nki",R,X-Cc); return c+f[:,None,None]*q[...,:2]/q[...,2:],q[...,2]
F0=float(np.median(np.ravel(real[10]["focal"])))
def make(tau):
    ra={};kp={};pack=[]
    for a,t in enumerate((10,9)):
        d=D0[a]; nz=lambda v:np.roll(v,-tau,axis=0); k=float(s0.b.k[a]); uvt,zt=proj(Xt[:,a][:,[9,10]].mean(1,keepdims=True)); uvt,zt=uvt[:,0],zt[:,0]
        r=real[t]; have={int(q):i for i,q in enumerate(r["frames"])}; ok=np.array([int(q) in have for q in g]); ix=np.array([have.get(int(q),0) for q in g]); kc=(r["kp3d"]+r["cam_t"][:,None])[ix][:,[9,10]].mean(1); j=np.arange(n); fi=lambda v:np.stack([np.interp(j,j[ok],q[ok]) for q in v.reshape(n,-1).T],1).reshape(v.shape)
        ruv=fi(c+F0*kc[:,:2]/kc[:,2:]-uvt); rz=fi(np.log(kc[:,2]/(zt*F0/f/k))); rr=(Ro.from_matrix(d["R0"])*Ro.from_matrix(Rt[:,a]).inv()).as_rotvec(); rp=d["pose0"]-Pt[:,a]
        Rs=(Ro.from_rotvec(nz(rr))*Ro.from_matrix(Rt[:,a])).as_matrix(); ps=Pt[:,a]+nz(rp); uv=uvt+nz(ruv); z0=zt*F0/f/k*np.exp(nz(rz)); L=np.array([init.rayrot(uv[i],c,F0,f[i]) for i in j]); Rc=np.einsum("ij,nkj,nkl,nlm->nim",np.diag(init.FLIP),L,R,Rs); e=Ro.from_matrix(Rc).as_euler("ZYX")
        T=lambda v:torch.as_tensor(np.asarray(v),dtype=torch.float32); b=RB.RedBody(T(d["shape"]),T(d["scale"])); K70=b.fk(b.mp(T(e),T(ps),T(d["hand"]))).numpy()*init.FLIP; pe=np.c_[(uv-c)/F0,np.ones(n)]*z0[:,None]
        ra[t]=dict(frames=g.copy(),global_rot=e,body_pose=ps,hand_pose=np.asarray(d["hand"]),shape=np.repeat(d["shape"][None],n,0),scale=np.repeat(d["scale"][None],n,0),kp3d=K70,cam_t=pe-K70[:,[9,10]].mean(1),focal=np.full(n,F0),joints=np.zeros((n,1,3)),markers=np.zeros((n,1,3)),mhr=np.zeros((n,204)))
        rk=pickle.load(open(HERE+"/tyson_in.pkl","rb"))["kp"][t]; ob=np.array([rk.get(int(q),np.zeros((17,3))) for q in g],float); uv17,_=proj(Xt[:,a][:,COCO]); res=np.where(ob[...,2:]>.05,ob[...,:2]-uv17,0); kp[t]=np.concatenate([uv17+nz(res),nz(ob[...,2:])],-1); pack.append((L,k))
    return ra,kp,pack
def score(name,X,rel=False):
    o=[]
    for a in (0,1):
        A,B=X[:,a],Xt[:,a]; q=lambda v:v-v[:,[9,10]].mean(1,keepdims=True); E=np.einsum("nij,nkj->nki",R,q(A)-q(B)); d=np.linalg.norm(E,axis=-1)*1000; w=d[:,21:25]; v=lambda Z:np.linalg.norm(np.diff(q(Z)[:,21:23],axis=0),axis=-1)*60; pk=v(B)>4.; 
        o.append([d[:,:21].mean(),np.percentile(d[:,:21],95),w.mean(),np.percentile(w,95),np.abs(E[:,21:25,2]).mean()*1000,np.abs(v(A)-v(B))[pk].mean() if pk.any() else np.nan]+([] if rel else [np.linalg.norm((A-B)[:,[9,10]].mean(1)[:,[0,2]],axis=-1).mean()*1000,np.abs((A-B)[:,15:21,1]).mean()*1000]))
    o=np.mean(o,0); print(f"{name:34s} body {o[0]:5.1f} p95 {o[1]:5.1f} | hands {o[2]:5.1f} p95 {o[3]:5.1f} (depth part {o[4]:5.1f}) mm | fast-hand speed error {o[5]:.2f} m/s"+("" if rel else f" | place on canvas {o[6]:.0f} mm, sole height {o[7]:.0f} mm"),flush=True)
class Stub:
    def __init__(s,b): s.b=b
    def mhr_forward(s,z,gr,p,h,scl,sh,ex=None,return_joint_coords=False,**k):
        q=s.b.fk(s.b.mp(gr,p,h)); m=len(q); o=torch.zeros(m,1,3,device=q.device); return (o,q,o.clone(),torch.zeros(m,204,device=q.device)) if return_joint_coords else (None,q)
BK=[*range(21),41,62,30,51]
def ring_rel(r,pack): return np.stack([np.einsum("nji,njk,nlk->nli",R,p[0],r[t]["kp3d"][:,BK])*p[1] for t,p in zip((10,9),pack)],1)
cfgs=json.loads(sys.argv[2]) if len(sys.argv)>2 else [{}]
for tau in json.loads(sys.argv[1]):
    ra,kp,pack=make(tau); print(f"--- errors shifted by {tau} frames"); score("raw SAM",ring_rel(ra,pack),True)
    if len(sys.argv)<=3:
        out={}; t0=time.perf_counter()
        for a,t in enumerate((10,9)):
            est=NS(model=NS(head_pose=Stub(RB.RedBody(torch.as_tensor(D0[a]["shape"],dtype=dt),torch.as_tensor(D0[a]["scale"],dtype=dt),dev,dt)))); ref=dict(R=np.einsum("ij,nkj->nik",R[0],R),zoom=f/f[0])
            out[t]=RF.refine_chunked(ra[t],kp[t],est,60.,np.array([0]),size=(1920,1080),cam_ref=ref,log=False)
        torch.cuda.synchronize(); score(f"today's refine, Adam ({time.perf_counter()-t0:.0f} s)",ring_rel(out,pack),True)
    D=[init.from_sam(ra[t],{int(q):kp[t][i] for i,q in enumerate(g)},g,f,R,Cc,c,(1920,1080),HT[t],mhr,H) for t in (10,9)]
    for w in cfgs:
        s=ShotFit(D,C,60.,mhr,H,dev,dt,w=w).run(gnc=(16.,1.),tol=1e-3); r=s.result(); X=r["X"].transpose(0,1).cpu().numpy(); score(f"new core {json.dumps(w)} ({s.seconds:.1f} s)",X)
        if w==cfgs[0]:
            E=np.einsum("nij,nakj->naki",R,X-Xt); sg=r["sigma"].transpose(0,1).cpu().numpy(); z=np.abs(E/np.maximum(sg,1e-4)); print("   error/sigma 68% point (right, down, depth): body",np.percentile(z[:,:,:21],68,axis=(0,1,2)).round(2),"hands",np.percentile(z[:,:,21:],68,axis=(0,1,2)).round(2))
