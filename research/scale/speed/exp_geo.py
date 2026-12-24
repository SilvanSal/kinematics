# jointfit windows + leg IK + refine whole clip, old vs subset MHR, on the Tyson clip (project functions, patched in memory)
from common import *
import copy
from ma import contact as CT, camcomp, ring as RING, jointfit as JF, legik as LIK, landmarks as LMK, chaincheck as CC, smoothing as SM, refine as RF
from fastmhr import FastKP
import roma
est=load(); h=est.model.head_pose; PT=Patch(est); S=torch.cuda.synchronize
c="ty"; tids=CL[c][3]; sk=pk(c,2); tr=pickle.load(open(R+r"\out\yt_0vnOfawuQF4_5-13\cache_tracks.pkl","rb"))
t9=tr[9]; m=tr.get(948)
if m is not None:
    for k in ("frames","boxes","kp"): t9[k]=np.concatenate([t9[k],m[k]])
bb={}
for t in tr.values():
    for f,b in zip(t["frames"],t["boxes"]): bb.setdefault(int(f),[]).append(b)
fps=60.0; Tm=CT.background_transforms("v/tyson.mp4",range(1,480),bb)
for t in tids: sk[t]["contacts"]=np.zeros((len(sk[t]["frames"]),2),bool)
cam=camcomp.compensate(sk,tids,Tm,480,1920,1080,[(0,479)]); ring=RING.pseudo_ring(cam,sk,tids)
RING.place(sk,tids,cam,ring,fps,feet_on_canvas=False,ropes=False,log=False); RING.raise_floor(sk,tids,ring,fps)
for t in tids: RING.no_sink(sk[t],fps); SM.apply(sk[t],fps)
lt=LMK.load(); lm=np.array([lt[k]["vertex"] for k in lt])
for t in tids: sk[t]["marker_idx"]=np.array([lt[k]["vertex"] for k in sk[t]["marker_names"]])
CC.report("start",sk,tids,cam,tr,fps)
def full_fast():
    """all outputs from the subset (incl. landmark vertices), no 18k mesh anywhere"""
    cache={}
    lmt=torch.as_tensor(lm,device="cuda")
    def f(z,grot,pose,hand,scale,shape,expr=None,return_keypoints=False,return_joint_coords=False,return_model_params=False,do_pcblend=True,**k):
        if not return_keypoints: return PT.of(z,grot,pose,hand,scale,shape,expr,return_keypoints=False)
        key=float(shape[0].sum())
        if key not in cache: cache[key]=FastKP(h,shape[0].detach(),extra_vertices=lmt)
        F=cache[key]; kp,J,st,V,mp=F(grot,pose,hand,scale,verts=True)
        if not return_joint_coords: return None,kp
        full=torch.zeros((len(kp),18439,3),device="cuda"); full[:,F.vi]=V
        return full,kp,J,mp
    h.mhr_forward=f
class Skel(torch.nn.Module):
    def __init__(s,m): super().__init__(); object.__setattr__(s,"m",m)
    def __call__(s,sh,mp,ex):
        ct=s.m.character_torch; return None,ct.joint_parameters_to_skeleton_state(ct.model_parameters_to_joint_parameters(torch.cat([mp,torch.zeros(len(mp),45,device=mp.device)],1)))
def timed(name,f):
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); S(); t=time.perf_counter(); r=f(); S(); dt=time.perf_counter()-t
    print(f"## {name}: {dt:.1f}s, peak {torch.cuda.max_memory_allocated()/1e9:.2f} GB",flush=True); return r,dt
D=lambda a,b:max(float(np.abs(a[t]["kp3d"]-b[t]["kp3d"]).max()) for t in tids)*1000
W=JF._windows(sk,tids,fps); print("windows",W)
full_fast(); s2=copy.deepcopy(sk); timed("no-overlap fit FAST",lambda:JF.fit_local(s2,tids,cam,ring,est,tr,fps)); CC.report("fast",s2,tids,cam,tr,fps)
PT.off(); s1=copy.deepcopy(sk); timed("no-overlap fit OLD",lambda:JF.fit_local(s1,tids,cam,ring,est,tr,fps)); CC.report("old",s1,tids,cam,tr,fps); print("max diff mm",D(s1,s2),flush=True)
a1,a2=copy.deepcopy(s1),copy.deepcopy(s1); om=h.mhr
class E: pass
def ik(s,mm):
    e=E(); e.model=E(); e.model.head_pose=E(); e.model.head_pose.mhr=mm
    return LIK.solve(s[10],e,fps,name="a",other=s[9])
timed("leg IK FAST (1 fighter)",lambda:ik(a2,Skel(om))); timed("leg IK OLD (1 fighter)",lambda:ik(a1,om)); print("max diff mm",float(np.abs(a1[10]["kp3d"]-a2[10]["kp3d"]).max()*1000),flush=True)
# refine of a long window with nothing but the subset
raw=pk(c,1); r=raw[10]; lk={int(f):i for i,f in enumerate(tr[10]["frames"])}; n=len(r["frames"])
kp=np.stack([tr[10]["kp"][lk[int(f)]] for f in r["frames"]]); full_fast()
for q in (1,5):
    rp={k:(np.concatenate([v]*q) if len(v)==n else v) for k,v in r.items()}
    _,dt=timed(f"refine subset-only N={n*q}",lambda:RF.refine(rp,np.concatenate([kp]*q),est,fps,lm,size=(1920,1080),log=False)); print("   ms per person-frame",round(dt/n/q*1000,2),flush=True)
