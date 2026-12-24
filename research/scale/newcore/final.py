"""recommended settings on the real clip: time, left-out detections, the hard moment"""
import sys; sys.argv=["x","w"]
import io,contextlib
from hard_test import *
e=np.load(HERE+"/pose_err.npy"); PR_=(np.sqrt((e[0]**2+e[2]**2)/2+.03**2),(e[1]+e[3])/2); np.savez(HERE+"/prior.npz",size=PR_[0],mean=PR_[1],tilt=np.radians(4.))
W=dict(sam2d=2.,awr=250.,hip=0.,d2w=.2,p3=.3,pose=.3,rot=3.); zz=pickle.load(open(HERE+"/tyson_in.pkl","rb"))
D2=[init.from_sam(zz["raw"][t],zz["kp"][t],g,*cam[:3],cam[3],(1920,1080),HT[t],mhr,H,pitch=np.radians(4.)) for t in (10,9)]
for d in D2: d["prior"]=PR_
mk=lambda D:ShotFit(D,C,60.,mhr,H,dev,dt,w=W); mk(D2).run(iters=1); n=len(g)
s=mk(D2).run(); torch.cuda.synchronize(); X=s.points(s.x,s.sc).view(n,2,25,3); lo=X[:,:,15:21,1].amin(2); v=(X[1:,:,15:21]-X[:-1,:,15:21])[...,[0,2]].norm(dim=-1).view(-1,2,2,3).mean(3).amin(2)*60
print(f"REAL {s.seconds:.1f}s {len(s.hist)} steps, sole median cm {lo.median(0)[0].cpu().numpy()*100}, slower foot m/s {v.median(0)[0].cpu().numpy()}, max glove speed {((X[1:,:,23:]-X[:-1,:,23:]).norm(dim=-1)*60).max():.0f}, memory GB {torch.cuda.max_memory_allocated()/1e9:.1f}"); rep("hard moment, recommended, automatic",s)
for kind in ("frames","arms","wrist"):
    K=[dict(d,kp=d["kp"].copy()) for d in D2]; h=np.zeros((n,17),bool)
    if kind=="arms": h[:,[7,8,9,10]]=(np.arange(n)//10%3==0)[:,None]
    elif kind=="frames": h[np.arange(n)%4!=0]=1
    else: h[:,[9,10]]=1
    for d in K: d["kp"][h]*=np.array([1,1,0.])
    s=mk(K).run(); X=s.points(s.x,s.sc); kp=s.kp.new_tensor(np.stack([d["kp"] for d in D2],1)).flatten(0,1); er=((s._rays(kp[...,:2])@(X[:,COCO]-s.Cc[:,None])[...,None])[...,0]).norm(dim=-1)*100; ok=(kp[...,2]>.25)&torch.as_tensor(np.repeat(h,2,0),device=dev); u=[0,3,4,5,6,7,8,9,10,13,14,15,16]; q=er[:,u][ok[:,u]]; print(f"left out {kind}: median {q.median():.1f} p90 {q.quantile(.9):.1f} cm  ({s.seconds:.1f}s)",flush=True)
