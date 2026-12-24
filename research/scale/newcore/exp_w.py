"""time against loss for different schedules; then loss weights judged by left-out detections"""
from tyson import *
dev,dt="cuda",torch.float32; D0,cam,g,mhr,H=load(); C=Camera(*cam,dev,dt); n=len(g); ShotFit(D0,C,60.,mhr,H,dev,dt).run(iters=1); sel=sys.argv[1]
def hold(kind,w,**kw):
    D=[dict(d,kp=d["kp"].copy()) for d in D0]; held=np.zeros((n,17),bool)
    if kind=="arms": held[:,[7,8,9,10]]=(np.arange(n)//10%3==0)[:,None]                    # both arms invisible for 10 frames out of 30
    elif kind=="frames": held[np.arange(n)%4!=0]=1
    elif kind=="wrist": held[:,[9,10]]=1
    for d in D: d["kp"][held]*=np.array([1,1,0.])
    s=ShotFit(D,C,60.,mhr,H,dev,dt,w=w).run(**kw); X=s.points(s.x,s.sc); kp=s.kp.new_tensor(np.stack([d["kp"] for d in D0],1)).flatten(0,1); e=((s.ray@(X[:,COCO]-s.Cc[:,None])[...,None])[...,0]).norm(dim=-1)*100
    ok=(kp[...,2]>.25)&torch.as_tensor(np.repeat(held,2,0),device=dev); u=[0,3,4,5,6,7,8,9,10,13,14,15,16]; z=e[:,u][ok[:,u]] if kind!="none" else e[:,u][kp[:,u,2]>.25]; return s,(float(z.median()),float(z.quantile(.9)) if len(z)<1.6e7 else 0)
if sel=="time":
    for kw in (dict(),dict(gnc=(1.,)),dict(gnc=(16.,1.)),dict(gnc=(16.,1.),tol=2e-3),dict(gnc=(16.,1.),tol=5e-3),dict(gnc=(16.,1.),tol=1e-4,iters=80)):
        s,z=hold("none",{},**kw); print(kw,f"{s.seconds:.2f}s steps {len(s.hist)} loss {s.hist[-1][3]:.0f} video cm {z[0]:.2f}/{z[1]:.2f}",flush=True)
else:
    for w in json_cfg if (json_cfg:=[{},dict(p3=.3),dict(p3=1.),dict(p3=.03),dict(acc=.3),dict(acc=3.),dict(awr=160.),dict(pv=.1),dict(pv=.005),dict(pose=.1),dict(pose=.005),dict(s2d=.03),dict(c3=30.),dict(p3=.3,pv=.1)]) else []:
        o=[]; 
        for k in ("arms","frames","wrist"): s,z=hold(k,w,gnc=(16.,1.),tol=2e-3); o.append(f"{k} {z[0]:.2f}/{z[1]:.1f}")
        print(w,"|".join(o),f"{s.seconds:.1f}s",flush=True)
