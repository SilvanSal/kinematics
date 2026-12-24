"""real clip: timing on the GPU and left-out 2D tests (same tests and same loss weights as the 'precision' agent's Adam fit)"""
from tyson import *
dev,dt="cuda",torch.float32; D0,cam,g,mhr,H=load(); C=Camera(*cam,dev,dt); use=[0,3,4,5,6,7,8,13,14,15,16]
s=ShotFit(D0,C,60.,mhr,H,dev,dt); s.run(iters=1)                                   # warm up
for name in ("none","wrist","elbow","frames"):
    D=[dict(d,kp=d["kp"].copy()) for d in D0]; n=len(g); held=np.zeros((n,17),bool)
    if name=="wrist": held[:,[9,10]]=1
    if name=="elbow": held[:,[7,8]]=1
    if name=="frames": held[np.arange(n)%4!=0]=1
    for d in D: d["kp"][held]*=np.array([1,1,0.])
    s=ShotFit(D,C,60.,mhr,H,dev,dt); s.run(log=name=="none"); r=s.result(); X=r["X"]
    print(f"== {name}: {s.seconds:.2f} s, {len(s.hist)} steps, loss {s.hist[-1][3]:.0f}, {s.parts}",flush=True)
    for a in (0,1):
        kp=torch.as_tensor(D0[a]["kp"],device=dev,dtype=dt); ray=s.ray.view(n,2,17,2,3)[:,a]; e=((ray@(X[a][:,COCO]-s.cam.C[:,None])[...,None])[...,0]).norm(dim=-1)*100; ok=kp[...,2]>.25
        q=lambda m:(lambda z:f"med {z.median():.1f} p90 {z.quantile(.9):.1f}")(e[m&ok])
        m=torch.zeros_like(ok); m[:,use]=True; h=torch.as_tensor(held,device=dev); ac=((X[a][2:]-2*X[a][1:-1]+X[a][:-2])*3600).norm(dim=-1)[:,21:23].median()
        lo=X[a][:,15:21,1].amin(1); v=(X[a][1:,15:21]-X[a][:-1,15:21])[...,[0,2]].norm(dim=-1).view(-1,2,3).mean(2).amin(1)*60
        print(f"   fighter {a}: video cm {q(m&~h if name!='none' else m)} | left out {q(h&m) if name=='frames' else q(h) if name!='none' else '-'} | sole med {lo.median()*100:.1f} cm, slower foot {v.median():.2f} m/s, wrist acc {ac:.0f}",flush=True)
        if name in("wrist","elbow"):                                                 # are the error bars honest?
            j=[COCO[q_] for q_ in ((9,10) if name=="wrist" else (7,8))]; sg=r["sigma"][a][:,j][...,:2]; res=((ray[:,(9,10) if name=="wrist" else (7,8)]@(X[a][:,j]-s.cam.C[:,None])[...,None])[...,0]); z=(res/sg)[ok[:,(9,10) if name=="wrist" else (7,8)]]
            print(f"     predicted sigma sideways {sg.median()*100:.1f} cm; error/sigma: 68% point {z.abs().flatten().quantile(.68):.2f} (1.0 = honest)",flush=True)
    if name=="none": torch.save(dict(x=s.x.cpu(),sc=s.sc.cpu(),X=X.cpu(),sigma=r["sigma"].cpu(),grid=g),HERE+"/truth.pt"); print("peak GB",torch.cuda.max_memory_allocated()/1e9)
