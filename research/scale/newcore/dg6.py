from syn_test import *
dv,f64="cuda",torch.float32; W=dict(sam2d=2.,awr=250.,hip=0.,d2w=.2,p3=.05); ad=pickle.load(open(HERE+"/adam_syn.pkl","rb")); D=data("B"); oi=np.where(ob)[0]
CC=Camera(*cam,dv,f64); s=ShotFit(D,CC,60.,mhr,H,dv,f64,w=W); pc=s.b.pcol.cpu().numpy(); idx=np.arange(len(g)); x=np.zeros((len(g),2,s.p1),np.float32)
for a,t in enumerate(T):
    r=ad[t]; L=lambda v:np.stack([np.interp(idx,oi,q) for q in v.T],1)
    print(t,"start equal? R0",abs(r["R0"]-D[a]["R0"][oi]).max().round(4),"pose",abs(r["pose0"]-D[a]["pose0"][oi]).max().round(4),"k",r["k"],float(s.b.k[a]),"scale0",abs(r["sc0"][0]-D[a]["scale"]).max().round(4),"shape",abs(r["shp"]-D[a]["shape"]).max().round(5),"dT0 cm",np.abs((r["T0"]-D[a]["T0"][oi])).mean(0).round(3)*100)
    np_=set(range(133))-set(pc.tolist()); print("   adam moved pose parameters outside my 76:",sorted((int(i),round(float(abs(r["dp"][:,i]).max()),3)) for i in np_ if abs(r["dp"][:,i]).max()>.01)[:40])
    x[:,a,:3]=L(r["dr"]); x[:,a,3:s.nd]=L(r["dp"][:,pc]); x[:,a,-3:]=L(r["T"])
def rep(n,s): R_=s.points(s.x,s.sc).view(len(g),2,25,3).transpose(0,1).cpu().numpy(); show(n,R_); show("   in ring",R_,False); q=s.x.view(len(g),2,-1)[oi]; print("    |rot| rad",q[...,:3].abs().mean().item(),"|pose| rms",q[...,3:s.nd].pow(2).mean().sqrt().item(),"scale",s.sc.abs().max().item(),{k:round(float(v),0) for k,v in s.terms(s.points(s.x,s.sc),s.x,s.sc,False)[1].items()})
rep("start",s); s.x=torch.as_tensor(x.reshape(-1,s.p1),device=dv,dtype=f64); s.sc=torch.as_tensor(np.stack([ad[t]["ds"][0] for t in T]),device=dv,dtype=f64); rep("Adam solution in new core",s)
for n in (1,2,4,30): s.run(iters=n if n<30 else 40,gnc=(1.,),tol=1e-4); rep(f"LM from there, +{n} steps",s)
s=ShotFit(D,CC,60.,mhr,H,dv,f64,w=W).run(gnc=(16.,1.),tol=1e-4); rep("LM from SAM",s)
