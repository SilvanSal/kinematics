from tyson import *
import solve,fit
dev,dt="cuda",torch.float32; D,cam,g,mhr,H=load(); s=ShotFit(D,Camera(*cam,dev,dt),60.,mhr,H,dev,dt); s.run(iters=2,gnc=(1.,)); S=torch.cuda.synchronize; pc=time.perf_counter
def tm(n,f,k=8):
    f(); S(); t=pc()
    for _ in range(k): f()
    S(); print(f"{n:34s} {(pc()-t)/k*1000:7.1f} ms",flush=True)
x,sc=s.x,s.sc; X,J,Js=s.points(x,sc,True); mp=s.b.params(s.R0,s.pose0,s.hand,s.b.sc0[s.fid])
tm("body params (hands, euler)",lambda:s.b.params(s.R0,s.pose0,s.hand,s.b.sc0[s.fid])); tm("body points",lambda:s.b.points(mp,s.fid)); tm("body points + jacobian",lambda:s.b.points(mp,s.fid,True)); tm("points() all with jacobian",lambda:s.points(x,sc,True))
tm("terms loss only",lambda:s.terms(X,x,sc,False)); tm("terms full",lambda:s.terms(X,x,sc,True)); tm("system",lambda:s.system(x,sc)); L,p_,B,M,Ms=s.system(x,sc); tm("arrow solve",lambda:arrow(*B,1e-3,M,Ms)); tm("arrow solve + covariance",lambda:arrow(*B,1e-3,M,Ms,True))
a,b,o=solve.supers(*B[:3]); a=a+torch.eye(a.shape[1],device=dev)*a.diagonal(dim1=1,dim2=2).amax(); r=torch.randn(len(a),a.shape[1],57,device=dev); tm("  cyclic reduction alone",lambda:solve.bcr(a,b,r))
print(torch.cuda.get_device_properties(0).name)
