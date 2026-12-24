from tyson import *
dev=sys.argv[1]; dt=torch.float32
D,cam,g,mhr,H=load(); t=time.perf_counter(); s=ShotFit(D,Camera(*cam,dev,dt),60.,mhr,H,dev,dt); print("setup",round(time.perf_counter()-t,1),"T",s.T)
s.run(log=True); print("seconds",round(s.seconds,2),s.parts)
r=s.result(); print("sigma cm (right, down, depth) median: wrists",(r["sigma"][:,:,21:23].flatten(0,2).median(0).values*100).cpu().numpy().round(1),"ankles",(r["sigma"][:,:,13:15].flatten(0,2).median(0).values*100).cpu().numpy().round(1))
torch.save({k:v.cpu() for k,v in r.items()},HERE+f"/res_{dev}.pt")
