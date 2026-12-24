from common import *
from ma import refine as RF, landmarks as LM, occlusion as OC
import cv2
est=load(); p=Patch(est)
lt=LM.load(); lm=np.array([lt[k]["vertex"] for k in lt])
raw=pk("ty",1); tr=pickle.load(open(R+r"\out\yt_0vnOfawuQF4_5-13\cache_tracks.pkl","rb")); print({t:len(tr[t]["frames"]) for t in (10,9) if t in tr})
t=10; r=raw[t]; lk={int(f):i for i,f in enumerate(tr[t]["frames"])}
kp=np.stack([tr[t]["kp"][lk[int(f)]] if int(f) in lk else np.zeros((17,3)) for f in r["frames"]])
sub={k:(v[:230] if len(v)==len(r["frames"]) else v) for k,v in r.items()}
def go(corr=None,iters=150,n=230,s=sub,k=kp,**kw):
    p.off() if corr is None else p.on(corr)
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); t0=time.perf_counter()
    o=RF.refine(s,k[:n],est,60.0,lm,size=(1920,1080),iters=iters,log=False,**kw); torch.cuda.synchronize()
    return o,time.perf_counter()-t0,torch.cuda.max_memory_allocated()/1e9,o["refine_log"]["history"][-1][1]
d=lambda a,b:np.linalg.norm((a["kp3d"]+a["cam_t"][:,None])-(b["kp3d"]+b["cam_t"][:,None]),axis=-1)*1000
o,to,mo,lo=go(); print(f"OLD 230 frames 150 it: {to:.1f}s peak {mo:.2f}GB loss {lo:.4f}",flush=True)
print("raw->refined shift mm median",np.median(d(o,sub)),flush=True)

for name,kw in [("fast 150",dict(corr=True)),("fast nocorr 150",dict(corr=False)),("fast 75",dict(corr=True,iters=75)),("fast 40 lr.06",dict(corr=True,iters=40,lr=0.06)),("fast 300",dict(corr=True,iters=300))]:
    a,ta,ma_,la=go(**kw); e=d(o,a); print(f"{name}: {ta:.1f}s peak {ma_:.2f}GB loss {la:.4f} | vs OLD mm mean {e.mean():.2f} p95 {np.percentile(e,95):.2f} max {e.max():.1f}",flush=True)
# frame-rate/time per iteration for long windows
n=len(r["frames"])
rep={k:(np.concatenate([v]*5) if len(v)==n else v) for k,v in r.items()}; kr=np.concatenate([kp]*5)
a,ta,ma_,la=go(corr=True,iters=150,n=5*n,s=rep,k=kr); print(f"fast whole clip x5 N={5*n}: {ta:.1f}s peak {ma_:.2f}GB = {ta/5/n*1000:.2f} ms/person-frame (old {to/230*1000:.1f})")
