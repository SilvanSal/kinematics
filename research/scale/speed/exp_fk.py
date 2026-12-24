import sys,time,pickle,numpy as np,torch,warnings
warnings.filterwarnings("ignore"); sys.dont_write_bytecode=True
R=r"C:\Users\Admin\Documents\Programming\Movement_Analysis"; sys.path.insert(0,R)
from ma import pose3d_sam as P
from fastmhr import FastKP
t=time.time(); est=P.load(); print("load",round(time.time()-t,1)); torch.cuda.synchronize(); print("mem model",torch.cuda.memory_allocated()/1e9)
h=est.model.head_pose
KM=h.keypoint_mapping
print("mapping nnz first70",int((KM[:70].abs()>0).sum()),"vertices used",int((KM[:70,:18439].abs()>0).any(0).sum()),"total",KM.shape)
r=pickle.load(open(R+r"\out\yt_0vnOfawuQF4_5-13\cache_sam_raw_10_9+948.pkl","rb"))[10]
T=lambda a:torch.as_tensor(np.asarray(a),dtype=torch.float32,device="cuda")
def bench(f,n=5):
    f();torch.cuda.synchronize();t=time.perf_counter()
    for _ in range(n): f()
    torch.cuda.synchronize(); return (time.perf_counter()-t)/n*1000
for N in (16,230):
    g,b,hd=T(r["global_rot"][:N]),T(r["body_pose"][:N]),T(r["hand_pose"][:N])
    sh=T(np.median(r["shape"],0)); sc=T(np.median(r["scale"],0))[None].repeat(N,1); z=torch.zeros(N,3,device="cuda"); ex=torch.zeros(N,72,device="cuda"); shN=sh[None].repeat(N,1)
    fk=FastKP(h,sh); fk0=FastKP(h,sh,correctives=False)
    if N==16: print("subset verts",len(fk.vi),"influences",len(fk.sv),"hidden",fk.hid)
    def old(pc=False): return h.mhr_forward(z,g,b_,hd,sc,shN,ex,return_keypoints=True,do_pcblend=pc)[1][:,:70]
    def ob():
        global b_; b_=b.clone().requires_grad_(True); old().pow(2).sum().backward(); return b_.grad
    def new(f): 
        b2=b.clone().requires_grad_(True); f(g,b2,hd,sc)[0].pow(2).sum().backward(); return b2.grad
    b_=b
    with torch.no_grad():
        a=old(False);a2=old(True);k=fk(g,b,hd,sc)[0];k0=fk0(g,b,hd,sc)[0]
        print(N,"do_pcblend False vs True max diff mm",float((a-a2).abs().max()*1000)," fast vs old mm",float((a-k).norm(dim=-1).max()*1000)," no-correctives mean/max mm",float((a-k0).norm(dim=-1).mean()*1000),float((a-k0).norm(dim=-1).max()*1000))
    go,gn=ob(),new(fk); print("grad rel err",float((go-gn).norm()/go.norm()))
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); base=torch.cuda.memory_allocated()
    to=bench(ob); mo=torch.cuda.max_memory_allocated()-base; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    tn=bench(lambda:new(fk)); mn=torch.cuda.max_memory_allocated()-base; t0=bench(lambda:new(fk0))
    print(f"N={N} fwd+bwd ms: old {to:.1f}  fast {tn:.1f}  fast-nocorr {t0:.1f}  speedup {to/tn:.1f}x  peak mem GB old {mo/1e9:.2f} fast {mn/1e9:.2f}",flush=True)
