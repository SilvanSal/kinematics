src=open("exp_syn.py").read().split("cfgs=json.loads")[0]
import sys; sys.argv=["x","[0]"]; exec(src)
for a in (0,1):
    rr=(Ro.from_matrix(D0[a]["R0"])*Ro.from_matrix(Rt[:,a]).inv()).magnitude()*57.3; rp=D0[a]["pose0"]-Pt[:,a]
    print("fighter",a,"root rot diff deg median/p90/max",np.percentile(rr,[50,90,100]).round(1),"pose |diff| rad p50/p90/p99/max",np.percentile(abs(rp),[50,90,99,100]).round(3),"valid",D0[a]["valid"].mean() if "valid" in D0[a] else None)
    m=abs(rp).max(0); print(" worst params",np.argsort(-m)[:8],m[np.argsort(-m)[:8]].round(2))
for tau in (0,31,97,200):
    ra,kp,pack=make(tau); X=ring_rel(ra,pack); q=lambda v:v-v[:,:,[9,10]].mean(2,keepdims=True); e=np.linalg.norm(q(X)-q(Xt),axis=-1)*1000
    print("tau",tau,"mean per fighter",e[:,:,:21].mean((0,2)).round(1),"median",np.median(e[:,:,:21],(0,2)).round(1),"valid-only", [e[np.roll(np.asarray(D0[a]["valid"]).astype(bool),-tau),a,:21].mean().round(1) for a in (0,1)])
