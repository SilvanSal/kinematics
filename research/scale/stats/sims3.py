"""Which ring-position accuracy does each analysis need? Synthetic 3-min rounds, two fighters, 5 samples/s, area inside ropes 6.1 m."""
import numpy as np
from scipy.ndimage import gaussian_filter1d as g
rng=np.random.default_rng(3); H=3.05; fs=5; n=180*fs
def path(sd,tau): 
    x=g(rng.standard_normal((n+400,2)),tau*fs,axis=0)[200:-200]; return x/x.std(0)*sd
def rnd():
    c=path(1.35,3.0); a=path(1,1.5)[:,0]*1.0; r=np.clip(1.15+.45*path(1,1.0)[:,0],.45,2.6)
    u=np.c_[np.cos(a),np.sin(a)]*r[:,None]/2; return np.clip(c+u,-H+.2,H-.2),np.clip(c-u,-H+.2,H-.2)
def zone(p): e=H-np.abs(p); return np.where((e<1.2).all(1),2,np.where(e.min(1)<.8,1,0))   # corner / ropes / open
def rngc(d): return np.digitize(d,[.8,1.3])                                                   # inside / mid / outside
R=[rnd() for _ in range(60)]
true_ropes=np.mean([np.mean(zone(A)>0) for A,B in R]); print(f"true share at ropes/corner {true_ropes:.0%}")
print("err(m) | zone wrong | ropes share off | range class wrong | distance walked | who advances (sign of 1-s closing move) wrong")
for s in (.05,.1,.2,.3,.5):
    z=[];b=[];rc=[];w=[];adv=[]
    for A,B in R:
        # smooth error (drifts over ~2 s, as camera/ring fits do) + 1/4 of it as frame noise, own error per fighter + shared part
        sh=path(s*.7,2); ea,eb=(sh+path(s*.7,2)+rng.standard_normal((n,2))*s/4 for _ in range(2)); A2,B2=A+ea,B+eb
        z.append(np.mean(zone(A)!=zone(A2))); b.append(np.mean(zone(A2)>0)-np.mean(zone(A)>0))
        d,d2=np.linalg.norm(A-B,axis=1),np.linalg.norm(A2-B2,axis=1); rc.append(np.mean(rngc(d)!=rngc(d2)))
        L=lambda p:np.linalg.norm(np.diff(p,axis=0),axis=1).sum(); w.append(L(A2)/L(A)-1)
        def ad(P,Q): u=(Q-P)[:-fs]; u=u/np.linalg.norm(u,axis=1,keepdims=True); return ((P[fs:]-P[:-fs])*u).sum(1)
        t,m=ad(A,B),ad(A2,B2); k=np.abs(t)>.25; adv.append(np.mean(np.sign(t[k])!=np.sign(m[k])))
    print(f" {s:.2f} | {np.mean(z):4.0%} | {np.mean(b)*100:+.1f} pp | {np.mean(rc):4.0%} | {np.mean(w):+.0%} | {np.mean(adv):4.0%}")
