# toy with known truth: does "force point must stay inside the feet" beat plain smoothing for the camera-depth of the body?
import numpy as np, scipy.sparse as sp
from scipy.sparse.linalg import spsolve
fs=30.;n=600;w2=9.81
D2=sp.diags([1,-2,1],[0,1,2],shape=(n-2,n))*fs**2; D3=sp.diags([-1,3,-3,1],[0,1,2,3],shape=(n-3,n))*fs**3
M=(sp.eye(n).tocsr()[1:-1]-D2/w2)
def truth(rng,half):
    w=np.sqrt(w2);x=v=0.;X=[];tg=0;ctr=0.;C=[];sub=8
    for i in range(n*sub):
        if i%(sub*12)==0: tg=rng.uniform(-.6*half,.6*half)
        if i%(sub*15)==0: ctr=x+v/w+rng.uniform(-.08,.08)
        c=ctr if i<sub else C[-1]+(ctr-C[-1])*min(1,6/(fs*sub))  # feet travel with steps
        C.append(c); p=np.clip(c+tg+2.2*(x+v/w-c-tg),c-half,c+half); v+=w2*(x-p)/(fs*sub); x+=v/(fs*sub); X.append(x)
    return np.array(X)[::sub],np.array(C)[::sub]
def smooth(o,l): return spsolve((sp.eye(n)+l*D3.T@D3).tocsc(),o)
def phys(o,s,C,half,l,feet_s):
    c=smooth(o,l)
    for _ in range(60):
        p=M@c; q=np.clip(p,C[1:-1]-half,C[1:-1]+half); a=(np.abs(p-q)>1e-6).astype(float)/feet_s**2*s**2
        c2=spsolve((sp.eye(n)+l*D3.T@D3+M.T@sp.diags(a)@M).tocsc(),o+M.T@(a*q)); 
        if abs(c2-c).max()<1e-5: break
        c=.5*c+.5*c2
    return c
def corr(rng,s,tau):
    e=np.zeros(n);a=np.exp(-1/(tau*fs))
    for i in range(1,n): e[i]=a*e[i-1]+np.sqrt(1-a*a)*rng.normal()
    return e*s
Ls=10.**np.arange(-9,-2,.5)
for half in (.12,.30):
  for s,tau,fe in ((.05,.03,.03),(.05,.3,.03),(.15,.3,.03),(.15,.3,.10),(.15,1.5,.03)):
    R=[]
    for seed in range(3):
        rng=np.random.default_rng(seed); x,C=truth(rng,half); o=x+corr(rng,s,tau); Co=C+corr(rng,fe,1.)
        rm=lambda c:np.sqrt(np.mean((c-x)**2))*100
        a=min(rm(smooth(o,l)) for l in Ls); b=min(rm(phys(o,s*m,Co,half,l,.03)) for l in Ls[2::3] for m in (1,4,16)); f=rm(Co); R.append((rm(o),a,b,f))
    R=[r for r in R if r[3]<100]; print(len(R),f'support +-{half*100:.0f} cm, depth noise {s*100:.0f} cm lasting {tau}s, feet known to {fe*100:.0f} cm: raw %.1f | best smoothing %.1f | + force point in feet %.1f | just "body above the feet" %.1f cm'%tuple(np.mean(R,0)))
