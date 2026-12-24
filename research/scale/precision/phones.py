"""reference accuracy with n phones around a 4 m area, 4.5 m away, 60/s: detector error, hidden points, sync error, wrist speed"""
import numpy as np
from scipy.optimize import least_squares
rng=np.random.default_rng(0)
def cams(n,span): 
    a=np.radians(np.linspace(0,span,n,endpoint=span<360));return [np.array([4.5*np.sin(x),1.3,4.5*np.cos(x)]) for x in a]
def ray(c,X): d=X-c;return d/np.linalg.norm(d)
def run(n,span,sig,sync,calib,v,occ=.25,N=1500):
    C=cams(n,span);E=[]
    for _ in range(N):
        X=np.r_[rng.uniform(-1,1),rng.uniform(.8,1.7),rng.uniform(-1,1)];V=rng.normal(size=3);V*=v/np.linalg.norm(V);R=[]
        for c in C:
            if rng.random()<occ: continue
            Y=X+V*rng.normal(0,sync);d=ray(c,Y);u=np.cross(d,[0,1,0]);u/=np.linalg.norm(u);w=np.cross(u,d);s=sig if rng.random()>.07 else .10
            R.append((c+rng.normal(0,calib,3),(Y+u*rng.normal(0,s)+w*rng.normal(0,s))))
        if len(R)<2: E.append(np.nan);continue
        D=[ray(c,Y) for c,Y in R]
        f=lambda P:np.concatenate([np.cross(P-c,d) for (c,_),d in zip(R,D)])
        E.append(np.linalg.norm(least_squares(f,[0,1.2,0],loss="soft_l1",f_scale=.03).x-X)*100)
    E=np.array(E);return np.nanmedian(E),np.nanpercentile(E,90),np.isfinite(E).mean()
for n,s in((2,90),(3,180),(4,360)):
    for nm,sy in(("clap sync 1 ms",.001),("whole-frame sync 5 ms",.005)):
        print(n,"phones",nm,"slow part med %.1f p90 %.1f cm | fist at 8 m/s med %.1f p90 %.1f cm | seen by 2+ %.0f%%"%(*run(n,s,.015,sy,.005,.5)[:2],*run(n,s,.02,sy,.005,8)[:2],100*run(n,s,.02,sy,.005,8,N=600)[2]))
