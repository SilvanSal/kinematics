import numpy as np
rng=np.random.default_rng(1)
D,T=0.6,0.15
def mj(t,T,t0):
    s=np.clip((t-t0)/T,0,1); return 10*s**3-15*s**4+6*s**5
tv=D/T*1.875; ta=D/T**2*5.774
Tg=np.arange(0.08,0.30,0.004); t0g=np.arange(-0.05,0.05,0.004)
def fit(t,x):
    G=mj(t[None,None,:],Tg[:,None,None],t0g[None,:,None])           # (nT,nt0,n)
    Gc=G-G.mean(-1,keepdims=True); xc=x-x.mean()
    Dg=(Gc*xc).sum(-1)/np.maximum((Gc*Gc).sum(-1),1e-12)
    r=((Gc*Dg[...,None]-xc)**2).sum(-1)
    i,j=np.unravel_index(r.argmin(),r.shape); d,TT=Dg[i,j],Tg[i]
    return d/TT*1.875, d/TT**2*5.774
print(f"truth: peak speed {tv:.1f} m/s, peak accel {ta:.0f} m/s^2")
p=lambda a,r:f"{np.mean(a)/r*100:4.0f}% ±{np.std(a)/r*100:3.0f}%"
for fps in (30,60,240):
  for noise in (0.01,0.025):
    rs,ra,fs,fa=[],[],[],[]
    for _ in range(200):
        dt=1/fps; t=np.arange(-0.1,0.35,dt)+rng.uniform(0,dt)
        x=D*mj(t,T,0)+rng.normal(0,noise,t.size)
        v=np.gradient(x,dt); a=np.gradient(v,dt); rs.append(v.max()); ra.append(a.max())
        s,acc=fit(t,x); fs.append(s); fa.append(acc)
    print(f"{fps:3d} fps, noise {noise*100:.1f}cm | NAIVE speed {p(rs,tv)} accel {p(ra,ta)} | MODEL-FIT speed {p(fs,tv)} accel {p(fa,ta)}")
