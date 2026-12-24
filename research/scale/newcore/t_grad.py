from tyson import *
D,cam,g,mhr,H=load(200,240); f64=torch.float64
for d in D: d['prior']=(np.linspace(.03,.3,76),np.linspace(-.1,.1,76))
s=ShotFit(D,Camera(*cam,"cpu",f64),60.,mhr,H,"cpu",f64); print(s.b.info,"p",s.p,"border",s.nb); torch.manual_seed(0); s.gnc=1.
x=s.x+.02*torch.randn_like(s.x); sc=.05*torch.randn_like(s.sc); s.w["sam2d"]=2.; L,pa,B,M,Ms=s.system(x,sc); print({k:round(float(v),2) for k,v in pa.items()})
F=lambda x,sc:s.terms(s.points(x,sc),x,sc,False)
for nm in list(pa)+["total"]:
    v=torch.randn_like(x); u=torch.randn_like(sc); e=1e-6; q=lambda z:(z[0] if nm=="total" else float(z[1][nm])); fd=(q(F(x+e*v,sc+e*u))-q(F(x-e*v,sc-e*u)))/(2*e)
    w=dict(s.w); 
    s2=s
    if nm!="total":
        z={k:0. for k in ("speed","p3","acc","floor","still","rope","pen","pose","pv","scale")}
        if nm in z: z[nm]=w[nm]
        z["rot"]=w["rot"] if nm=="pose" else 0.
        keep=s.w,s.w2; z["sam2d"]=2. if nm=="s2" else 0.; s.w={**w,**z}; s.w2=s.w2 if nm=="d2" else s.w2*0
    _,_,B,_,_=s.system(x,sc); an=2*float((B[5]*v.view(s.T,-1)).sum()+(B[6]*u.flatten()).sum())
    if nm!="total": s.w,s.w2=keep
    print(f"{nm:6s} fd {fd:14.5f} analytic {an:14.5f}")
