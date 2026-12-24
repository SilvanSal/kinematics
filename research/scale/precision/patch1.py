s=open("fit.py").read()
def rep(a,b):
    global s
    assert a in s,a; s=s.replace(a,b)
rep("s.valid=torch.ones(N)","s.valid=torch.ones(N)\n        X2=kc[:,BODY];s.obs2=T32(np.stack([W/2+F0[:,None]*X2[...,0]/X2[...,2],H/2+F0[:,None]*X2[...,1]/X2[...,2]],-1))")
rep('DEF=dict(','DEF=dict(sam2d=0.,awr=80.,')
rep("aS[21:]=80.","aS[21:]=w['awr']")
rep('            d=torch.einsum("nij,nkj->nki",p.Rw,(loc','            if w["sam2d"]:\n                u2,q2=p.proj(X[:,BODY]);e3=((u2-p.obs2)*(q2[...,2]/p.F).detach()[...,None]).pow(2).sum(-1)/.03**2;L["s2"]=w["sam2d"]*(gm(e3,9.)*p.valid[:,None]).sum()\n            d=torch.einsum("nij,nkj->nki",p.Rw,(loc')
open("fit.py","w").write(s)
s=open("fit_real.py").read()
rep("X=fit(P)","tag=sys.argv[2] if len(sys.argv)>2 else '';X=fit(P,w=json.loads(sys.argv[3]) if len(sys.argv)>3 else None)");rep("fit_{hold or 'full'}.pkl","fit_{hold or 'full'}{tag}.pkl")
open("fit_real.py","w").write(s)
s=open("view.py").read();rep('"/fit_full.pkl"','"/"+os.environ.get("FIT","fit_full.pkl")');open("view.py","w").write(s)
