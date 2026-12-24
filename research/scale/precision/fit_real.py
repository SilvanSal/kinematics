from fit import *
torch.set_num_threads(int(os.environ.get("NT","12")));h=Head();ra=raw();rf=refined();P=[];hold=len(sys.argv)>1 and sys.argv[1]
for t,ht in((10,1.816),(9,1.88)):
    r=ra[t];ix=[i for i,f in enumerate(r["frames"]) if int(f) in TH and int(f)>=62];r={k:np.asarray(v)[ix] for k,v in r.items()};fr=[int(f) for f in r["frames"]]
    o=obs_for(t,fr);p=Person(h,r,fr,o,ht,cam);p.t=t;p.obsall=o.copy();P.append(p);print(t,len(fr),"height scale k %.3f"%p.k)
    if hold=="wrist": p.obs[:,[9,10],2]=0
    if hold=="frames": p.obs[torch.arange(len(fr))%4!=0,:,2]=0
    if hold=="elbow": p.obs[:,[7,8],2]=0
    with torch.no_grad(): metrics(p.fwd()[1].numpy(),p,f"{t} start (SAM placed)",p.obsall)
tag=sys.argv[2] if len(sys.argv)>2 else '';X=fit(P,w=json.loads(sys.argv[3]) if len(sys.argv)>3 else None)
for p,x in zip(P,X):
    cm=metrics(x,p,f"{p.t} joint fit",p.obsall)
    if hold=="wrist": print("   LEFT-OUT wrists cm med %.1f p90 %.1f"%(np.nanmedian(cm[:,[9,10]]),np.nanpercentile(cm[:,[9,10]],90)))
    if hold=="elbow": print("   LEFT-OUT elbows cm med %.1f p90 %.1f"%(np.nanmedian(cm[:,[7,8]]),np.nanpercentile(cm[:,[7,8]],90)))
    if hold=="frames":
        m=np.arange(len(p.fr))%4!=0;u=[0,3,4,5,6,7,8,13,14,15,16];print("   LEFT-OUT frames (3 of 4) cm med %.1f p90 %.1f, wrists %.1f p90 %.1f"%(np.nanmedian(cm[m][:,u]),np.nanpercentile(cm[m][:,u],90),np.nanmedian(cm[m][:,[9,10]]),np.nanpercentile(cm[m][:,[9,10]],90)))
print("overlap share, max cm",overlap(X[0],P[0].fr,X[1],P[1].fr)[:2])
pickle.dump([dict(t=p.t,fr=p.fr,X=x,dr=p.dr.detach().numpy(),dp=p.dp.detach().numpy(),T=p.T.detach().numpy(),ds=p.ds.detach().numpy(),R0=p.R0.numpy(),pose0=p.pose0.numpy(),hand=p.hand.numpy(),sc0=p.sc0.numpy(),shp=p.shp.numpy(),k=p.k) for p,x in zip(P,X)],open(f"fit_{hold or 'full'}{tag}.pkl","wb"))
