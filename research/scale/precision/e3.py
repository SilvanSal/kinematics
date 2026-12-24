from core import *
tr=tracks();ra=raw();rf=refined();cm=dict(np.load(D+"camera.npz"));rg=json.load(open(D+"ring.json"))
print({t:len(v["frames"]) for t,v in tr.items()}, "frames cam",min(TH),max(TH))
f=100;print("focal new",[round(cam(f)[1]) for f in (90,210,330,420,470)],"dist",np.linalg.norm(C),C)
def kpd(t):
    d={}
    for u in ((10,) if t==10 else (9,48)):
        if u in tr:
            for f,k in zip(tr[u]["frames"],tr[u]["kp"]): d[int(f)]=k
    return d
for t,nm in ((10,"athlete"),(9,"opponent")):
    K=kpd(t);out={}
    sk=np.load(D+f"skeleton_{nm}.npz",allow_pickle=True)
    for name,src in (("raw SAM",ra[t]),("refine",rf[t])):
        X=(src["kp3d_cam"] if "kp3d_cam" in src else src["kp3d"]+src["cam_t"][:,None])[:,COCO];F=np.ravel(src["focal"])[:,None]
        uv=np.stack([W/2+F*X[...,0]/X[...,2],H/2+F*X[...,1]/X[...,2]],-1);out[name]=(src["frames"],uv)
    # final: ring-world -> old camera
    from ma import ring as RG,camcomp
    M,o=RG.world_matrix(rg,cm);X=sk["xyz"][:,COCO];fr=sk["frames"].astype(int);u=[]
    for i,f in enumerate(fr):
        q=((X[i]-o)@M)*camcomp.TO_UP;q=q/np.array([1,1,rg["focal_scale"]*0+1]);q=q@cm["R"][f];FF=rg["focal"]*cm["zoom"][f];u.append(np.stack([W/2+FF*q[:,0]/q[:,2],H/2+FF*q[:,1]/q[:,2]],1))
    out["final"]=(fr,np.array(u))
    for name,(fr,uv) in out.items():
        e=np.array([np.where(K[int(f)][:,2]>.5,np.linalg.norm(uv[i]-K[int(f)][:,:2],axis=1),np.nan) for i,f in enumerate(fr) if int(f) in K])
        print(nm,name,"median px %.1f p90 %.0f |"%(np.nanmedian(e),np.nanpercentile(e,90))," ".join(f"{c}{v:.0f}" for c,v in zip(CN,np.nanmedian(e,0))))
d=np.load(S+"/../astra/yt_0vnOfawuQF4_5-13_diff.npy");print("dup frames share",(d<np.median(d)*.2).mean(),d[100:130].round(2))
