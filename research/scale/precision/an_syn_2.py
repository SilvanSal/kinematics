from floor import *
TR={d["t"]:{f:d["X"][i] for i,f in enumerate(d["fr"])} for d in pickle.load(open("truth2.pkl","rb"))}
KH={10:1.070,9:1.114};GR={"pelvis":[9,10],"head":[0,3,4],"shoulder":[5,6],"elbow":[7,8],"wrist":[62,41],"fist":[51,30],"knee":[11,12],"foot":[15,17,18,20]}
SY=pickle.load(open("synth2.pkl","rb"))
TOUCH={f:(np.minimum(SY[f]["box",10][2:],SY[f]["box",9][2:])-np.maximum(SY[f]["box",10][:2],SY[f]["box",9][:2])).min()>0 for f in SY}
def err(P,rel=True):
    """P {(f,t):(70,3) world}: -> dict group->(n, side/up cm, depth cm, total) pelvis-relative if rel"""
    K=sorted(P);E={g:[] for g in GR}
    for f,t in K:
        a,b=P[f,t],TR[t][f];d=(a-a[[9,10]].mean(0))-(b-b[[9,10]].mean(0)) if rel else a-b
        c=d@cam(f)[0].T*100
        for g,j in GR.items(): E[g].append(np.stack([np.linalg.norm(c[j][:,:2],axis=1),np.abs(c[j][:,2]),np.linalg.norm(c[j],axis=1)],1).mean(0))
    return {g:np.array(v) for g,v in E.items()},K
def show(n,P,rel=True,sel=None):
    E,K=err(P,rel);m=np.array([sel is None or sel(f,t) for f,t in K])
    if not m.any(): return
    al=np.mean([E[g][m,2].mean() for g in GR if g!="pelvis" or not rel])
    print(f"{n:34s} n={m.sum():3d} all {al:4.1f} | "+" ".join(f"{g} {E[g][m,0].mean():.1f}/{E[g][m,1].mean():.1f}" for g in GR)+"  (side+up / depth, cm, mean)",flush=True)
def samworld(S_,c,fix):
    o={}
    for (a,f,t),r in S_.items():
        if a!=c: continue
        F=float(np.ravel(r["focal"])[0]);Rm,Ft,_=cam(f);G=rayrot(center(r["kp3d"],r["cam_t"],F),F,Ft) if fix else np.eye(3);o[f,t]=r["kp3d"]@G.T@Rm*KH[t]
    return o
if __name__=="__main__":
    S_={}
    for i in(1,2,3):
        if os.path.exists(f"sam2_syn{i}.pkl"): S_.update(pickle.load(open(f"sam2_syn{i}.pkl","rb")))
    C_={"A assumed lens":("A",0),"A + turn corrected":("A",1),"B true lens":("B",0),"D true lens + outline":("D",0)}
    for sn,sel in (("ALL",None),("wide",lambda f,t:cam(f)[1]<18000),("zoomed",lambda f,t:cam(f)[1]>=18000),("touching",lambda f,t:TOUCH[f]),("apart",lambda f,t:not TOUCH[f]),("clinch 160-173",lambda f,t:160<=f<174)):
        print("--",sn)
        for n,(c,x) in C_.items(): 
            P=samworld(S_,c,x)
            if P: show(n,P,sel=sel)
    P=samworld(S_,"E",0);
    if P: print("-- wrong person's outline, clinch");show("E",P)
    for c in "AB":  # distance
        z=[];hd=[]
        for (a,f,t),r in S_.items():
            if a==c: z.append(np.linalg.norm(r["cam_t"]+r["kp3d"][[9,10]].mean(0))*KH[t]-np.linalg.norm(TR[t][f][[9,10]].mean(0)-C))
        print(c,"distance error med %.2f m, |err-med| %.2f"%(np.median(z),np.median(np.abs(z-np.median(z)))))
    # 2D detectors
    Y=pickle.load(open("yolo_syn2.pkl","rb"))
    for z in (640,1280,1920,"crop"):
        e=[]
        for f in Y:
            for t in(10,9):
                kk=Y[f][z][1] if z!="crop" else Y[f]["crop",t][1];uv=project(TR[t][f][COCO],f)
                if len(kk)==0: e.append(np.full(17,np.nan));continue
                q=kk[np.argmin([np.median(np.linalg.norm(k[:,:2]-uv,axis=1)) for k in kk])];d=np.linalg.norm(q[:,:2]-uv,axis=1)/(cam(f)[1]/40.8)*100;d[q[:,2]<.5]=np.nan;e.append(d)
        e=np.array(e);print("YOLO",z,"2D err cm:"," ".join(f"{c} {np.nanmedian(e[:,j]):.1f}" for c,j in dict(head=[0,3,4],sho=[5,6],elb=[7,8],wri=[9,10],hip=[11,12],kne=[13,14],ank=[15,16]).items()),"wrist p90 %.1f seen %.0f%%"%(np.nanpercentile(e[:,[9,10]],90),100*np.isfinite(e[:,[9,10]]).mean()))
    for c in "ABD":
        e=[np.linalg.norm(np.stack([W/2+F*q[:,0]/q[:,2],H/2+F*q[:,1]/q[:,2]],1)-project(TR[t][f],f),axis=1)/(cam(f)[1]/40.8)*100 for (a,f,t),r in S_.items() if a==c for F,q in [(float(np.ravel(r["focal"])[0]),r["kp3d"]+r["cam_t"])]]
        if e: e=np.array(e);print("SAM",c,"2D err cm:"," ".join(f"{g} {np.median(e[:,j]):.1f}" for g,j in GR.items()),"wrist p90 %.1f"%np.percentile(e[:,[41,62]],90))
