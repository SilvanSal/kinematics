from t1 import *
B=pickle.load(open("sam_b2.pkl","rb"));ra=raw();ix={t:{int(f):i for i,f in enumerate(ra[t]["frames"])} for t in(10,9)};KB={t:kpd(t) for t in(10,9)}
HT={10:1.816,9:1.88}
LB=[(5,7),(7,62),(6,8),(8,41),(9,11),(11,13),(10,12),(12,14)]
def rec(c,f,t):
    if c=="A": i=ix[t][f];r={k:ra[t][k][i] for k in("kp3d","cam_t","focal")}
    else: r=B["B",f,t]
    F=float(np.ravel(r["focal"])[0]);return np.asarray(r["kp3d"],float),np.asarray(r["cam_t"],float),F
def kab(X,Y):
    x=X-X.mean(0);y=Y-Y.mean(0);U,s,V=np.linalg.svd(y.T@x);d=np.diag([1,1,np.sign(np.linalg.det(U@V))]);return U@d@V
rows=[]
for (c,f,t) in B:
    if f not in ix[t]: continue
    Rm,Ft,C_=cam(f);k,b=KB[t][0].get(f),KB[t][1].get(f);u=19-t;bo=KB[u][1].get(f)
    ov=bo is not None and (np.minimum(b[2:],bo[2:])-np.maximum(b[:2],bo[:2])).min()>0
    W3={}
    for m in "AB":
        X,ct,F=rec(m,f,t);P=X+ct;uv=np.stack([W/2+F*P[:,0]/P[:,2],H/2+F*P[:,1]/P[:,2]],1)
        for n,G in ((m,np.eye(3)),(m+"r",rayrot(center(X,ct,F),F,Ft))):
            v=X@G.T@Rm;W3[n]=v-v[[9,10]].mean(0)
        W3[m+"uv"]=uv;W3[m+"z"]=np.linalg.norm(ct+X[[9,10]].mean(0));W3[m+"cam"]=P
    # floor reference distance from YOLO ankles
    d0=np.nan
    if k is not None and k[[15,16],2].min()>.5 and k[[15,16],1].max()<1060: d0=np.linalg.norm(cast(k[[15,16],:2],f,.09).mean(0)+[0,.8,0]-C)
    a,bb=W3["Ar"],W3["B"];R_=kab(a[:21],bb[:21]);res=np.linalg.norm(a@R_.T-bb,axis=1)   # pose only (turn removed)
    turn=np.degrees(np.arccos(np.clip((np.trace(kab(W3["A"][:21],bb[:21]))-1)/2,-1,1)));turn2=np.degrees(np.arccos(np.clip((np.trace(R_)-1)/2,-1,1)))
    vw=Rm[2]
    def el(X): return np.array([np.degrees(np.arcsin(np.clip((X[j]-X[i])@vw/np.linalg.norm(X[j]-X[i]),-1,1))) for i,j in LB])
    def ang(X):
        o=[]
        for p,q,s in((5,7,62),(6,8,41),(9,11,13),(10,12,14)):
            x,y=X[p]-X[q],X[s]-X[q];o.append(np.degrees(np.arccos(x@y/np.linalg.norm(x)/np.linalg.norm(y))))
        return np.array(o)
    hv=vw*[1,0,1];hv/=np.linalg.norm(hv);sd=np.cross([0,1,0],hv)
    lean=lambda X:(lambda n:np.degrees([np.arctan2(n@hv,n[1]),np.arctan2(n@sd,n[1])]))(X[69])
    use=[0,3,4,5,6,7,8,9,10,13,14,15,16];ppm=Ft/40.8
    ev={m:np.nanmedian(np.where(k[use,2]>.5,np.linalg.norm(W3[m+"uv"][COCO][use]-k[use,:2],axis=1),np.nan))/ppm*100 if k is not None and (k[use,2]>.5).any() else np.nan for m in "AB"}
    sh={n:100*abs(W3[n][SO[0],1].min()-W3[n][SO[1],1].min()) for n in("A","Ar","B")}
    rows.append(dict(f=f,t=t,ov=ov,zoom=Ft>18000,Az=W3["Az"],Bz=W3["Bz"],d0=d0,F=Ft,turn=turn,turn2=turn2,pose=np.median(res[:21])*1e3,wr=np.mean(res[[41,62]])*1e3,joint=np.abs(ang(a)-ang(bb)).mean(),tow=np.abs(el(a)-el(bb)).mean(),towA=np.abs(el(W3["A"])-el(bb)).mean(),lean=np.abs(lean(W3["A"])-lean(bb)),evA=ev["A"],evB=ev["B"],shA=sh["A"],shAr=sh["Ar"],shB=sh["B"],off=abs(center(rec("A",f,t)[0],rec("A",f,t)[1],2202.9)[0]-960),
        W3={n:W3[n] for n in("A","Ar","B")},uv={m:W3[m+"uv"] for m in "AB"}))
md=lambda s,k:np.nanmedian([r[k] for r in s])
G={"all":rows,"wide":[r for r in rows if not r["zoom"]],"zoomed":[r for r in rows if r["zoom"]],"boxes overlap":[r for r in rows if r["ov"]],"apart":[r for r in rows if not r["ov"]],"zoomed+overlap":[r for r in rows if r["ov"] and r["zoom"]],"zoomed+apart":[r for r in rows if not r["ov"] and r["zoom"]],"wide+overlap":[r for r in rows if r["ov"] and not r["zoom"]]}
for n,s in G.items():
    if not s: continue
    s0=[r for r in s if np.isfinite(r["d0"])];kA=[r["Az"]/r["d0"] for r in s0];eB=[r["Bz"]-r["d0"] for r in s0]
    ln=np.median([r["lean"] for r in s],0)
    print(f"{n:15s} n={len(s):3d} F {md(s,'F'):.0f} | dist A {md(s,'Az'):.1f} B {md(s,'Bz'):.1f} canvas {md(s0,'d0') if s0 else np.nan:.1f} m, B-canvas med {np.median(eB) if s0 else np.nan:+.1f} |.| {np.median(np.abs(eB)) if s0 else np.nan:.1f} | body turn A->B {md(s,'turn'):.1f} deg (after ray fix {md(s,'turn2'):.1f}) lean change depth {ln[0]:.1f} side {ln[1]:.1f} | pose only: {md(s,'pose'):.0f} mm wrist {md(s,'wr'):.0f} mm, joint angles {md(s,'joint'):.1f}, toward/away {md(s,'tow'):.1f} (no ray fix {md(s,'towA'):.1f}) deg | video A {md(s,'evA'):.1f} B {md(s,'evB'):.1f} cm | sole height diff A {md(s,'shA'):.1f} A+ray {md(s,'shAr'):.1f} B {md(s,'shB'):.1f} cm")
# slide: same placement (own pelvis pixel ray, lowest sole on the canvas); and SAM's own distance
for t in(10,9):
    for m in("A","Ar","B"):
        s=sorted([r for r in rows if r["t"]==t],key=lambda r:r["f"]);Q={}
        for r in s:
            X=r["W3"][m];Rm,Ft,_=cam(r["f"]);p=r["uv"][m[0]][[9,10]].mean(0);y=-X[15:21,1].min();c=cast(p,r["f"],y);Y=X+c;Q[r["f"]]=np.array([Y[SO[0]].mean(0),Y[SO[1]].mean(0)]),r["zoom"],r["ov"]
        for z in(0,1):
            v=[np.linalg.norm((Q[f+2][0]-Q[f][0])[:,[0,2]],axis=1).min()*30 for f in Q if f+2 in Q and Q[f][1]==z]
            vx=[np.abs((Q[f+2][0]-Q[f][0])[:,0]).min()*30 for f in Q if f+2 in Q and Q[f][1]==z]
            print("  slide",t,m,"zoomed" if z else "wide","slower foot %.2f m/s (sideways only %.2f) n=%d"%(np.median(v),np.median(vx),len(v)))
print("position: own distance x known height vs canvas")
KH={10:1.070,9:1.114};D0={(r["f"],r["t"]):r for r in rows}
for z in(0,1):
    e=np.array([r["Bz"]*KH[r["t"]]-r["d0"] for r in rows if np.isfinite(r["d0"]) and r["zoom"]==z]);print(" zoomed" if z else " wide","B*k - canvas: med %+.2f m, spread (MAD) %.2f m"%(np.median(e),1.48*np.median(np.abs(e-np.median(e)))))
    g=[(D0[f,10],D0[f,9]) for (f,t) in D0 if t==10 and (f,9) in D0 and D0[f,10]["zoom"]==z and np.isfinite(D0[f,10]["d0"]+D0[f,9]["d0"])]
    if g:
        tr_=np.array([a["d0"]-b["d0"] for a,b in g])
        for m in "AB": q=np.array([a[m+"z"]*KH[10]-b[m+"z"]*KH[9] for a,b in g]);print("   depth gap between fighters",m,"med|err| %.2f m corr %.2f"%(np.median(np.abs(q-tr_)),np.corrcoef(q,tr_)[0,1]))
