from floor import *
import warnings;warnings.filterwarnings("ignore")
SO={0:[15,16,17],1:[18,19,20]}
def feet_gt(t,Xw):   # Xw: {f:(70,3)} world-oriented body; returns {f:(L,R)} ankles from canvas contact
    K,_=kpd(t);A={}
    for f in Xw:
        if f not in K or K[f][[15,16],2].min()<.6 or K[f][[15,16],1].max()>1060: continue
        X=Xw[f];A[f]=np.array([cast(K[f][15+j,:2],f,float(np.clip(X[13+j,1]-X[SO[j],1].min(),.05,.2))) for j in (0,1)])
    out={}
    for f in A:
        n=[g for g in range(f-4,f+5) if g in A]
        if len(n)<7: continue
        P=np.array([A[g] for g in n]);tt=(np.array(n)-f)/60.
        vx=[np.polyfit(tt,P[:,i,0],1)[0] for i in(0,1)];vz=[np.polyfit(tt,P[:,i,2],1)[0] for i in(0,1)]
        if max(map(abs,vx))<.5 and max(map(abs,vz))<1.5: out[f]=np.median(P,0)
    return out
def world(r,i,f,mode):
    Rm,F,c=cam(f);X=r["kp3d"][i];F0=float(np.ravel(r["focal"][i])[0])
    G=np.eye(3) if mode=="naive" else rayrot(center(X,r["cam_t"][i],F0),F0,F);return X@G.T@Rm
def report(t,r,modes=("naive","rayfix")):
    fr={int(f):i for i,f in enumerate(r["frames"]) if int(f) in TH};res={}
    GT=feet_gt(t,{f:world(r,i,f,"rayfix") for f,i in fr.items()})
    for m in modes:
        e=[]
        for f,(L,Q) in GT.items():
            v=world(r,fr[f],f,m);d=v[14]-v[13];hd=cam(f)[0][2]*[1,0,1];hd/=np.linalg.norm(hd);sd=np.cross([0,1,0],hd);g=Q-L
            pel=v[[9,10]].mean(0);nk=v[69]-pel
            e.append([d@sd,g@sd,d@hd,g@hd,d[1],g[1],np.degrees(np.arctan2(nk@hd,nk[1])),np.degrees(np.arctan2(nk@sd,nk[1]))])
        e=np.array(e);q=lambda a:(1e3*np.median(np.abs(a)),1e3*np.median(a))
        print("  fighter %d %-7s n=%d | sideways med|e| %.0f bias %.0f | DEPTH med|e| %.0f bias %.0f, corr %.2f slope %.2f (true sd %.0f) | height med|e| %.0f bias %.0f | trunk lean depth %.1f side %.1f deg"%(t,m,len(e),*q(e[:,0]-e[:,1]),*q(e[:,2]-e[:,3]),np.corrcoef(e[:,2],e[:,3])[0,1],np.polyfit(e[:,3],e[:,2],1)[0],1e3*e[:,3].std(),*q(e[:,4]-e[:,5]),np.median(e[:,6]),np.median(e[:,7])))
        res[m]=e
    return res
if __name__=="__main__":
    ra=raw()
    for t in (10,9): report(t,ra[t])
    a=[]
    for t in(10,9):
        for i,f in enumerate(ra[t]["frames"]):
            if int(f) in TH:
                G=rayrot(center(ra[t]["kp3d"][i],ra[t]["cam_t"][i],2202.9),2202.9,cam(int(f))[1]);a.append(np.degrees(np.arccos((np.trace(G)-1)/2)))
    print("body turned wrongly by the assumed lens: median %.1f p90 %.1f max %.1f deg"%(np.median(a),np.percentile(a,90),max(a)))
