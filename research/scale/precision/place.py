import sys,pickle,cv2,numpy as np
S=sys.argv[1];sys.path.insert(0,S);sys.path.insert(0,".")
from solve import *
from cmp import CK,D
import matplotlib;matplotlib.use("Agg");import matplotlib.pyplot as plt
from scipy.ndimage import median_filter
z=pickle.load(open(S+"/ptz.pkl","rb"));TH=z["th"];b=pickle.load(open(S+"/ba.pkl","rb"));q,F=b["q"],b["F"];c,ro=q[:3],q[3]
import os;FL=float(os.environ.get("FL","0"))
KT={f:q[8+3*i:11+3*i] for i,f in enumerate(F)}
def cam(f):
    d=np.array([np.interp(f,F,[KT[g][j]-TH[g][j] for g in F]) for j in range(3)]);return TH[f]+d
def cast(uv,f,y):
    th=cam(f);y=y+FL;d=np.r_[(np.asarray(uv,float)-[W/2,Hh/2])/np.exp(th[2]),1]@rot(th[0],th[1],ro);return (c+d*(y-c[1])/d[1])[[0,2]]
def castx(u,f,zz): # x at given depth
    th=cam(f);return None
tr=pickle.load(open(D+"cache_tracks.pkl","rb"))
sk=dict(tyson=np.load(D+"skeleton_athlete.npz",allow_pickle=True),mcneeley=np.load(D+"skeleton_opponent.npz",allow_pickle=True))
R={}
for nm,ids in (("tyson",(10,)),("mcneeley",(9,48))):
    A=[]
    for t in ids:
        for f,k,bb in zip(tr[t]["frames"],tr[t]["kp"],tr[t]["boxes"]):
            f=int(f)
            if f<60 or f not in TH: continue
            g=[i for i in (15,16) if k[i][2]>.5 and k[i][1]<1070]
            an=np.array([cast(k[i][:2],f,.09) for i in g]) if len(g)==2 else np.full((2,2),np.nan)
            hip=(k[11]+k[12])/2;pe=cast(hip[:2],f,.90) if min(k[11][2],k[12][2])>.5 else np.full(2,np.nan)
            bo=cast([(bb[0]+bb[2])/2,bb[3]],f,0.) if bb[3]<1070 else np.full(2,np.nan)
            A.append(np.r_[f,an.ravel(),an.mean(0),pe,bo])
    A=np.array(sorted(A,key=lambda r:r[0]));R[nm]=A
    an,pe,bo=A[:,5:7],A[:,7:9],A[:,9:11];stand=A[:,0]<370 if nm=="mcneeley" else A[:,0]>0
    o=np.isfinite(an[:,0])
    print(nm,"frames",len(A),"both ankles seen %.0f%%"%(o.mean()*100),"box bottom inside picture %.0f%%"%(np.isfinite(bo[:,0]).mean()*100))
    feet=np.abs(A[:,1:5]);print("  ankle outside ropes (3.05 m) %.1f%%, outermost %.2f m"%((np.nanmax(feet[o],1)>3.05).mean()*100,np.nanmax(feet)))
    for l,v in (("pelvis@.90m",pe),("box bottom",bo)):
        d=(v-an)[stand];print("  %s minus ankle midpoint: bias x/z %s m, spread(MAD*1.48) x/z %s m"%(l,np.nanmedian(d,0).round(2),(1.48*np.nanmedian(np.abs(d-np.nanmedian(d,0)),0)).round(2)))
    s=np.array([v for v in an if np.isfinite(v[0])])
    if len(s)>9: print("  frame jitter of ankle midpoint (2nd diff median) x/z cm",(np.nanmedian(np.abs(s[2:]-2*s[1:-1]+s[:-2]),0)*100).round(1))
kn=sk["tyson"].files;print(kn[:12])
pickle.dump(R,open(S+"/pos.pkl","wb"))
fig,ax=plt.subplots(1,2,figsize=(11,5.4))
for a,t in zip(ax,("present pipeline (skeleton files)","new: PTZ camera from ropes, ankles on the canvas")):
    for s,l in ((3.05,"-"),(3.66,":")): a.plot([-s,s,s,-s,-s],[-s,-s,s,s,-s],l,c="k")
    a.set_aspect("equal");a.set_xlim(-4.6,4.6);a.set_ylim(4.6,-5);a.set_title(t,fontsize=10);a.set_xlabel("x (m)");a.set_ylabel("z (m, camera side positive)")
for nm,col in (("tyson","C3"),("mcneeley","C2")):
    A=R[nm];m_=np.isfinite(A[:,5]);ax[1].plot(median_filter(A[m_,5],9),median_filter(A[m_,6],9),".",ms=3,c=col,label=nm)
    k=sk[nm][ [x for x in kn if x in("xyz","kp3d")][0] ] if any(x in kn for x in("xyz","kp3d")) else None
    if k is not None:
        from ma.pose3d_sam import K
        p=k[:,[K["l_ankle"],K["r_ankle"]]].mean(1);ax[0].plot(p[:,0],p[:,2],".",ms=3,c=col,label=nm)
ax[1].legend();plt.tight_layout();plt.savefig(S+"/topview.png",dpi=110)
