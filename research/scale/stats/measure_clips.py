"""Read-only: how much of each analysis signal survives with 2D points only, and with fewer frames?"""
import numpy as np, sys, json
from scipy.signal import find_peaks, savgol_filter
root=sys.argv[1]
def corr(a,b):
    m=np.isfinite(a)&np.isfinite(b); return np.corrcoef(a[m],b[m])[0,1], m.sum()
def rank(a): return np.argsort(np.argsort(a)).astype(float)
for c,slow in [("yt_0vnOfawuQF4_5-13",1.0),("yt_isLkzN3d7rA",4.13)]:
    S={r:np.load(f"{root}/out/{c}/skeleton_{r}.npz",allow_pickle=True) for r in ("athlete","opponent")}
    fa,fb=S["athlete"]["frames"],S["opponent"]["frames"]
    com=np.intersect1d(fa,fb); ia=np.searchsorted(fa,com); ib=np.searchsorted(fb,com)
    A,B=S["athlete"]["kp2d"][ia],S["opponent"]["kp2d"][ib]
    ra,rb=S["athlete"]["xyz"][ia][:,9:11].mean(1),S["opponent"]["xyz"][ib][:,9:11].mean(1)
    d3=np.linalg.norm((ra-rb)[:,[0,2]],axis=1)
    def torso(k): 
        return np.linalg.norm(k[:,[5,6],:2].mean(1)-k[:,[11,12],:2].mean(1),axis=1)
    ta,tb=torso(A),torso(B); sc=(np.median(ta)+np.median(tb))/2
    ok=(A[:,[5,6,11,12],2].min(1)>.3)&(B[:,[5,6,11,12],2].min(1)>.3)
    ha,hb=A[:,[11,12],:2].mean(1),B[:,[11,12],:2].mean(1)
    zoom=np.convolve((ta+tb)/2,np.ones(31)/31,mode="same")
    d2=np.linalg.norm(ha-hb,axis=1)/np.maximum(zoom,1); d2[~ok]=np.nan; d3n=d3.copy()
    m=np.isfinite(d2); m[:16]=m[-16:]=False
    r=np.corrcoef(d2[m],d3n[m])[0,1]; rs=np.corrcoef(rank(d2[m]),rank(d3n[m]))[0,1]
    print(f"\n{c}: common frames {len(com)}, usable {m.sum()}; torso {sc:.0f} px -> ~{50/sc:.2f} cm/px (torso taken as 50 cm)")
    print(f"  fighter distance 2D (torso units) vs final 3D floor distance: r={r:.2f}, rank r={rs:.2f}; 3D dist median {np.median(d3):.2f} m, p10-90 {np.percentile(d3,[10,90]).round(2)}")
    # 3-class range agreement (terciles of each)
    q=lambda x: np.digitize(x,np.percentile(x,[33.3,66.7]))
    print(f"  near/mid/far thirds agree in {np.mean(q(d2[m])==q(d3n[m])):.0%} of frames (chance 33%)")
    # subsampling the distance and reach signals (video stored at 60 fps; slow-motion clip: divide by factor)
    fps=60*slow
    for name,x in [("3D distance (m)",d3)]:
        x=savgol_filter(x,31,2); t=np.arange(len(x))
        for f in (30,10,5,2,1):
            st=max(1,int(round(fps/f))); 
            if st*4>len(x): continue
            y=np.interp(t,t[::st],x[::st]); print(f"  {name} rebuilt from {f} fps (real time): rms error {np.sqrt(np.mean((x-y)**2))*100:.1f} cm")
    # reach peaks: how many 60fps peaks survive at lower rates, averaged over phases
    COCO={"l":(5,7,9),"r":(6,8,10)}
    tot={}
    for role in S:
        kp=S[role]["kp2d"].astype(float)
        for sd in "lr":
            s,e,w=COCO[sd]; L=np.linalg.norm(kp[:,e,:2]-kp[:,s,:2],axis=1)+np.linalg.norm(kp[:,w,:2]-kp[:,e,:2],axis=1)
            good=kp[:,w,2]>.3
            if good.sum()<10: continue
            reach=np.linalg.norm(kp[:,w,:2]-kp[:,s,:2],axis=1)/np.percentile(L[good],90)
            reach=np.interp(np.arange(len(reach)),np.where(good)[0],reach[good]); reach=savgol_filter(reach,5,2)
            pk,_=find_peaks(reach,prominence=.3,distance=int(.15*fps))
            tot.setdefault("ref",0); tot["ref"]+=len(pk)
            for f in (30,15,10,5):
                st=max(1,int(round(fps/f))); hit=0; n=0
                for ph in range(0,st,max(1,st//4)):
                    r2=reach[ph::st]; p2,_=find_peaks(r2,prominence=.3); p2=p2*st+ph
                    hit+=sum(np.any(np.abs(p2-p)<=max(st,.1*fps)) for p in pk); n+=len(pk)
                a,b=tot.get(f,(0,0)); tot[f]=(a+hit,b+n)
    print("  arm-extension peaks at full rate:",tot["ref"],"| still found at",{k:f"{v[0]/max(v[1],1):.0%}" for k,v in tot.items() if k!="ref"})
