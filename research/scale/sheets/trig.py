import numpy as np,json,sys
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
R="C:/Users/Admin/Documents/Programming/Movement_Analysis/"
def load(c,n):
    out=[]
    for r in("athlete","opponent"):
        z=np.load(R+f"out/{c}/skeleton_{r}.npz",allow_pickle=True)
        k=np.full((n,17,3),np.nan);k[z["frames"].astype(int)]=z["kp2d"];
        xy=k[...,:2].copy();xy[~(k[...,2]>.25)]=np.nan
        for j in range(17):
            for d in range(2):
                a=xy[:,j,d];ok=np.isfinite(a)
                if ok.sum()>5:
                    i=np.arange(n);b=np.interp(i,i[ok],a[ok])
                    # only fill gaps <= 12 frames
                    dist=np.min(np.abs(i[:,None]-i[ok][None]),1);b[dist>12]=np.nan;xy[:,j,d]=b
        out.append(xy)
    return out
def nansm(a,s):
    ok=np.isfinite(a);b=np.where(ok,a,0);w=gaussian_filter1d(ok.astype(float),s)
    r=gaussian_filter1d(b,s)/np.maximum(w,1e-6);r[~ok]=np.nan;return r
def cands(c,n,fps,near=1.0,smin=2.0,sig=1.0,sep=.12):
    X=load(c,n);res=[];sigs={}
    tor=[np.nanmedian(np.linalg.norm((x[:,5]+x[:,6])/2-(x[:,11]+x[:,12])/2,axis=1)) for x in X]
    for a,b,name in((0,1,"athlete"),(1,0,"opponent")):
        A,B=X[a],X[b];T=(tor[0]+tor[1])/2
        with np.errstate(all="ignore"):
            head=np.nanmean(B[:,0:5],1);sh=(B[:,5]+B[:,6])/2;hip=(B[:,11]+B[:,12])/2
        mids=(A[:,5]+A[:,6])/2
        for h,w,e in(("L",9,7),("R",10,8)):
            g=A[:,w]+.45*(A[:,w]-A[:,e])            # glove centre guess
            dh=np.linalg.norm(g-head,axis=1)/T
            u=np.clip(np.nansum((g-sh)*(hip-sh),1)/np.nansum((hip-sh)**2,1),0,1)[:,None]
            db=np.linalg.norm(g-(sh+u*(hip-sh)),axis=1)/T
            d=np.fmin(dh,db)
            rel=(g-mids)/T
            v=np.stack([np.gradient(nansm(rel[:,k],sig)) for k in(0,1)],1)*fps
            sp=np.linalg.norm(v,axis=1)
            sigs[name,h]=(sp,d)
            q=np.where(np.isfinite(sp),sp,0)
            pk,_=find_peaks(q,height=smin,distance=max(1,int(sep*fps)))
            for p in pk:
                w0=d[max(0,p-int(.05*fps)):p+int(.2*fps)+1]
                if np.isfinite(w0).any() and np.nanmin(w0)<near:
                    con=max(0,p-int(.05*fps))+int(np.nanargmin(w0))
                    res.append(dict(role=name,hand=h,peak=int(p),contact=con,speed=float(q[p]),dist=float(np.nanmin(w0)),head=bool(dh[con]<=db[con])))
    return sorted(res,key=lambda r:r["contact"]),sigs
def merge(c,win):   # union of windows in frames
    iv=sorted((x["contact"]-win[0],x["contact"]+win[1]) for x in c);o=[]
    for s,e in iv:
        if o and s<=o[-1][1]:o[-1][1]=max(o[-1][1],e)
        else:o.append([s,e])
    return o
if __name__=="__main__":
    lab=json.load(open(R+"data/labels/yt_0vnOfawuQF4_5-13.json"))["labels"]
    for c,n,fr in(("yt_0vnOfawuQF4_5-13",480,60.),("yt_isLkzN3d7rA",2448,60*4.134)):
        sg=1.0 if n==480 else 4
        for smin in(1.5,2.5,4,6):
          for near in(.6,.9,1.3):
            k,s=cands(c,n,fr,near,smin,sg)
            T=n/fr;iv=merge(k,(int(.25*fr),int(.25*fr)));cov=sum(min(e,n)-max(s_,0) for s_,e in iv)/n
            m=""
            if n==480:
                hit=[any(x["role"]==l["role"] and abs(x["contact"]-l["frame"])<=9 for x in k) for l in lab]
                anyw=[any(abs(x["contact"]-l["frame"])<=15 for x in k) for l in lab]
                m=f"labels same fighter+-150ms {sum(hit)}/6, any window +-250ms {sum(anyw)}/6"
            # dedupe moments within 150 ms regardless of hand
            ev=[];
            for x in k:
                if not ev or x["contact"]-ev[-1]>.15*fr:ev.append(x["contact"])
            print(c[:6],f"smin{smin} near{near}: {len(k)} cand, {len(ev)} moments in {T:.1f}s real = {len(ev)/T*60:.0f}/min, windows cover {cov:.0%}",m)
    k,s=cands("yt_0vnOfawuQF4_5-13",480,60.,.9,2.5)
    for x in k:print(x)
    for l in lab:
        print(l["label"],l["role"],l["frame"],{h:(round(float(np.nanmax(s[l["role"],h][0][l["frame"]-12:l["frame"]+6])),1),round(float(np.nanmin(s[l["role"],h][1][l["frame"]-6:l["frame"]+7])),2)) for h in "LR"})
