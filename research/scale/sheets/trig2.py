import numpy as np,json,warnings;warnings.filterwarnings("ignore")
from scipy.signal import find_peaks
from trig import load,nansm,R
def run(c,n,fps,app,near,sg):
    X=load(c,n)
    T=np.mean([np.nanmedian(np.linalg.norm((x[:,5]+x[:,6])/2-(x[:,11]+x[:,12])/2,axis=1)) for x in X]);out=[]
    for a,b,name in((0,1,"athlete"),(1,0,"opponent")):
        A,B=X[a],X[b];head=np.nanmean(B[:,:5],1);sh=(B[:,5]+B[:,6])/2;hip=(B[:,11]+B[:,12])/2
        for h,w,e,s in(("L",9,7,5),("R",10,8,6)):
            g=A[:,w]+.45*(A[:,w]-A[:,e]);u=np.clip(np.nansum((g-sh)*(hip-sh),1)/np.nansum((hip-sh)**2,1),0,1)[:,None]
            d=np.fmin(np.linalg.norm(g-head,axis=1),np.linalg.norm(g-(sh+u*(hip-sh)),axis=1))/T
            ext=np.linalg.norm(g-A[:,s],axis=1)/T
            d,ext=nansm(d,sg),nansm(ext,sg);k=int(.2*fps)
            gain=np.array([np.nanmax(d[max(0,i-k):i+1])-d[i] if np.isfinite(d[i]) else 0 for i in range(n)])
            eg=np.array([ext[i]-np.nanmin(ext[max(0,i-k):i+1]) if np.isfinite(ext[i]) else 0 for i in range(n)])
            score=np.minimum(gain,eg*1.5);score[~(d<near)]=0;score=np.nan_to_num(score)
            pk,_=find_peaks(score,height=app,distance=int(.15*fps))
            out+=[(int(p),name,h,float(score[p])) for p in pk]
    return sorted(out)
if __name__=="__main__":
    lab=json.load(open(R+"data/labels/yt_0vnOfawuQF4_5-13.json"))["labels"]
    for c,n,fr,sg in(("yt_0vnOfawuQF4_5-13",480,60.,1),("yt_isLkzN3d7rA",2448,248.,4)):
        for app in(.15,.3,.45,.6,.8):
            k=run(c,n,fr,app,1.0,sg);w=int(.25*fr)
            m=np.zeros(n,bool)
            for p,*_ in k:m[max(0,p-w):p+w]=1
            t="";
            if n==480:
                hit=[any(r==l["role"] and abs(p-l["frame"])<=9 for p,r,_,_ in k) for l in lab]
                ch=np.mean([any(r==ro and abs(p-f)<=9 for p,r,_,_ in k) for ro in("athlete","opponent") for f in range(150,460)])
                t=f"labels hit {sum(hit)}/6 (random moment+fighter would hit {ch:.0%}) {hit}"
            print(c[:6],f"thr {app}: {len(k)} candidates in {n/fr:.1f}s real = {len(k)/(n/fr)*60:.0f}/min; +-0.25s windows keep {m.mean():.0%}",t)
    print(run("yt_0vnOfawuQF4_5-13",480,60.,.45,1.0,1))
