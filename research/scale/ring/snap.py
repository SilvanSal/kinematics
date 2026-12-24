"""Automatic drift removal: predicted ropes -> bright/dark ridge search across each rope -> refit pan,tilt,zoom. Corner clicks are NOT used (only for scoring)."""
import sys,pickle,cv2,time,numpy as np
S=sys.argv[1];sys.path.insert(0,S);sys.argv=[sys.argv[0],S]
from solve import *
from cmp import CK,D
z=pickle.load(open(S+"/ptz.pkl","rb"));m,TH,c,roll=z["m"],z["th"],z["c"],z["roll"];h=m["h"]
tr=pickle.load(open(D+"cache_tracks.pkl","rb"));bx={}
for t in tr.values():
    for f,b in zip(t["frames"],t["boxes"]): bx.setdefault(int(f),[]).append(b)
E=[(-1,-1),(1,-1),(1,1),(-1,1)]
def pj(X,th): return proj(X,c,np.exp(th[2]),(th[0],th[1],roll))
def snap(im,f,th,wins=(30,12,8)):
    g=cv2.GaussianBlur(im,(0,0),2).astype(np.float32);n=0
    for win in wins:
        XS,UV,N=[],[],[]
        for hh in h:
            for i in (0,1,3,2):
                a,b=E[i],E[(i+1)%4]
                X=np.linspace([a[0]*H,hh,a[1]*H],[b[0]*H,hh,b[1]*H],160);p=pj(X,th)
                d=np.gradient(p,axis=0);d/=np.linalg.norm(d,axis=1,keepdims=True)+1e-9;nn=np.c_[-d[:,1],d[:,0]]
                ok=(p[:,0]>45)&(p[:,0]<W-45)&(p[:,1]>45)&(p[:,1]<Hh-45)
                for q in bx.get(f,[]): ok&=~((p[:,0]>q[0]-15)&(p[:,0]<q[2]+15)&(p[:,1]>q[1]-10)&(p[:,1]<q[3]+10))
                X,p,nn=X[ok],p[ok],nn[ok]
                if len(X)<8: continue
                k=np.arange(-win,win+1);half=10
                kk=np.arange(-win-half,win+half+1);q=p[:,None]+nn[:,None]*kk[None,:,None]
                v=cv2.remap(g,q[...,0].astype(np.float32),q[...,1].astype(np.float32),cv2.INTER_LINEAR)
                dif=np.minimum(np.abs(v[:,half:-half]-v[:,:-2*half]),np.abs(v[:,half:-half]-v[:,2*half:])).sum(2) # ridge = differs from both sides
                sgn=((v[:,half:-half]-v[:,:-2*half])*(v[:,half:-half]-v[:,2*half:])).sum(2)>0
                r=np.where(sgn,dif,0);prof=np.median(r,0) if len(r)>8 else r.mean(0)
                s=int(np.argmax(prof))
                if prof[s]<25: continue
                # per point refine within 5 px of the rope's common offset
                lo=max(0,s-5);j=lo+np.argmax(r[:,lo:s+6],1);good=r[np.arange(len(r)),j]>25
                if good.sum()<8: continue
                w=slice(None,None,max(1,good.sum()//25))
                XS.append(X[good][w]);UV.append((p+nn*k[j][:,None])[good][w]);N.append(nn[good][w])
        if len(XS)<3: break
        X,uv,nn=map(np.concatenate,(XS,UV,N));n=len(XS)
        s=least_squares(lambda q:((pj(X,q)-uv)*nn).sum(1),th,x_scale=[1e-3,1e-3,1e-2],loss="soft_l1",f_scale=2);th=s.x
    return th,n
if __name__=="__main__":
    v=cv2.VideoCapture(D+"video.mp4");OUT={};tt=0
    for f in range(60,480,1):
        if f not in TH: continue
        if f%3 and f not in CK: continue
        v.set(1,f);ok,im=v.read();t0=time.time();OUT[f]=snap(im,f,TH[f]);tt+=time.time()-t0
        if f in CK:
            P=CK[f];uv=np.array(list(P.values()),float);X=world(list(P),h);a=pj(X,TH[f])-uv;b=pj(X,OUT[f][0])-uv
            print(f,"ropes used",OUT[f][1],"corner err px (median): KLT only %.0f -> with rope snap %.0f"%(np.median(np.linalg.norm(a,axis=1)),np.median(np.linalg.norm(b,axis=1))),b.round(0).tolist())
    print("snap ms/frame",round(tt/len(OUT)*1000,1),"frames",len(OUT),"sides found median",np.median([o[1] for o in OUT.values()]))
    fs=sorted(OUT);A=np.array([OUT[f][0] for f in fs]);B=np.array([TH[f] for f in fs]);q=A-B
    print("snap minus KLT: tilt px-equivalent",(q[::12,1]*np.exp(A[::12,2])).round(0).tolist(),"zoom %",(q[::12,2]*100).round(2).tolist())
    pickle.dump({f:OUT[f][0] for f in fs},open(S+"/snap.pkl","wb"))
