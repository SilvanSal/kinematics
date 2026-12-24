import sys,numpy as np,cv2,time
S=sys.argv[1];sys.path.insert(0,S);sys.path.insert(0,".")
import place as pl
from cmp import M,o,rg,cam,new,old,D
from ma import camcomp
def oldcast(uv,f):
    F=rg["focal"]*cam["zoom"][f];d=((np.r_[(np.asarray(uv,float)-[960,540]),F]@cam["R"][f].T)*camcomp.TO_UP)@M.T
    return (o+d*(-o[1]/d[1]))[[0,2]]
L=dict(right_far_L=(1664,925),right_far_R=(1716,925),right_near_L=(1697,1033),right_near_R=(1751,1034),left_far_L=(255,926),left_far_R=(311,926))
print("white painted bars (should be mirror images: x=+-a, z=+-b)  new | present")
for k,v in L.items(): print("  %-13s"%k,pl.cast(v,90,0.).round(2),oldcast(v,90).round(2))
for nm in("tyson","mcneeley"):
    s=pl.sk[nm];from ma.pose3d_sam import K
    p=s["xyz"][:,[K["l_ankle"],K["r_ankle"]]][...,[0,2]];mx=np.abs(p).max((1,2));A=pl.R[nm]
    print(nm,"present: ankle >3.05*1.034 in %.0f%%, max %.2f m"%((mx>3.155).mean()*100,mx.max()))
    mid=p.mean(1);fr=np.asarray(s["frames"]).astype(int);d={int(r[0]):r[5:7] for r in A if np.isfinite(r[5])}
    q=np.array([mid[i]-d[f] for i,f in enumerate(fr) if f in d]);print("   present - new, median abs x/z (m)",np.median(np.abs(q),0).round(2),"max",np.abs(q).max(0).round(2))
a={int(r[0]):r[5:7] for r in pl.R["tyson"] if np.isfinite(r[5])};b={int(r[0]):r[5:7] for r in pl.R["mcneeley"] if np.isfinite(r[5])}
for f in (90,120,150,210,300):
    if f in a and f in b:
        i=[np.where(np.asarray(pl.sk[n]["frames"]).astype(int)==f)[0] for n in("tyson","mcneeley")]
        old_=[pl.sk[n]["xyz"][j[0]][[K["l_ankle"],K["r_ankle"]]].mean(0)[[0,2]] for n,j in zip(("tyson","mcneeley"),i) if len(j)]
        print(f,"distance between fighters new %.2f m"%np.linalg.norm(a[f]-b[f]),"present %.2f m"%np.linalg.norm(old_[0]-old_[1]) if len(old_)==2 else "")
v=cv2.VideoCapture(D+"video.mp4");t=time.time();n=0
while v.read()[0]: n+=1
print("decode ms/frame 1080p",(time.time()-t)/n*1000)
