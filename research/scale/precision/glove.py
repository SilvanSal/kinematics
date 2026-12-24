"""independent check: red glove pixels (never used by any fit) near the predicted fists"""
from view import *
from floor import kpd
S_=raw();K={t:kpd(t)[0] for t in(10,9)}
v=cv2.VideoCapture(D+"video.mp4");f=-1;R_={};lab=[264,284,296,373,402];prev={}
res=[]
while True:
    ok,im=v.read();f+=1
    if not ok:break
    if f<62 or f%2 or f not in TH: continue
    hsv=cv2.cvtColor(im,cv2.COLOR_BGR2HSV);m=(((hsv[...,0]<8)|(hsv[...,0]>170))&(hsv[...,1]>110)&(hsv[...,2]>50)).astype(np.uint8)
    ppm=cam(f)[1]/40.8;r=max(3,int(ppm*.035));m=cv2.morphologyEx(m,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,2*r+1)))
    if m.sum()<50: continue
    dt=cv2.distanceTransform(1-m,cv2.DIST_L2,5)
    for t in(10,9):
        U={}
        i=np.where(S_[t]["frames"]==f)[0]
        if len(i):
            X=S_[t]["kp3d"][i[0]]+S_[t]["cam_t"][i[0]];U["SAM"]=np.stack([960+2202.9*X[:,0]/X[:,2],540+2202.9*X[:,1]/X[:,2]],1)
        s=sk[t];i=np.where(s["frames"].astype(int)==f)[0]
        if len(i): U["today"]=oldp(s["xyz"][i[0]],f)
        d=FX[t]
        if f in d["fr"]: U["fit"]=project(d["X"][d["fr"].index(f)],f)
        if len(U)<3: continue
        for h,(w,g) in enumerate(((62,51),(41,30))):
            for n,u in U.items():
                p=u[g]
                if 0<=p[0]<W and 0<=p[1]<H: res.append((f,t,h,n,dt[int(p[1]),int(p[0])]/ppm*100,np.linalg.norm(0)))
import collections;A=collections.defaultdict(dict)
for f,t,h,n,e,_ in res: A[f,t,h][n]=e
B=np.array([[a[n] for n in("SAM","today","fit")] for a in A.values() if len(a)==3]);print("fists",len(B),"distance to nearest red glove pixel, cm: median",np.median(B,0).round(1),"mean(cap30)",np.minimum(B,30).mean(0).round(1),"inside/within 3 cm",(B<3).mean(0).round(2))
for t in(10,9):
    for F in (264,284,296,372,402): print(t,F,{h:{k:round(float(x),1) for k,x in A.get((F,t,h),{}).items()} for h in(0,1)},"yolo wrist conf",K[t][F][[9,10],2].round(2) if F in K[t] else None)
