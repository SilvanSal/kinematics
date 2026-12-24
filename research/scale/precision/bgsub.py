import plate,cv2
from core import *
from fit import *
from tex import verts,camz,fc
from rast import raster
im,bx=plate.load();FXx={d["t"]:d for d in pickle.load(open(sys.argv[1],"rb"))};T=[]
v=cv2.VideoCapture(D+"video.mp4");G={};f=-1
fs=[132,240,264,284,296,330]
while f<331:
    ok,x=v.read();f+=1
    if f in fs: G[f]=x
from floor import kpd
kb={t:kpd(t)[1] for t in(10,9)}
for f in fs:
    p=plate.plate(f,im,bx,1)[0].astype(np.float32);a=cv2.GaussianBlur(G[f],(5,5),0).astype(np.float32);p=cv2.GaussianBlur(p,(5,5),0)
    d=np.abs(cv2.cvtColor(a.astype(np.uint8),cv2.COLOR_BGR2LAB).astype(np.float32)-cv2.cvtColor(p.astype(np.uint8),cv2.COLOR_BGR2LAB).astype(np.float32)).max(2)
    m=(d>16).astype(np.uint8);roi=np.zeros_like(m)
    for t in(10,9):
        if f in kb[t]: b=kb[t][f].astype(int);roi[max(0,b[1]-15):b[3]+15,max(0,b[0]-15):b[2]+15]=1
    m&=roi
    if 100<f<330: m[850:,780:1180]=0
    r=max(3,int(cam(f)[1]/40.8*.012));k=cv2.getStructuringElement(2,(2*r+1,2*r+1));m=cv2.morphologyEx(cv2.morphologyEx(m,cv2.MORPH_OPEN,k),cv2.MORPH_CLOSE,k)
    M=np.zeros((H,W),bool);o=G[f].copy()
    for t,c in((10,(60,60,255)),(9,(60,255,60))):
        dd=FXx[t]
        if f in dd["fr"]:
            uv,z=camz(verts(dd,[dd["fr"].index(f)])[0],f);q=raster(uv,z,fc,(H,W))[1]>=0;M|=q;cs,_=cv2.findContours(q.astype(np.uint8),0,1);cv2.drawContours(o,cs,-1,c,3)
    if 100<f<330: M[850:,780:1180]=0
    cs,_=cv2.findContours(m,0,1);cv2.drawContours(o,[c for c in cs if cv2.contourArea(c)>800],-1,(255,220,0),2);print(f,"IoU fit body vs free outline %.2f, outline not covered %.0f%%, body outside outline %.0f%%"%((M&(m>0)).sum()/(M|(m>0)).sum(),100*((m>0)&~M).sum()/m.sum(),100*(M&(m==0)).sum()/M.sum()));cv2.putText(o,str(f),(30,70),0,2,(255,255,255),5);T.append(cv2.resize(o,(960,540)))
cv2.imwrite("outline_fit.jpg",np.vstack([np.hstack(T[i:i+2]) for i in(0,2,4)]),[1,88])
