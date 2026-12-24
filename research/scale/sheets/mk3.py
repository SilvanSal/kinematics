from layout import *
import warnings;warnings.filterwarnings("ignore")
C=Clip("yt_0vnOfawuQF4_5-13",480,60)
def rep(n,im):cv2.imwrite(n,im,[1,90]);h,w=im.shape[:2];print(n,w,h,"tok",tok(w,h))
# S1 scan sheet: 8 fps, 36 cells 160px = 4.5 s, window follows the pair per cell (smoothed)
fr=[int(150+i*7.5) for i in range(36)]
cs=[]
for i in fr:
    b=C.box(np.arange(max(0,i-10),min(480,i+11)));cs.append(C.crop(i,b,160))
rep("S1_scan_8fps_160.jpg",sheet(cs,6,[f"{i/60:.2f}" for i in fr]))
# background stabilisation: chain frame-to-frame translation+scale from features OUTSIDE the fighters
def affine(i,j):
    a,b=[cv2.cvtColor(C.f(k),6) for k in(i,j)];m=np.full(a.shape,255,np.uint8)
    for x in C.X:
        q=x[i];q=q[np.isfinite(q).all(1)]
        if len(q):x0,y0=q.min(0)-70;x1,y1=q.max(0)+70;m[int(max(0,y0)):int(max(0,y1)),int(max(0,x0)):int(max(0,x1))]=0
    m[760:]=0      # lower third: TV graphics
    p=cv2.goodFeaturesToTrack(a,400,.01,8,mask=m);q,s,_=cv2.calcOpticalFlowPyrLK(a,b,p,None);s=s[:,0]==1
    M,_=cv2.estimateAffinePartial2D(p[s],q[s],ransacReprojThreshold=2);return np.vstack([M,[0,0,1]])
def pose(f,g):   # maps coords in f -> coords in g
    M=np.eye(3);st=2 if g>f else -2;i=f
    while i!=g:
        j=i+st if abs(g-i)>=2 else g
        M=affine(i,j)@M;i=j
    return M
def scrop(f,g,box,size):
    k=size/box[2];S=np.array([[k,0,-(box[0]-box[2]/2)*k],[0,k,-(box[1]-box[2]/2)*k],[0,0,1]])
    M=S@np.linalg.inv(pose(f,g));im=C.f(g)
    return cv2.warpAffine(im,M[:2],(size,size),flags=cv2.INTER_AREA)
W=lambda ms:round(ms*60/1000)
for f,t in((264,1),(296,0),(373,0),(402,1)):
    b=C.box(np.arange(f-12,f+13))
    a=1-t; w=C.X[a][f,[9,10]];hd=np.nanmedian(C.X[t][f-3:f+4,:5].reshape(-1,2),0)
    z=(hd[0],hd[1]+b[2]*.05,b[2]*.5)
    ms=[-200,-67,33,200];mz=[-100,-67,-33,0,17,33,67,133]
    ctx=sheet([scrop(f,f+W(m),b,192) for m in ms],4,[f"{m:+d}" for m in ms]);zo=sheet([scrop(f,f+W(m),z,192) for m in mz],4,[f"{m:+d}" for m in mz])
    rep(f"S3_contact_{f}.jpg",np.vstack([ctx,zo]))
