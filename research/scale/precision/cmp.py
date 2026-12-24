import sys,json,pickle,cv2,numpy as np
S=sys.argv[1];sys.path.insert(0,S);sys.path.insert(0,".")
from solve import *
from ma import ring as R, camcomp
D="out/yt_0vnOfawuQF4_5-13/"
z=pickle.load(open(S+"/ptz.pkl","rb"));m,TH,c,roll=z["m"],z["th"],z["c"],z["roll"]
rg=json.load(open(D+"ring.json"));cam=dict(np.load(D+"camera.npz"));ws=rg["world_scale"]
M,o=R.world_matrix(rg,cam);print("old camera position in ring coords (m):",o.round(2),"new:",c.round(2))
def new(X,f): th=TH[f];return proj(np.asarray(X,float),c,np.exp(th[2]),(th[0],th[1],roll))
def old(X,f):
    q=((np.asarray(X,float)-o)@M)*camcomp.TO_UP;q=q@cam["R"][f];F=rg["focal"]*cam["zoom"][f]
    return np.stack([960+F*q[:,0]/q[:,2],540+F*q[:,1]/q[:,2]],1)
CK={90:P90,210:{("FR",0):(1800,222),("FR",1):(1795,360),("FR",2):(1805,515),("FR",3):(1803,677)},
        330:{("FR",0):(1248,42),("FR",1):(1245,212),("FR",2):(1253,400),("NR",0):(1568,722),("NR",1):(1575,932)},
        420:{("FR",0):(1358,60),("FR",1):(1350,213),("NR",0):(1680,742),("NR",1):(1690,952)},
        470:{("FR",0):(1782,22),("FR",1):(1778,195),("FR",2):(1785,390),("FR",3):(1783,590)}}
if __name__=="__main__":
    print("far canvas edge (apron .61) predicted y f90:",new([[0,0,-3.66]],90).round(0),"apron .85:",new([[0,0,-3.9]],90).round(0),"observed ~800")
    print("same at f470:",new([[2,0,-3.66]],470).round(0),"observed ~780")
    for f,P in CK.items():
        uv=np.array(list(P.values()),float);X=world(list(P),m["h"]);Xo=X*ws
        en=np.linalg.norm(new(X,f)-uv,axis=1);eo=np.linalg.norm(old(Xo,f)-uv,axis=1)
        print(f,"median px error rope corners: present ring fit %.0f (max %.0f) | new %.0f (max %.0f)"%(np.median(eo),eo.max(),np.median(en),en.max()))
    v=cv2.VideoCapture(D+"video.mp4");T=[]
    def draw(im,fn,f,s,h,col):
        L=[]
        E=[(-1,-1),(1,-1),(1,1),(-1,1)]
        for hh in h:
            for i in range(4): L.append(([E[i][0]*3.05*s,hh*s,E[i][1]*3.05*s],[E[(i+1)%4][0]*3.05*s,hh*s,E[(i+1)%4][1]*3.05*s]))
        for i in range(4):
            a,b=E[i],E[(i+1)%4]
            L.append(([a[0]*3.05*s,0,a[1]*3.05*s],[b[0]*3.05*s,0,b[1]*3.05*s]));L.append(([a[0]*3.66*s,0,a[1]*3.66*s],[b[0]*3.66*s,0,b[1]*3.66*s]))
        for a,b in L:
            q=np.linspace(a,b,40);p=fn(q,f)
            if fn is old:
                w=(((q-o)@M)*camcomp.TO_UP@cam["R"][f])[:,2]>.3;p=p[w]
            if len(p)>1: cv2.polylines(im,[np.clip(p,-9e3,9e3).round().astype(np.int32)],False,col,2,cv2.LINE_AA)
    for f in (90,210,420):
        v.set(1,f);ok,im=v.read();a=im.copy();draw(a,old,f,ws,m["h"],(0,0,255));draw(im,new,f,1,m["h"],(0,255,255))
        cv2.putText(a,f"present fit f{f}",(20,60),0,1.6,(0,0,255),4);cv2.putText(im,f"new PTZ f{f}",(20,60),0,1.6,(0,255,255),4)
        T.append(np.hstack([cv2.resize(q,(960,540),interpolation=cv2.INTER_AREA) for q in (a,im)]))
    cv2.imwrite(S+"/compare_ring.jpg",np.vstack(T))
