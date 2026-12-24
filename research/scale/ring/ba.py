import sys,pickle,numpy as np
S=sys.argv[1];sys.path.insert(0,S)
from solve import *
from cmp import CK,D
z=pickle.load(open(S+"/ptz.pkl","rb"));m,TH=z["m"],z["th"];F=list(CK)
keys=[(f,k) for f in F for k in CK[f]];uv=np.array([CK[f][k] for f,k in keys],float)
sig=np.array([4*np.exp(TH[f][2]-TH[90][2]) for f,_ in keys])     # clicks: same cm, more px when zoomed in
def unpack(q): return q[:3],q[3],q[4:8],{f:q[8+3*i:11+3*i] for i,f in enumerate(F)}
def pred(q):
    c,ro,h,T=unpack(q);o=[]
    for f,k in keys: o.append(proj(world([k],h),c,np.exp(T[f][2]),(T[f][0],T[f][1],ro))[0])
    return np.array(o)
def go(use,q0):
    r=lambda q:np.r_[((pred(q)-uv)/sig[:,None])[use].ravel(),(q[4:8].mean()-.92)/.001]
    return least_squares(r,q0,x_scale="jac",max_nfev=200).x
q0=np.r_[m["c"],m["a"][2],m["h"],np.concatenate([TH[f] for f in F])]
q=go(np.ones(len(keys),bool),q0);e=np.linalg.norm(pred(q)-uv,axis=1)
print("BA all: cam",q[:3].round(2),"heights",q[4:8].round(3),"spacing",(-np.diff(q[4:8])).round(3))
ppm={}
for f in F:
    i=[a for a,(g,_) in enumerate(keys) if g==f];ppm[f]=np.exp(q[8+3*F.index(f)+2])/np.linalg.norm(q[:3]-[0,1,-0.])
    print(f,"px/m %.0f"%ppm[f],"BA residual median px %.1f = %.1f cm"%(np.median(e[i]),np.median(e[i])/ppm[f]*100),"tilt drift of KLT px %.0f zoom drift %.1f%%"%((TH[f][1]-q[8+3*F.index(f)+1])*np.exp(TH[f][2]),(TH[f][2]-q[8+3*F.index(f)+2])*100))
loo=[]
for i,(f,k) in enumerate(keys):
    if f==90: continue
    u=np.ones(len(keys),bool);u[i]=False;qq=go(u,q);loo.append((f,k,np.linalg.norm(pred(qq)[i]-uv[i]),np.linalg.norm(pred(qq)[i]-uv[i])/ppm[f]*100))
print("leave-one-corner-out: median %.0f px = %.1f cm, max %.1f cm"%(np.median([l[2] for l in loo]),np.median([l[3] for l in loo]),max(l[3] for l in loo)))
pickle.dump(dict(q=q,F=F),open(S+"/ba.pkl","wb"))
