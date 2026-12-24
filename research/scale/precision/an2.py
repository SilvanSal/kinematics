from t1 import *
S_=pickle.load(open("sam_real.pkl","rb"));ra=raw()
for t in(10,9):
    r=ra[t];fr={int(f):i for i,f in enumerate(r["frames"]) if int(f) in TH}
    GT=feet_gt(t,{f:world(r,i,f,"rayfix") for f,i in fr.items()})
    for c in "ABD":
        e=[]
        for (a,f,u),o in S_.items():
            if a!=c or u!=t or f not in GT: continue
            F=float(np.ravel(o["focal"])[0]);Rm,Ft,_=cam(f);v=o["kp3d"]@rayrot(center(o["kp3d"],o["cam_t"],F),F,Ft).T@Rm
            L,Q=GT[f];g=Q-L;d=v[14]-v[13];hv=cam(f)[0][2]*[1,0,1];hv/=np.linalg.norm(hv);sd=np.cross([0,1,0],hv)
            lo=[v[SO[j],1].min() for j in(0,1)];e.append([(d-g)@sd,(d-g)@hv,lo[1]-lo[0],f])
        e=np.array(e);
        if len(e): print(t,c,"n",len(e),"L->R foot error: sideways %.0f, depth %.0f mm (median signed), |depth| %.0f, sole height diff %.0f mm"%(*(1e3*np.median(e[:,:2],0)),1e3*np.median(np.abs(e[:,1])),1e3*np.median(np.abs(e[:,2]))),"frames",e[:,3].astype(int).tolist())
