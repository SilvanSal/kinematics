src=open("exp_syn.py").read().split("cfgs=json.loads")[0]
import sys; sys.argv=["x","[0]"]; exec(src)
nm="nose eyeL eyeR earL earR shL shR elL elR wrL wrR hipL hipR knL knR anL anR".split()
K=pickle.load(open(HERE+"/tyson_in.pkl","rb"))["kp"]
import inspect
for a,t in enumerate((10,9)):
    r=real[t]; k=float(s0.b.k[a]); have={int(q):i for i,q in enumerate(r["frames"])}; rows=[]; rf=[]; lean=[]; face=[]
    P=ring_rel(*[make(0)[i] for i in (0,2)])[:,a]
    uvf,zf=proj(Xt[:,a][:,COCO])
    for i,q in enumerate(g):
        if int(q) not in have or int(q) not in K[t]: continue
        h=have[int(q)]; X=(r["kp3d"][h]+r["cam_t"][h]); F=float(np.ravel(r["focal"])[h if np.size(r["focal"])>1 else 0]); uv=c+F*X[:,:2]/X[:,2:]; uv=uv[[*range(21),41,62]][COCO]; o=K[t][int(q)]; m=zf[i].mean()/f[i]
        w=np.where(o[:,2:]>.5,1,np.nan); rows.append((uv-o[:,:2])*w*m*1000); rf.append((uvf[i]-o[:,:2])*w*m*1000)
        Y=P[i]; u=Y[[5,6]].mean(0)-Y[[9,10]].mean(0); lean.append(np.degrees(np.arctan2(np.hypot(u[0],u[2]),u[1]))); s=Y[6]-Y[5]; fw=np.cross(u,s); fw=R[i]@(fw/np.linalg.norm(fw)); face.append(-fw[2])
    rows,rf,lean,face=map(np.array,(rows,rf,lean,face)); print(f"fighter {a} n {len(rows)}  [mm beside detector, right/down]  raw SAM median | fit median ; SAM down for facing camera / away")
    for j in range(17): print(f"  {nm[j]:5s} SAM {np.nanmedian(rows[:,j],0).round(0)}  fit {np.nanmedian(rf[:,j],0).round(0)}   face>0 {np.nanmedian(rows[face>.3][:,j,1]):.0f} ({(face>.3).sum()})  away {np.nanmedian(rows[face<-.3][:,j,1]):.0f} ({(face<-.3).sum()})  upright {np.nanmedian(rows[lean<12][:,j,1]):.0f} ({(lean<12).sum()}) leaning {np.nanmedian(rows[lean>20][:,j,1]):.0f}")
