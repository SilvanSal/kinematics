from tyson import *
o=pickle.load(open(HERE+"/true_par.pkl","rb")); mhr,H=models(); from scipy.spatial.transform import Rotation as Ro
res={}
for nm,fl in ((1,"/syn_in.pkl"),(2,"/syn2_in.pkl")):
    z=pickle.load(open(HERE+fl,"rb")); g=z["grid"]; ob=np.array([int(f) in z["truth"][10] for f in g]); E=[];Q=[]
    for t in (10,9):
        d=init.from_sam(z["raw"]["B",t],z["kp"][t],g,z["f"],z["R"],z["C"],np.array([960.,540.]),(1920,1080),HT[t],mhr,H); p=o[nm,t]; ix=[list(p["fr"]).index(int(f)) for f in g[ob]]
        e=p["pose"][ix]-d["pose0"][ob]; E.append((e+np.pi)%(2*np.pi)-np.pi); r=(Ro.from_matrix(p["R"][ix])*Ro.from_matrix(d["R0"][ob]).inv()).as_rotvec(); Q.append(np.einsum("nij,nj->ni",z["R"][ob],r))
    b=Body(mhr,H,torch.zeros(1,45),torch.zeros(1,28)) ; pc=b.pcol.numpy(); E=np.concatenate(E)[:,pc]; Q=np.concatenate(Q); res[nm]=(E,Q); print(nm,"rot err deg cam axes mean",np.degrees(Q.mean(0)).round(1),"sd",np.degrees(Q.std(0)).round(1)," pose rms",np.sqrt((E**2).mean()).round(3))
    print("  rms per param",np.sqrt((E**2).mean(0)).round(2).tolist()); print("  mean",E.mean(0).round(2).tolist())
a,b=res[1][0],res[2][0]; print("corr of log rms between clips",np.corrcoef(np.log(np.sqrt((a**2).mean(0))+.01),np.log(np.sqrt((b**2).mean(0))+.01))[0,1],"corr of means",np.corrcoef(a.mean(0),b.mean(0))[0,1])
np.save(HERE+"/pose_err.npy",np.array([np.sqrt((a**2).mean(0)),a.mean(0),np.sqrt((b**2).mean(0)),b.mean(0)]))
