from syn_test import *
W=dict(sam2d=2.,awr=250.,hip=0.,d2w=.2,p3=.05); dv,D="cpu",data("B"); f64=torch.float64
seg=[(122,136),(160,174),(230,272),(278,299)]; C=Camera(*cam,dv,f64)
ad={t:{f:x[i] for i,f in enumerate(fr)} for t,fr,x in pickle.load(open(PR+"/syn_tuned.pkl","rb"))}
print("adam pickle point shape",next(iter(ad[10].values())).shape)
AX=np.stack([[ad[t][int(f)][KB] if o else np.zeros((25,3)) for f,o in zip(g,ob)] for t in T])
show("Adam tuned",AX); show("  in ring",AX,False)
s=ShotFit(D,C,60.,mhr,H,dv,f64,w=W).run(gnc=(16.,1.),tol=1e-3); X=s.result(False)["X"].numpy(); show("new",X); show("  in ring",X,False)
st=ShotFit(D,C,60.,mhr,H,dv,f64,w=W); X0=st.points(st.x,st.sc).view(len(g),2,25,3).transpose(0,1).numpy()
for a in (0,1):
    for nm,Y in (("start",X0),("adam",AX),("new",X)): e=np.einsum("nij,nkj->nki",z["R"],Y[a]-Tr[a])[ob]*100; pe=e[:,[9,10]].mean(1); print(a,nm,"pelvis signed right/down/depth cm mean",pe.mean(0).round(1),"sd",pe.std(0).round(1), "lowest sole cm",np.median(Y[a][ob][:,15:21,1].min(1)*100).round(1))
# loss terms in point space on observed segments only
for nm,Y in (("truth",Tr),("adam",AX),("new",X),("start",X0)):
    tot={}
    for lo,hi in seg:
        i=np.arange(lo-g[0],hi-g[0]); DD=[{k:(v[i] if isinstance(v,np.ndarray) and len(v)==len(g) and k not in("shape","scale") else v) for k,v in d.items()} for d in D]; q=ShotFit(DD,Camera(cam[0][i],cam[1][i],cam[2],cam[3],dv,f64),60.,mhr,H,dv,f64,w=W); L=q.terms(torch.as_tensor(Y[:,i].transpose(1,0,2,3)).flatten(0,1).double(),q.x,q.sc,False)[1]
        for k,v in L.items(): tot[k]=tot.get(k,0)+float(v)
    print(nm,{k:round(v) for k,v in tot.items()},"sum",round(sum(tot.values())))
print("new: scale term",s.parts,"scale params",s.sc.numpy().round(2).tolist())
