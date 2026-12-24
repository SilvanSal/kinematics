from syn_test import *
for a in (0,1):
    lo=Tr[a][ob][:,15:21,1].min(1)*100; print("truth lowest sole cm: p10/50/90",np.percentile(lo,[10,50,90]).round(1)); 
    L=lambda Y:[np.median(np.linalg.norm(Y[:,i]-Y[:,j],axis=-1)).round(3) for i,j in ((9,11),(10,12),(11,13),(12,14),(5,9),(5,7),(7,22),(0,9))]
    print(" truth bones thigh,thigh,shin,shin,trunk,upper arm,forearm",L(Tr[a][ob]))
D=data("B"); s=ShotFit(D,C,60.,mhr,H,dev,dt,w=dict(sam2d=2.,awr=250.,hip=0.,d2w=.2,p3=.3,pose=1.,rot=2.)).run(gnc=(16.,1.),tol=1e-3); X=s.result(False)["X"].cpu().numpy()
O=oracle(data("B"),.01,np.random.default_rng(1)); so=ShotFit(O,C,60.,mhr,H,dev,dt,w=dict(awr=250.,s2d=.01)).run(gnc=(16.,1.),tol=1e-3); Xo=so.result(False)["X"].cpu().numpy()
for nm,Y in (("fit",X),("perfect 2D",Xo)):
    for a in (0,1):
        e=np.einsum("nij,nkj->nki",z["R"],Y[a]-Tr[a])[ob]*100; print(nm,a,"bones",L(Y[a][ob]),"sole",np.percentile(Y[a][ob][:,15:21,1].min(1)*100,50).round(1)); print("   signed right/down/depth cm: "+" ".join(f"{k} {e[:,j].mean((0,1)).round(1)}" for k,j in GR.items()))
