from syn_test import *
print(os.environ.get("SYN"))
for a,t in enumerate(T):
    d=data("B")[a]; q=np.einsum("nij,nkj->nki",z["R"],Tr[a]-z["C"])[ob]; uv=np.array([960.,540.])+z["f"][ob][:,None,None]*q[...,:2]/q[...,2:]; m=(q[...,2].mean(1)/z["f"][ob])[:,None,None]*100
    e=(d["uv3"][ob]-uv)*m; k=(d["kp"][ob][...,:2]-uv[:,COCO])*m; w=d["kp"][ob][...,2]>.25
    print(t,"SAM 2D minus truth, right/down cm:"," ".join(f"{n} {np.median(e[:,j].reshape(-1,2),0).round(1)}" for n,j in GR.items())); print("   YOLO:"," ".join(f"{n} {np.median(k[:,j][w[:,j]],0).round(1)}" for n,j in dict(sho=[5,6],elb=[7,8],wri=[9,10],hip=[11,12],kne=[13,14],ank=[15,16]).items()))
