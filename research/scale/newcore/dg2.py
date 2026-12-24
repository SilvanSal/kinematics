src=open("exp_syn.py").read().split("cfgs=json.loads")[0]
import sys; sys.argv=["x","[0]"]; exec(src)
print("camera height",Cc,"f px",f.min(),f.max(),"SAM focal",F0,"pitch deg",np.degrees(np.arcsin(-R[:,2,1])).round(1)[[0,n//2,-1]], "dist m",[np.linalg.norm(Xt[:,a,9]-Cc,axis=-1).mean().round(2) for a in (0,1)])
for a in (0,1):
    rr=(Ro.from_matrix(D0[a]["R0"])*Ro.from_matrix(Rt[:,a]).inv()).as_rotvec(); rc=np.einsum("nij,nj->ni",R,rr)*57.3
    print("fighter",a,"SAM minus fit rotation, camera axes (x=pitch,y=yaw,z=roll) deg: mean",rc.mean(0).round(1),"sd",rc.std(0).round(1),"abs median",np.median(abs(rc),0).round(1))
    # root-rel error by axis in camera, per part, and trunk lean from vertical
    X=ring_rel(make(0)[0],make(0)[2])[:,a] if a==0 else X2[:,1]
    if a==0: X2=ring_rel(*[make(0)[i] for i in (0,2)])
    q=lambda v:v-v[:,[9,10]].mean(1,keepdims=True); E=np.einsum("nij,nkj->nki",R,q(X2[:,a])-q(Xt[:,a]))*1000
    for nm,ix in (("head",[0]),("shoulders",[5,6]),("knees",[11,12]),("feet",[13,14]),("wrists",[21,22])): print("  ",nm,"mean right/down/depth",E[:,ix].mean((0,1)).round(0),"sd",E[:,ix].std((0,1)).round(0))
    lean=lambda v:np.degrees(np.arctan2(*(lambda u:(np.linalg.norm(u[:,[0,2]],axis=-1),abs(u[:,1])))(v[:,[5,6]].mean(1)-v[:,[9,10]].mean(1))))
    print("  trunk lean deg SAM",np.median(lean(X2[:,a])).round(1),"fit",np.median(lean(Xt[:,a])).round(1))
# residual image error of raw SAM against the detector vs fit
