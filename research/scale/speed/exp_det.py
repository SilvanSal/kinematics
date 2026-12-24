# is the 81 mm between old/fast no-overlap fit our change, or the optimiser's own run-to-run noise? one 66-frame window
src=open("exp_geo.py").read(); exec(src[:src.index('W=JF._windows')])
W=[(156,221)]; JF._windows=lambda *a,**k:W
def go(mode):
    PT.off() if mode=="old" else full_fast()
    s=copy.deepcopy(sk); _,dt=timed(mode,lambda:JF.fit_local(s,tids,cam,ring,est,tr,fps,log=False)); return s
def dd(a,b):
    e=np.concatenate([np.linalg.norm(a[t]["kp3d"]-b[t]["kp3d"],axis=-1).ravel() for t in tids])*1000; e=e[e>0]; return f"mean {e.mean():.2f} p99 {np.percentile(e,99):.1f} max {e.max():.1f} mm" if len(e) else "identical"
o1=go("old"); o2=go("old"); f1=go("fast"); print("old vs old:",dd(o1,o2)); print("old vs fast:",dd(o1,f1))
f=sk[10]["fit"]; q=1000; ix=np.arange(q)%len(f["body_pose"]); T=lambda a:torch.as_tensor(np.asarray(a),dtype=torch.float32,device="cuda")
F=FastKP(h,T(f["shape"])); g,b,hd=T(f["global_rot"][ix]),T(f["body_pose"][ix]),T(f["hand_pose"][ix]); sc=T(f["scale"])[None].repeat(q,1); ct=h.mhr.character_torch
def tm(name,fn,n=5):
    fn(); S(); t=time.perf_counter()
    for _ in range(n): fn()
    S(); print(f"  {name}: {(time.perf_counter()-t)/n*1000:.1f} ms",flush=True)
for q2 in (100,1000):
    print("N",q2); G,B,HD,SC=g[:q2],b[:q2],hd[:q2],sc[:q2]
    with torch.no_grad():
        mp=F.model_params(G,B,HD,SC); jp=ct.model_parameters_to_joint_parameters(torch.cat([mp,torch.zeros(q2,45,device="cuda")],1)); tm("params+hands",lambda:F.model_params(G,B,HD,SC)); tm("skeleton FK",lambda:ct.joint_parameters_to_skeleton_state(jp)); tm("whole forward",lambda:F(G,B,HD,SC))
    def fb():
        x=B.clone().requires_grad_(True); F(G,x,HD,SC)[0].pow(2).sum().backward()
    tm("forward+backward",fb)
    def fb2():
        x=B.clone().requires_grad_(True); h2=F.model_params(G,x,HD,SC); ct.joint_parameters_to_skeleton_state(ct.model_parameters_to_joint_parameters(torch.cat([h2,torch.zeros(q2,45,device="cuda")],1)))[...,:3].pow(2).sum().backward()
    tm("skeleton only forward+backward",fb2)
