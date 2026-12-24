import numpy as np, json, sys
root=sys.argv[1]; c="yt_0vnOfawuQF4_5-13"
lab=json.load(open(f"{root}/data/labels/{c}.json"))["labels"]
COCO={"l":(5,7,9),"r":(6,8,10)}
def hand(l): return "l" if (l=="jab" or l.startswith("lead")) else "r"   # both orthodox
S={r:np.load(f"{root}/out/{c}/skeleton_{r}.npz",allow_pickle=True) for r in ("athlete","opponent")}
rng=np.random.default_rng(0)
for L in lab:
    z=S[L["role"]]; kp=z["kp2d"].astype(float); fr=z["frames"]; sd=hand(L["label"]); s,e,w=COCO[sd]
    arm=np.linalg.norm(kp[:,e,:2]-kp[:,s,:2],axis=1)+np.linalg.norm(kp[:,w,:2]-kp[:,e,:2],axis=1)
    reach=np.linalg.norm(kp[:,w,:2]-kp[:,s,:2],axis=1)/np.percentile(arm,90)
    i=int(np.argmin(abs(fr-L["frame"]))); a,b=max(0,i-24),min(len(fr),i+13)
    seg=reach[a:b]; full=seg.max()-seg.min(); out=[]
    for f in (30,15,10,5):
        st=60//f; out.append(np.mean([reach[a+p:b:st].max()-reach[a+p:b:st].min() for p in range(st)])/max(full,1e-9))
    wc=kp[a:b,w,2].min()
    print(f"{L['role']:9}{L['label']:11} t={L['t']:.2f} 2D reach swing {full:.2f} arm lengths, wrist conf min {wc:.2f}; swing kept at 30/15/10/5 fps: "+" ".join(f"{x:.0%}" for x in out))
