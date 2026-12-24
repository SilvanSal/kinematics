"""the confirmed hard moment (Tyson clip, frames 399-404: right glove hits the opponent's head, YOLO puts the right wrist on the left wristband)"""
from tyson import *
dev,dt="cuda",torch.float32; D,cam,g,mhr,H=load(); C=Camera(*cam,dev,dt); G=list(g); B=dict(sam2d=2.,awr=250.,hip=0.,d2w=.2,p3=.3,pose=3.,rot=3.)
MY={400:(1160,255),402:(1155,270),403:(1200,310)}                                 # right glove centre read by eye from the enlarged pictures, +-25 px
def rep(n,s):
    X=s.points(s.x,s.sc).view(s.T,2,25,3); q=(X-s.cam.C[:,None,None])@s.cam.R[:,None].mT; uv=(s.cam.c+s.cam.f[:,None,None]*q[...,:2]/q[...,2:]).cpu().numpy(); X=X.cpu().numpy(); print(f"== {n}  {getattr(s,'seconds',0):.1f}s")
    if s.states: print("   right wrist state 394-410 (0 own,1 other side's,2 none):",s.states[0][10][G.index(394):G.index(411)],"left:",s.states[0][9][G.index(394):G.index(411)]," rejected or swapped in the whole clip, wrists",[round(float((q[j]>0).mean()),3) for q in s.states for j in (9,10)],"ankles",[round(float((q[j]>0).mean()),3) for q in s.states for j in (15,16)])
    for f in range(398,407):
        i=G.index(f); a,b=X[i]; mp=42./cam[0][i]*100; u,v=a[6]-a[8],a[21]-a[8]; ang=np.degrees(np.arccos(u@v/np.linalg.norm(u)/np.linalg.norm(v))); e=f"{np.linalg.norm(uv[i,0,23]-MY[f])*mp:.0f} cm" if f in MY else "-"
        print(f"   f{f} right glove px {uv[i,0,23].round().astype(int)} (off my reading {e}) wrist {uv[i,0,21].round().astype(int)} | glove to opponent head centre {np.linalg.norm(a[23]-b[[0,3,4]].mean(0))*100:.0f} cm | elbow {ang:.0f} deg | wrists apart {np.linalg.norm(a[21]-a[22])*100:.0f} cm | glove speed {np.linalg.norm(X[i,0,23]-X[i-1,0,23])*60:.1f} m/s")
def new(w): return ShotFit(D,C,60.,mhr,H,dev,dt,w=w)
if __name__=="__main__":
    s=new(B).run(); rep("automatic: association + speed limit",s); ref=s.points(s.x,s.sc).view(s.T,2,25,3); I=G.index
    for lo,facts in ((399,"contact"),(394,"contact"),(394,"contact+stretched")):
            s=new(B); s.distrust(I(lo),I(405),0,[8,21,23])
            for f in (400,401,402):
                if "contact" in facts: s.contact(I(f),0,23,1,(0,3,4),.16)
                if "stretched" in facts: s.stretched(I(f),0,share=.95)
            s.run(tol=5e-5); rep(f"right arm distrusted {lo}-405, {facts}",s); d=(s.points(s.x,s.sc).view(s.T,2,25,3)-ref).norm(dim=-1).cpu().numpy()*100; m=np.ones(s.T,bool); m[I(385):I(420)]=0; print("   change outside f385-420 cm: mean %.2f max %.1f"%(d[m].mean(),d[m].max()),{k:s.parts.get(k) for k in ("hard","speed")})
