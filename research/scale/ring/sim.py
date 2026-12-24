"""Pixel error -> metres on the canvas. Camera fixed (PTZ), 1080p, known position +- its own fit error; ankle / pelvis cues."""
import sys,numpy as np
S=sys.argv[1];sys.path.insert(0,S)
from solve import proj,rot,W,Hh
rng=np.random.default_rng(1);N=4000
CA={"main TV camera (Tyson type): 40 m, 8.1 m up":(40,8.1),"arena camera 25 m, 6 m up":(25,6.),"film camera (Ali type): 22 m, 2.15 m up":(21.7,2.15),"ringside 8 m, 1.5 m up":(8,1.5),"high corner camera 12 m, 6 m up":(12,6.)}
print("%-48s %5s %6s | %-13s| %-13s| %-13s| %-13s| dist err"%("camera","elev","px/m","ankle x/z cm","pelvis x/z","combined x/z","1s comb x/z"))
for n,(d,ht) in CA.items():
    c0=np.array([0,ht,d]);el=np.degrees(np.arctan2(ht,d))
    for view in (7.0,3.5):          # metres of width in the picture
        f=W/view*np.hypot(d,ht)
        P=np.c_[rng.uniform(-2.5,2.5,N),np.zeros(N),rng.uniform(-2.5,2.5,N)]
        def est(P,sd_a,camerr):
            pan=np.arctan2(P[:,0].mean()*0,1)
            out={}
            aim=(0,np.arctan2(ht-.8,d),0)
            def cast(uv,y,e):   # e: per-sample camera errors: px offset u,v and zoom
                uv=(uv-[W/2,Hh/2])*(1+e[:,2:])+e[:,:2]
                dd=np.c_[uv/f,np.ones(len(uv))]@rot(*aim)
                return (c0+dd*((y-c0[1])/dd[:,1])[:,None])[:,[0,2]]
            ppm=f/np.hypot(d,ht)
            e=np.c_[rng.normal(0,camerr*ppm,(N,2)),rng.normal(0,.005,N)]
            A=proj(P+[0,.09,0],c0,f,aim)+rng.normal(0,sd_a*ppm,(N,2))
            out["a"]=cast(A,.09,e)-P[:,[0,2]]
            hh=rng.normal(.90,.05,N)
            B=proj(P+np.c_[rng.normal(0,.08,N),hh,rng.normal(0,.08,N)],c0,f,aim)+rng.normal(0,.03*ppm,(N,2))
            out["p"]=cast(B,.90,e)-P[:,[0,2]]
            return out,ppm
        o,ppm=est(P,.03,.015)      # ankle midpoint 3 cm in the picture plane, camera 1.5 cm (measured) + 0.5 % zoom
        sa,sp=o["a"].std(0),o["p"].std(0);w=(1/sa**2)/(1/sa**2+1/sp**2);cb=(o["a"]*w+o["p"]*(1-w)).std(0)
        # over 1 s: independent part (detector) averages over ~6 effective samples, camera error does not
        o2,_=est(P,.03/np.sqrt(6),.015);c1=o2["a"].std(0)
        print("%-48s %4.0f° %6.0f | %4.0f / %4.0f  | %4.0f / %4.0f  | %4.0f / %4.0f  | %4.0f / %4.0f  | side by side %.0f, in line with camera %.0f"%(n if view==7 else "   same, zoomed 2x",el,ppm,*sa*100,*sp*100,*cb*100,*c1*100,sa[0]*141*.03/.034,sa[1]*141*.03/.034))
print("floor level wrong by 5 cm -> constant z shift cm:",{n[:12]:round(5*d/ht) for n,(d,ht) in CA.items()})
print("size-only depth (body height known to 3 %):",{n[:12]:round(3*d) for n,(d,ht) in CA.items()},"cm")
print("ring size wrong by 5 % -> all distances wrong by 5 % (3 m = 15 cm)")
