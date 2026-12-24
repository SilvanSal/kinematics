from load import *
rng=np.random.default_rng(0)
def zmp_viol(c,poly_of,fc,fs=60.):
    c=lp(c,fs,fc); a=np.gradient(np.gradient(c,1/fs,axis=0),1/fs,axis=0)
    f=np.maximum(1+a[:,1]/G,.2); p=c[:,[0,2]]-c[:,[1]]*a[:,[0,2]]/(G*f[:,None])
    return np.array([outside(p[i],poly_of(i)) for i in range(5,len(c)-5)])
print('--- noise calibration: a synthetic boxer that obeys physics exactly (CoP wanders inside the feet), then root noise added')
n=1200; fs=60.; foot=np.array([[-.25,-.05],[-.25,.15],[-.15,.15],[.25,-.15],[.25,.05],[.15,.05]])
# LQR-like balance: cop = xi*k clipped to feet box, CoM pendulum
w0=np.sqrt(G/1.0); x=np.zeros(2); v=np.zeros(2); X=[]; tgt=np.zeros(2)
for i in range(n):
    if i%25==0: tgt=rng.uniform([-.12,-.05],[.12,.05])
    xi=x+v/w0; p=np.clip(tgt+2.0*(xi-tgt),[-.2,-.08],[.2,.08])
    v=v+w0**2*(x-p)/fs; x=x+v/fs; X.append(x.copy())
X=np.array(X); c0=np.stack([X[:,0],np.full(n,1.),X[:,1]],1)
for fc in (6,3,1.5):
  for s in (0,.003,.01,.02,.04):
    nz=lp(rng.normal(size=(n,3)),fs,5); nz=nz/nz.std(0)*s
    d=zmp_viol(c0+nz,lambda i:foot,fc); print(f'cutoff {fc} Hz, noise {s*100:.1f} cm rms (<5 Hz): median outside {np.median(d)*100:5.1f} cm, >10 cm in {np.mean(d>.1):.0%}')
print('--- our clips, refined stage and final, by cutoff; direction of CoM acceleration (camera depth vs sideways)')
for key,cl in CL.items():
    D=f'{P}/out/{cl}/'; tb=json.load(open(D+'timebase.json'))
    D,cam,d=stage(key)

    for t,s in d.items():
        fr=s['fr']; k=(s['X']*TO_UP)@cam['floor_rot'].T; dep=cam['floor_rot']@np.array([0,0,-1.]); dep[1]=0; dep/=np.linalg.norm(dep); lat=np.array([-dep[2],0,dep[0]])

        tn,ff,K=realtime(k,fr,tb); c=com(K); out=[]
        sole=K[:,SO]; low=sole[...,1].min(1); c=c-np.stack([0*low,lp(low,60.,1.),0*low],1)
        def poly(i):
            h=sole[i,:,1]-low[i]; s_=h<.05
            if h[:3].min()<.05 and h[3:].min()<.05: s_[:]=True
            q=sole[i][s_][:,[0,2]]; return q if len(q)>1 else sole[i][:3 if h[:3].min()<h[3:].min() else 6][:,[0,2]]
        for fc in (6,3,1.5):
            v=zmp_viol(c,poly,fc); a=np.gradient(np.gradient(lp(c,60.,fc),1/60,axis=0),1/60,axis=0)
            out.append(f'{fc}Hz: med {np.median(v)*100:.0f}cm >10cm {np.mean(v>.1):.0%} acc rms depth {np.std(a@dep):.1f} side {np.std(a@lat):.1f} up {np.std(a[:,1]):.1f}')
        # static lean along depth / sideways: CoM relative to mid-feet
        mid=(sole[:,:3].mean(1)+sole[:,3:].mean(1))/2; o=c-mid
        print(key,t,' | '.join(out)); print(f'     CoM - mid-feet: depth median {np.median(o@dep)*100:+.0f} cm (iqr {np.subtract(*np.percentile(o@dep,[75,25]))*100:.0f}), side {np.median(o@lat)*100:+.0f} (iqr {np.subtract(*np.percentile(o@lat,[75,25]))*100:.0f}); stance width depth {np.median(np.ptp(sole@dep,axis=1))*100:.0f} side {np.median(np.ptp(sole@lat,axis=1))*100:.0f} cm')
print('--- how far does a 10 cm error move the CoM? fist',.0096*10,'cm; forearm+fist',(.0162*.457+.0096)*10,'cm; whole arm raised', .053*10)
