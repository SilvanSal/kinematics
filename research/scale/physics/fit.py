from phys import *
from ma import contact
from load import *
from scipy.spatial.transform import Rotation as Ro
C2M=np.array([0,1,2,3,4,5,6,7,8,62,41,9,10,11,12,13,14])
print('--- lean of the FINAL skeletons: CoM minus mid-feet in ring axes (cm), 1 Hz low-pass')
for key,cl in CL.items():
    D=f'{P}/out/{cl}/'; tb=json.load(open(D+'timebase.json'))
    for w in('athlete','opponent'):
        z=np.load(D+f'skeleton_{w}.npz',allow_pickle=True); fr=z['frames']; k=z['xyz']
        if key=='A': s=fr<1000; fr,k=fr[s],k[s]
        tn,ff,K=realtime(k,fr,tb); c=com(K); so=K[:,SO]; mid=(so[:,:3].mean(1)+so[:,3:].mean(1))/2; o=(c-mid)[:,[0,2]]
        print(key,w,'median x,z',np.round(np.median(o,0)*100),'iqr',np.round(np.subtract(*np.percentile(o,[75,25],axis=0))*100),'CoM height',round(np.median(c[:,1]-so[...,1].min(1)),2))
for key,cl in CL.items():
    D=f'{P}/out/{cl}/'
    D,cam,d=stage(key); Rfl=cam['floor_rot']; tr=pickle.load(open(D+'cache_tracks.pkl','rb'))
    L={t:s['fr'] for t,s in d.items()}
    allf=np.unique(np.concatenate(list(L.values()))); allf=allf[allf<(1000 if key=='A' else 9999)]
    step=1
    bx={}
    for t in tr.values():
        for f,b in zip(t['frames'],t['boxes']): bx.setdefault(int(f),[]).append(b)
    cp=os.path.join(os.path.dirname(os.path.abspath(__file__)),f'bgT_{key}.pkl')
    if os.path.exists(cp): T=pickle.load(open(cp,'rb'))
    else: T=contact.background_transforms(D+'video.mp4',allf,bx); pickle.dump(T,open(cp,'wb'))
    S={}
    for t,s in d.items():
        fr=L[t]; k2=s['k2']; X=s['X']
        lo,hi=np.nanmin(np.where(k2[...,2:]>.3,k2[...,:2],np.nan),1),np.nanmax(np.where(k2[...,2:]>.3,k2[...,:2],np.nan),1)
        box=np.nan_to_num(np.concatenate([lo,hi],1)); con,_=contact.detect(k2,fr,box,60.,transforms=T)
        S[t]=dict(fr=fr,k2=k2,X=X,con=np.stack([con['l'],con['r']],1),R=cam['R'][fr],F=cam['focal']*cam['zoom'][fr],hpx=np.median(box[:,3]-box[:,1]))
    # one floor plane per clip from planted soles (world-up frame), robust
    W=lambda X:(X*TO_UP)@Rfl.T
    U=lambda s:np.minimum.reduce([0*0+W(s['X'])[:,i] for i in SO])  # unused
    pts=[];own=[]
    for t,s in S.items():
        w=W(s['X'])
        for j,ix in enumerate(([17,15,16],[20,18,19])):
            f=w[:,ix]; m=s['con'][:,j]; low=f[np.arange(len(f)),f[...,1].argmin(1)]; pts.append(low[m]); own+= [t]*m.sum()
    Q=np.concatenate(pts); own=np.array(own)
    A=np.c_[Q[:,0],Q[:,2],np.ones(len(Q))]; wt=np.ones(len(Q))
    for _ in range(30):
        pl=np.linalg.lstsq(A*wt[:,None]**.5,Q[:,1]*wt**.5,rcond=None)[0]; r=Q[:,1]-A@pl; wt=1/(1+(r/.03)**2)
    print(f'\n{key}: shared floor plane tilt {np.degrees(np.arctan(np.hypot(*pl[:2]))):.1f} deg; planted sole height vs plane: median |r| {np.median(abs(r))*100:.1f} cm, >3 cm {np.mean(abs(r)>.03):.0%}')
    nrm=np.array([-pl[0],1,-pl[1]]); nl=1/np.linalg.norm(nrm); nrm=nrm*nl; off=pl[2]*nl
    ht=lambda w:w@nrm-off
    for t,s in S.items():
        n=len(s['fr']); X=s['X']; conf=np.clip(s['k2'][...,2],0,1); vis=conf>.5
        R=s['R']; F=s['F']
        def proj(X):
            x=np.einsum('nki,nij->nkj',X,R); return np.stack([float(cam['w'])/2+F[:,None]*x[...,0]/x[...,2],float(cam['h'])/2+F[:,None]*x[...,1]/x[...,2]],-1)
        def px(X): e=np.linalg.norm(proj(X)[:,C2M]-s['k2'][...,:2],axis=-1); e=np.where(vis,e,np.nan); return np.nanmedian(np.nanmedian(e,1)),np.nanmedian(e[:,[15,16]])
        def soleh(X):
            h=ht(W(X)); return np.stack([h[:,[17,15,16]].min(1),h[:,[20,18,19]].min(1)],1)
        cen=X[:,[9,10]].mean(1)
        def move(p,X=X): 
            Rm=Ro.from_rotvec(p[:,3:]).as_matrix(); return np.einsum('nij,nkj->nki',Rm,X-cen[:,None])+cen[:,None]+p[:,None,:3]
        u0=proj(X); con=s['con']
        def res(p,wf):
            Y=move(p); u=proj(Y)[:,C2M]; h=soleh(Y)
            a=((u-s['k2'][...,:2])/6.*np.sqrt(COW)[None,:,None]*vis[...,None]).reshape(n,-1)
            a=a/np.sqrt(1+np.repeat(np.linalg.norm(a.reshape(n,-1,2),axis=-1),2,1)**2/4)
            g=np.where(con,h,np.minimum(h,0))/.005*wf
            return np.concatenate([a,g,p[:,3:]/np.radians(6),p[:,:2]/1.,p[:,2:3]/3.],1)
        COW=np.array([.5,.3,.3,.3,.3,1,1,1,1,1,1,.4,.4,1,1,1,1])
        def solve(wf):
            p=np.zeros((n,6)); lam=1e-2*np.ones(n); r=res(p,wf); 
            for it in range(25):
                J=np.stack([(res(p+e,wf)-r)/1e-5 for e in np.eye(6)*1e-5],-1)
                H=np.einsum('nri,nrj->nij',J,J); g=np.einsum('nri,nr->ni',J,r); D_=np.einsum('nii->ni',H)
                H=H+np.einsum('ni,ij->nij',D_*lam[:,None]+1e-9,np.eye(6)); q=p-np.linalg.solve(H,g[...,None])[...,0]; r2=res(q,wf)
                ok=(r2**2).sum(1)<(r**2).sum(1); p[ok]=q[ok]; r[ok]=r2[ok]; lam=np.where(ok,lam*.3,lam*5).clip(1e-9,1e6)
            return p
        h0=soleh(X)
        print(f' fighter {t}: height in video {s["hpx"]:.0f} px, 10 cm = {np.median(F/ X[:,9,2])*.1:.0f} px; planted L/R {con.mean(0).round(2)}; both planted {con.all(1).mean():.0%}')
        rep=lambda n_,Y:print(f'   {n_:44s} video {px(Y)[0]:5.1f} px (ankles {px(Y)[1]:5.1f}) | planted sole off floor: median {np.nanmedian(abs(soleh(Y)[con]))*100:4.1f} cm, >3 cm {np.mean(abs(soleh(Y)[con])>.03):4.0%} | max through floor {max(0,-soleh(Y).min())*100:.0f} cm')
        rep('before (per-fighter fit)',X)
        # feet only: shift each foot vertically (what leg IK does)
        Y=X.copy(); up=(nrm@Rfl)*TO_UP
        for j,ix in enumerate(([13,15,16,17],[14,18,19,20])):
            m=np.where(con[:,j],-h0[:,j],np.maximum(0,-h0[:,j])); Y[:,ix]+=(m[:,None]*up)[:,None]
        rep('feet pulled vertically (leg IK style)',Y)
        # whole body moved vertically so the lowest planted sole is on the floor (robot retargeting style)
        m=-np.where(con.any(1),np.where(con,h0,np.inf).min(1),0); m=np.where(np.isfinite(m),m,0); rep('whole body moved vertically (PBHC style)',X+(m[:,None]*up)[:,None])
        p0=solve(0.); rep('rigid refit to video only',move(p0))
        p=solve(1.); rep('rigid refit: video + floor together',move(p))
        dt=p-p0; print(f'      floor changed body lean by median {np.degrees(np.median(np.linalg.norm(dt[:,3:],axis=1))):.1f} deg (p90 {np.degrees(np.percentile(np.linalg.norm(dt[:,3:],axis=1),90)):.1f}), distance to camera by median {np.median(abs(dt[:,2]))*100:.0f} cm (p90 {np.percentile(abs(dt[:,2]),90)*100:.0f})')
        bp=con.all(1); dh=(h0[:,0]-h0[:,1])[bp]; print(f'      both planted: L-R sole height difference mean {dh.mean()*100:+.1f}, sd {dh.std()*100:.1f} cm')
