from load import *
from ma import contact
from scipy.spatial import ConvexHull
C2M=np.array([0,1,2,3,4,5,6,7,8,62,41,9,10,11,12,13,14])
for key in 'TA':
    D,cam,O=stage(key); tb=json.load(open(D+'timebase.json')); T=pickle.load(open(f'bgT_{key}.pkl','rb')); Rf=cam['floor_rot']
    for w,(t,s) in zip(('athlete','opponent'),O.items()):
        fr=s['fr']; X=s['X']; k2=s['k2']; vis=k2[...,2]>.5
        c=np.interp(fr,np.arange(len(tb['curve']))*tb['curve_every'],tb['curve']) if tb.get('curve') else np.ones(len(fr))
        tt=np.cumsum(np.r_[0,np.diff(fr)]/(60*c)); con=None
        q=np.where(k2[...,2:]>.3,k2[...,:2],np.nan); box=np.nan_to_num(np.concatenate([np.nanmin(q,1),np.nanmax(q,1)],1))
        con,_=contact.detect(k2,fr,box,60.,transforms=T); con=np.stack([con['l'],con['r']],1)
        def px(X):
            x=np.einsum('nki,nij->nkj',X,s['R']); u=np.stack([float(cam['w'])/2+s['F'][:,None]*x[...,0]/x[...,2],float(cam['h'])/2+s['F'][:,None]*x[...,1]/x[...,2]],-1)
            return np.nanmedian(np.nanmedian(np.where(vis,np.linalg.norm(u[:,C2M]-k2[...,:2],axis=-1),np.nan),1))
        def rep(n,X):
            W=(X*TO_UP)@Rf.T; tn,ff,K=realtime(W,fr,tb); c_=com(K); so=K[:,SO]; low=lp(so[...,1].min(1),60.,1.)
            cc=c_-np.stack([0*low,low,0*low],1); a=np.gradient(np.gradient(lp(cc,60.,3),1/60,axis=0),1/60,axis=0); z=[]
            ac=np.gradient(np.gradient(lp(cc,60.,6),1/60,axis=0),1/60,axis=0)
            for i in range(5,len(K)-5):
                f=max(1+a[i,1]/G,.2); p=cc[i,[0,2]]-cc[i,1]*a[i,[0,2]]/(G*f); h=so[i,:,1]-so[i,:,1].min(); m=h<.05
                if h[:3].min()<.05 and h[3:].min()<.05: m[:]=True
                Q=so[i][m][:,[0,2]]; Q=Q if len(Q)>1 else so[i][:,[0,2]]; z.append(outside(p,Q))
            z=np.array(z); fh=np.hypot(ac[:,0],ac[:,2])/G; fz=np.maximum(1+ac[:,1]/G,.1)
            ft=np.stack([W[:,[17,15]].mean(1),W[:,[20,18]].mean(1)],1); v=np.linalg.norm(np.gradient(ft,tt,axis=0),axis=-1)[con]
            print(f'   {n:36s} video {px(X):5.1f} px | needed foot force point >10 cm outside feet {np.mean(z>.1):.0%}, >20 cm {np.mean(z>.2):.0%} | sideways push > weight {np.mean(fh>fz):.0%} | planted foot speed median {np.median(v):.2f} m/s')
        print(key,w); rep('as is (camera motion removed)',X)
        pel=X[:,[9,10]].mean(1); r=np.linalg.norm(pel,axis=1); ray=pel/r[:,None]; un=np.arange(tt[0],tt[-1],1/60)
        for fc in (3,2,1):
            rs=np.interp(tt,un,lp(np.interp(un,tt,r)[:,None],60.,fc)[:,0]); rep(f'distance to camera smoothed {fc} Hz',X+((rs-r)[:,None]*ray)[:,None])
        # slack of the CoM inside the support: how wrong may the lean be before balance notices
        W=(X*TO_UP)@Rf.T; tn,ff,K=realtime(W,fr,tb); c_=lp(com(K),60.,1); so=lp(K[:,SO].reshape(len(K),-1),60.,1).reshape(len(K),6,3); dep=Rf@np.array([0,0,-1.]); dep[1]=0; dep/=np.linalg.norm(dep)
        sl=[]
        for i in range(5,len(K)-5):
            Q=so[i][:,[0,2]]; H=ConvexHull(Q).equations; p=c_[i,[0,2]]; h=c_[i,1]-so[i,:,1].min(); e=H[:,:2]@dep[[0,2]]; g=-(H[:,:2]@p+H[:,2])
            if (g<0).any(): sl.append((0,0));continue
            up=min(g[e>1e-9]/e[e>1e-9]); dn=min(g[e<-1e-9]/-e[e<-1e-9]); sl.append((np.degrees(np.arctan(up/h)),np.degrees(np.arctan(dn/h))))
        sl=np.array(sl); print('   lean toward/away from camera unnoticed by balance: median +%.0f / -%.0f deg; CoM already outside in %.0f%%'%(*np.median(sl[sl[:,0]>0],0),100*np.mean(sl[:,0]==0)))
        print('   image contacts: double support %.0f%%, none %.0f%%'%(100*con.all(1).mean(),100*(~con.any(1)).mean()))
        if key=='T':
            g=np.load(D+f'gvhmr_{w}.npz'); sc=g['static_conf']; ix={f:i for i,f in enumerate(fr)}; a,b=zip(*[(i,ix[f]) for i,f in enumerate(g['frames']) if f in ix]); a,b=list(a),list(b)
            gc=np.stack([sc[a][:,[0,1]].max(1)>.5,sc[a][:,[2,3]].max(1)>.5],1) if sc.max()<=1 and sc.min()>=0 else np.stack([sc[a][:,[0,1]].max(1)>0,sc[a][:,[2,3]].max(1)>0],1)
            print('   GVHMR contacts: double %.0f%%, none %.0f%%; agreement per foot with image contacts %.0f%%; range %.2f..%.2f'%(100*gc.all(1).mean(),100*(~gc.any(1)).mean(),100*np.mean(gc==con[b]),sc.min(),sc.max()))
