import sys,os,pickle,json,numpy as np
sys.dont_write_bytecode=True
P=r'C:\Users\Admin\Documents\Programming\Movement_Analysis'; sys.path.insert(0,P)
from scipy.signal import butter,filtfilt
G=9.81
def com(k):
    m=lambda a,b,f:k[:,a]+(k[:,b]-k[:,a])*f
    hip=(k[:,9]+k[:,10])/2; sh=(k[:,5]+k[:,6])/2; head=(k[:,3]+k[:,4])/2
    s=[(.0694,head),(.4346,sh+(hip-sh)*.50)]
    for a in ((5,7),(6,8)): s.append((.0271,m(*a,.577)))
    for a in ((7,62),(8,41)): s.append((.0162,m(*a,.457)))
    for a in (62,41): s.append((.0061+.0035,k[:,a]))           # hand + glove
    for a in ((9,11),(10,12)): s.append((.1416,m(*a,.41)))
    for a in ((11,13),(12,14)): s.append((.0433,m(*a,.446)))
    for a in ((17,15),(20,18)): s.append((.0137,m(*a,.44)))
    w=sum(x[0] for x in s); return sum(x[0]*x[1] for x in s)/w
def lp(x,fs,fc=6): b,a=butter(2,fc/(fs/2)); return filtfilt(b,a,x,axis=0,padlen=min(30,len(x)-2))
def seg_pt(p,a,b):
    d=b-a; t=np.clip(((p-a)@d)/max(d@d,1e-9),0,1); return np.linalg.norm(p-a-t*d)
from scipy.spatial import ConvexHull
def outside(p,pts):
    """distance of p outside the convex hull (0 inside)"""
    if len(pts)<3: return min(np.linalg.norm(p-q) for q in pts)
    try: h=ConvexHull(pts)
    except Exception: return min(np.linalg.norm(p-q) for q in pts)
    if (h.equations[:,:2]@p+h.equations[:,2]<=0).all(): return 0.
    v=pts[h.vertices]; return min(seg_pt(p,v[i],v[(i+1)%len(v)]) for i in range(len(v)))
SO=[17,15,16,20,18,19]
def realtime(k,frames,tb,fps=60.):
    fr=np.arange(frames[0],frames[-1]+1)
    if tb.get('curve'):
        c=np.interp(fr,np.arange(len(tb['curve']))*tb['curve_every'],tb['curve'])
    else: c=np.ones(len(fr))
    t=np.cumsum(1/(fps*c)); tf=np.interp(frames,fr,t)
    tn=np.arange(tf[0],tf[-1],1/60.)
    K=k.reshape(len(k),-1); out=np.stack([np.interp(tn,tf,K[:,i]) for i in range(K.shape[1])],1)
    return tn,np.interp(tn,tf,frames),out.reshape(len(tn),-1,3)
def analyse(k,fs=60.,name='',near=.05,rel_floor=False):
    c=lp(com(k),fs); v=np.gradient(c,1/fs,axis=0); a=np.gradient(v,1/fs,axis=0)
    fz=1+a[:,1]/G; fh=np.linalg.norm(a[:,[0,2]],axis=1)/G
    sole=lp(k[:,SO].reshape(len(k),-1),fs,12).reshape(len(k),6,3); h=sole[...,1]
    low=h.min(1); ref=low if rel_floor else np.minimum(low,0)*0
    air=(h.min(1)-ref)>.03
    need=np.sqrt(fz**2+fh**2)               # external force needed, body weights
    n=len(k); st=np.zeros(n); zm=np.zeros(n)
    for i in range(n):
        sel=(h[i]-(low[i]))<near
        if (h[i,:3].min()-low[i])<near and (h[i,3:].min()-low[i])<near: sel=np.ones(6,bool)
        pts=sole[i][sel][:,[0,2]]
        if len(pts)<2: pts=sole[i][:3 if h[i,:3].min()<h[i,3:].min() else 3][:,[0,2]]
        st[i]=outside(c[i,[0,2]],pts)
        z=c[i,1]-low[i]; f=max(fz[i],.2)
        zm[i]=outside(c[i,[0,2]]-z*a[i,[0,2]]/(G*f),pts)
    e=slice(5,n-5)
    r=dict(n=n,fz_p1=np.percentile(fz[e],1),fz_p99=np.percentile(fz[e],99),
      fz_bad=np.mean((fz[e]<-.1)|(fz[e]>3.5)),slip=np.mean(fh[e]>1.0*np.maximum(fz[e],.1)),
      air=np.mean(air[e]),air_impossible=np.mean(need[e][air[e]]>.5) if air[e].any() else np.nan,
      com_out_med=np.median(st[e])*100,com_out10=np.mean(st[e]>.10),zmp_out_med=np.median(zm[e])*100,zmp_out10=np.mean(zm[e]>.10),zmp_out20=np.mean(zm[e]>.20))
    print(f"{name:34s}",' '.join(f"{a}={b:.2f}" if isinstance(b,float) else f"{a}={b}" for a,b in r.items()))
    return dict(c=c,a=a,fz=fz,fh=fh,st=st,zm=zm,air=air,need=need,sole=sole,low=low)
CL={'T':'yt_0vnOfawuQF4_5-13','A':'yt_isLkzN3d7rA'}
if __name__=='__main__':
    for key,cl in CL.items():
        D=f'{P}/out/{cl}/'; tb=json.load(open(D+'timebase.json'))
        for w in('athlete','opponent'):
            z=np.load(D+f'skeleton_{w}.npz',allow_pickle=True); fr=z['frames']; k=z['xyz']
            if key=='A': s=fr<1000; fr,k=fr[s],k[s]
            tn,ff,K=realtime(k,fr,tb); r=analyse(K,name=f'{key} final {w}')
            bad=np.where((r['zm']>.2)|(r['fz']<-.1)|(r['air']&(r['need']>.5)))[0]
            print('   flagged video frames share',len(bad)/len(K))
            if key=='T':
                g=np.load(D+f'gvhmr_{w}.npz'); J=g['joints_global']; print('   gvhmr frames',g['frames'][:4],'height range',np.ptp(J[...,1]))
        pk={'T':'cache_3d_sam3d_10_9+948.pkl','A':'cache_3d_sam3d_1_19+192.pkl'}[key]
        d=pickle.load(open(D+pk,'rb'))
        for t,s in d.items():
            fr=np.asarray(s['frames']).astype(int); k=np.asarray(s['kp3d']); 
            if key=='A': q=fr<1000; fr,k=fr[q],k[q]
            tn,ff,K=realtime(k,fr,tb); analyse(K,name=f'{key} refined (no ring/IK) {t}',rel_floor=True)
