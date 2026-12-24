from phys import *
from ma.camcomp import TO_UP
PK={'T':'cache_3d_sam3d_10_9+948.pkl','A':'cache_3d_sam3d_1_19+192.pkl'}
def stage(key):
    """refined stage with camera motion removed exactly as ma/camcomp.compensate does; returns per fighter arrays"""
    D=f'{P}/out/{CL[key]}/'; d=pickle.load(open(D+PK[key],'rb')); cam=dict(np.load(D+'camera.npz')); O={}
    for t,s in d.items():
        fr=np.asarray(s['frames']).astype(int); q=fr<(1000 if key=='A' else 9999); fr=fr[q]
        Xf=np.asarray(s['kp3d_cam'],float)[q]; z=cam['zoom'][fr]; R=cam['R'][fr]
        dz=np.asarray(s['cam_t'],float)[q][:,2]*(z-1)
        X=np.einsum('nij,nkj->nki',R,Xf+np.stack([0*dz,0*dz,dz],1)[:,None])
        O[t]=dict(fr=fr,X=X,Xf=Xf,k2=np.asarray(s['kp2d'],float)[q],R=R,F=float(cam['focal'])*z,F0=np.ravel(s['focal'])[q].astype(float))
    return D,cam,O
