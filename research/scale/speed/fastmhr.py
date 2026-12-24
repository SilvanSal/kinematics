"""Keypoints of MHR without the 18,439-vertex mesh: only the vertices the 70 keypoints (and markers) read."""
import torch, roma
def rot(q,v):   # q xyzw
    u,w=q[...,:3],q[...,3:4]
    t=2*torch.linalg.cross(u,v,dim=-1)
    return v+w*t+torch.linalg.cross(u,t,dim=-1)
class FastKP:
    def __init__(s,head,shape,extra_vertices=None,correctives=True,thr=0.0):
        m=head.mhr; s.head=head; s.m=m; dev=head.keypoint_mapping.device
        ct=m.character_torch
        KM=head.keypoint_mapping[:70].float()
        nV=18439
        used=(KM[:,:nV].abs()>thr).any(0)
        if extra_vertices is not None: used[extra_vertices]=True
        s.vi=torch.nonzero(used)[:,0]
        s.kv=KM[:,:nV][:,s.vi]; s.kj=KM[:,nV:]
        s.extra=None
        if extra_vertices is not None:
            inv=torch.full((nV,),-1,device=dev,dtype=torch.long); inv[s.vi]=torch.arange(len(s.vi),device=dev); s.extra=inv[extra_vertices]
        b=ct.blend_shape
        s.rest=(b.base_shape[s.vi]+torch.einsum("nvd,n->vd",b.shape_vectors[:,s.vi],shape))[None]
        L=ct.linear_blend_skinning
        inv=torch.full((nV,),-1,device=dev,dtype=torch.long); inv[s.vi]=torch.arange(len(s.vi),device=dev)
        vv=inv[L.vert_indices_flattened]; k=vv>=0
        s.sv=vv[k]; s.sj=L.skin_indices_flattened[k].long(); s.sw=L.skin_weights_flattened[k][None,:,None]
        ib=L.inverse_bind_pose[s.sj]; s.it,s.iq,s.isc=ib[:,:3],ib[:,3:7],ib[:,7:]
        s.corr=correctives
        if correctives:
            pc=m.pose_correctives_model; seq=pc.pose_dirs_predictor
            l0,l2=getattr(seq,"0"),getattr(seq,"2")
            s.pc=pc
            n0=l2.weight.shape[1]
            A=torch.sparse_coo_tensor(l0.sparse_indices,l0.sparse_weight,l0.sparse_shape)
            rows=(3*s.vi[:,None]+torch.arange(3,device=dev)).reshape(-1)
            W=l2.weight[rows]
            use=(W.abs().max(0).values>0)
            s.hid=int(use.sum()); s.W=W[:,use]; s.A=A.to_dense()[use]
            s.b=None if l2.bias is None else l2.bias[rows]
    def model_params(s,grot,pose,hand,scale):
        h=s.head
        full=torch.cat([torch.zeros_like(grot),grot,pose[...,:130]],1)
        full=h.replace_hands_in_pose(full,hand)
        return torch.cat([full,h.scale_mean[None]+scale@h.scale_comps],1)
    def __call__(s,grot,pose,hand,scale,verts=False):
        mp=s.model_params(grot,pose,hand,scale)
        return s.from_params(mp,verts)
    def from_params(s,mp,verts=False):
        ct=s.m.character_torch
        jp=ct.model_parameters_to_joint_parameters(torch.cat([mp,torch.zeros(len(mp),45,device=mp.device)],1))
        st=ct.joint_parameters_to_skeleton_state(jp)
        r=s.rest.expand(len(mp),-1,-1)
        if s.corr:
            f=s.pc._pose_features_from_joint_params(jp)
            c=torch.relu(f@s.A.T)@s.W.T
            if s.b is not None: c=c+s.b
            r=r+c.reshape(len(mp),-1,3)
        p=r[:,s.sv]
        p=rot(s.iq[None].expand(len(mp),-1,-1),p*s.isc)+s.it
        sj=st[:,s.sj]
        p=rot(sj[...,3:7],p*sj[...,7:8])+sj[...,:3]
        V=torch.zeros_like(r).index_add(1,s.sv,p*s.sw)/100
        J=st[...,:3]/100
        k=torch.einsum("kv,nvd->nkd",s.kv,V)+torch.einsum("kj,njd->nkd",s.kj,J)
        return (k,J,st,V,mp) if verts else (k,J,st)
