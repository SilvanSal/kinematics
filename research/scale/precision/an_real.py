from t1 import *
S_=pickle.load(open("sam_real.pkl","rb"));K={t:kpd(t)[0] for t in(10,9)};M=pickle.load(open("masks.pkl","rb"))
def iou(a,b): return (a&b).sum()/max(1,(a|b).sum())
bones=dict(uarm=((5,7),(6,8)),farm=((7,62),(8,41)),thigh=((9,11),(10,12)),shin=((11,13),(12,14)),sho=((5,6),),hip=((9,10),))
W_={}
for c in "ABCD":
    for t in(10,9):
        fr=[f for (a,f,u) in S_ if a==c and u==t];e=[];B={b:[] for b in bones};hd=[];dd=[];near=[]
        for f in fr:
            r=S_[c,f,t];F=float(np.ravel(r["focal"])[0]);X=r["kp3d"]+r["cam_t"];uv=np.stack([W/2+F*X[:,0]/X[:,2],H/2+F*X[:,1]/X[:,2]],1)[COCO]
            Rm,Ft,_=cam(f);k=K[t].get(f)
            pm=Ft/np.linalg.norm(C-[0,1,0])
            e.append(np.where((k[:,2]>.5),np.linalg.norm(uv-k[:,:2],axis=1)/pm*100,np.nan) if k is not None else np.full(17,np.nan))
            for b,p in bones.items(): B[b].append(np.mean([np.linalg.norm(X[i]-X[j]) for i,j in p]))
            G=rayrot(center(r["kp3d"],r["cam_t"],F),F,Ft);v=(r["kp3d"]@G.T@Rm);W_[c,f,t]=v-v[[9,10]].mean(0)
            hd.append(abs(v[SO[0],1].min()-v[SO[1],1].min())*100)
            o=M[f];near.append(("box",10) in o and ("box",9) in o and (np.minimum(o["box",10][2:],o["box",9][2:])-np.maximum(o["box",10][:2],o["box",9][:2])).min()>0)
        e=np.array(e)[:,[0,3,4,5,6,7,8,9,10,13,14,15,16]];near=np.array(near)
        print(c,t,"video: all %.1f cm, touching boxes %.1f, apart %.1f, p90 %.1f, wrists %.1f"%(np.nanmedian(e),np.nanmedian(e[near]),np.nanmedian(e[~near]) if (~near).any() else np.nan,np.nanpercentile(e,90),np.nanmedian(e[:,7:9])),
          "| bone CV% "+" ".join(f"{b} {100*np.std(v)/np.mean(v):.1f}" for b,v in B.items()),"| lens-px",round(float(np.ravel(S_[c,fr[0],t]["focal"])[0])),"| sole height diff med %.1f cm"%np.median(hd))
print("pose change vs A (pelvis-centred, mm): median over body | wrists | depth part")
for c in "BCD":
    for t in(10,9):
        d=np.array([W_[c,f,t]-W_["A",f,t] for (a,f,u) in S_ if a==c and u==t]);n=np.linalg.norm(d,axis=-1)*1e3;print(c,t,"%.0f | %.0f | p90 %.0f"%(np.median(n[:,:21]),np.median(n[:,[41,62]]),np.percentile(n[:,:21],90)))
