from tyson import *
z=pickle.load(open(HERE+"/tyson_in.pkl","rb")); D,cam,g,mhr,H=load(); tr=torch.load(HERE+"/truth.pt",weights_only=False); f,R,Cc,c=cam
i0=list(g).index(394); print("columns: YOLO shR elR wrR | wrL | SAM elR wrR fistR wrL | fit elR wrR ; opponent nose")
P=lambda X,i:(lambda q:c+f[i]*q[:,:2]/q[:,2:])((X-Cc)@R[i].T)
for i in range(i0,i0+16):
    k=D[0]["kp"][i]; s=D[0]["uv3"][i]; F=P(tr["X"][0][i].numpy(),i); o=D[1]["kp"][i]; r=lambda v:"%4d,%4d"%tuple(v[:2])
    print(g[i],"Y",r(k[6]),r(k[8]),r(k[10]),"w%.2f"%k[10,2],"|",r(k[9]),"w%.2f"%k[9,2],"| S",r(s[8]),r(s[21]),r(s[23]),"|",r(s[22]),"| fit",r(F[8]),r(F[21]),r(F[23]),"| opp nose",r(o[0]),"w%.2f"%o[0,2],"mm/px %.1f"%(42000/f[i]))
