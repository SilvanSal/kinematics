from tyson import *
D,cam,g,mhr,H=load(395,410); f64=torch.float64; s=ShotFit(D,Camera(*cam,"cpu",f64),60.,mhr,H,"cpu",f64,w=dict(sam2d=2.,cpose=.5)); s.reassociate(s.uv3[:,COCO]); s.pin(5,0,21,(1230.,190.)); s.contact(6,0,23,1,(0,3,4),.17); s.distrust(4,7,0,[8,21,23]); s.stretched(6,0); torch.manual_seed(0); x=s.x+.02*torch.randn_like(s.x); sc=s.sc
_,L,B,_,_=s.system(x,sc); v=torch.randn_like(x); F=lambda x:s.terms(s.points(x,sc),x,sc,False)[0]; e=1e-6; print("fd",(F(x+e*v)-F(x-e*v))/2/e,"an",2*float((B[5]*v.view(s.T,-1)).sum()),"hard",float(L["hard"]),"speed",float(L["speed"]))
