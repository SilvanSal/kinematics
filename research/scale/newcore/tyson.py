import sys,os,pickle,numpy as np,torch
HERE=os.path.dirname(os.path.abspath(__file__)); PR=HERE+r"\..\..\precision"
sys.path[:0]=[HERE]; sys.path.append(r"C:\Users\Admin\Documents\Programming\Movement_Analysis\third_party\sam-3d-body")
from fit import *
import init
HT={10:1.816,9:1.88}
def models(): return torch.jit.load(PR+r"\mhr_cpu.pt",map_location="cpu"),torch.load(HERE+r"\..\head.pt")
def load(lo=62,hi=479,raw=None):
    z=pickle.load(open(HERE+"/tyson_in.pkl","rb")); m=(z["grid"]>=lo)&(z["grid"]<=hi); mhr,H=models(); g=z["grid"][m]; cam=(z["f"][m],z["R"][m],z["C"],np.array([960.,540.]))
    return [init.from_sam((raw or z["raw"])[t],z["kp"][t],g,cam[0],cam[1],cam[2],cam[3],(1920,1080),HT[t],mhr,H) for t in (10,9)],cam,g,mhr,H
