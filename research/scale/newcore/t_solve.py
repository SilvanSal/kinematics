import torch; from solve import *
torch.manual_seed(0); T,p,b=37,9,5
G=torch.randn(T*3,T*p+b,dtype=torch.float64)*0
rows=[]
for i in range(T-2):
    J=torch.randn(8,3*p,dtype=torch.float64); z=torch.zeros(8,T*p+b,dtype=torch.float64); z[:,i*p:(i+3)*p]=J; z[:,T*p:]=torch.randn(8,b,dtype=torch.float64); rows.append(z)
G=torch.cat(rows); H=G.T@G+.5*torch.eye(T*p+b,dtype=torch.float64); n=T*p; g=torch.randn(n+b,dtype=torch.float64)
B=lambda i,j:H[i*p:(i+1)*p,j*p:(j+1)*p]
D=torch.stack([B(i,i) for i in range(T)]);E=torch.stack([B(i,i+1) for i in range(T-1)]);F=torch.stack([B(i,i+2) for i in range(T-2)]);C=H[:n,n:].reshape(T,p,b)
x,s,Sg=arrow(D,E,F,C,H[n:,n:],g[:n].reshape(T,p),g[n:],0.,torch.zeros(T,p,dtype=torch.float64),torch.zeros(b,dtype=torch.float64),True)
ref=-torch.linalg.solve(H,g); print("solve err",float((torch.cat([x.flatten(),s])-ref).abs().max())); Hi=torch.linalg.inv(H); print("cov err",max(float((Sg[i]-Hi[i*p:(i+1)*p,i*p:(i+1)*p]).abs().max()) for i in range(T)))
