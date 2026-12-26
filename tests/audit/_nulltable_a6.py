import numpy as np
import pressure_points as pp
COLS=[f"m{j}" for j in range(6)]
def _null_values(rng,n=60,p=6,rho=0.3,df=4):
    L=np.linalg.cholesky(rho+(1-rho)*np.eye(p)); Z=rng.standard_normal((n,p))@L.T
    w=rng.chisquare(df,size=(n,1))/df; return Z/np.sqrt(w)
def _rows(n=60): return [{"domain":"abc"[i%3],"difficulty":"EMH"[(i//3)%3]} for i in range(n)]
def null_table(k,n=60):
    rng=np.random.default_rng([20261224,int(k)])
    return pp.Table(_null_values(rng,n),COLS,_rows(n),"synthetic")
