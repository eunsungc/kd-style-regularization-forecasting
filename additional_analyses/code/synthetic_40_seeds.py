"""Train the 960 fits of Supplementary Table S3 on a CPU.
usage: python3 synthetic_40_seeds.py BANK_DIR OUT_DIR   (BANK_DIR is the output of code/generate_transport.py; needs PyTorch)"""
import os,sys,json
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from train_synthetic_mlp import *
D=np.diff(np.eye(4),axis=0)
def job(j):
    l,n,a,s=j;r,b,p=fit(l,n,a,s)
    if a=='mse': r['f93']=rm(p@np.linalg.inv(np.eye(4)+BETA[l,n]*4/3*D.T@D),B['test']['clean_future'][:,l:l+4])
    return r
if __name__=='__main__':
    from multiprocessing import Pool
    J=[(l,n,a,s) for s in range(5000,5040) for l in(4,8) for n in(0.,.1,.25,.5) for a in('mse','smooth','both')]
    with Pool(4) as p: json.dump(p.map(job,J,chunksize=3),open(OUT+'synthetic_mlp_40seed_runs.json','w'))
