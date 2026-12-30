"""Train the 160 evaluation fits and 32 calibration fits of the synthetic MLP study on a CPU.
usage: python3 train_synthetic_mlp.py BANK_DIR OUT_DIR   (BANK_DIR is the output of code/generate_transport.py; needs PyTorch)"""
import sys,json,numpy as np,torch
from torch import nn; from torch.nn import functional as F
torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
BK=sys.argv[1].rstrip('/')+'/'; OUT=sys.argv[2].rstrip('/')+'/'
SC=np.load(BK+'scalers.npz'); ym,ys=float(SC['ym']),float(SC['ys'])
B={s:dict(np.load(BK+f'{s}.npz')) for s in('train','val','test')}
class MLP(nn.Module):
    def __init__(s): super().__init__(); s.fc1=nn.Linear(160,64); s.fc2=nn.Linear(64,32); s.head=nn.Linear(32,4)
    def forward(s,x): return s.head(F.relu(s.fc2(F.relu(s.fc1(x.flatten(1))))))
def rm(a,b): return float(np.sqrt(np.mean((a.astype(float)-b.astype(float))**2)))
BETA={(4,0.):.01,(4,.1):.01,(4,.25):.1,(4,.5):.1,(8,0.):.001,(8,.1):.1,(8,.25):.1,(8,.5):1.}
def fit(lead,noise,arm,seed,want=False):
    sg=float(SC[f'lead{lead}_clean_sd']); d={}
    for s,b in B.items():
        t=b['clean_future'][:,lead:lead+4]; o=(t+noise*sg*b['label_eps'][:,lead:lead+4]).astype('float32')
        d[s]=(torch.tensor(b['x']),torch.tensor((o-ym)/ys).float(),t,o)
    lam=.1 if arm in('kl','both') else 0.; be=BETA[lead,noise] if arm in('smooth','both') else 0.
    torch.manual_seed(seed); m=MLP(); opt=torch.optim.Adam(m.parameters(),lr=.001); g=torch.Generator().manual_seed(10000+seed)
    @torch.no_grad()
    def P(s): return m(d[s][0]).numpy()*ys+ym
    hist=[];cl=[];best=1e9;bp=None;p93=None;step=0
    def rec():
        nonlocal best,bp,bs
        v=rm(P('val'),d['val'][3]); hist.append(v)
        if v<best: best=v;bp=P('test');bs=step
    bs=0;rec()
    for e in range(100):
        o=torch.randperm(1024,generator=g).numpy()
        for k in range(0,1024,256):
            i=o[k:k+256];s=m(d['train'][0][i]);y=d['train'][1][i];L=F.mse_loss(s,y)
            if lam:
                ly=F.log_softmax(y/3,1);ls=F.log_softmax(s/3,1);L=L+lam*9*(ly.exp()*(ly-ls)).sum(1).mean()
            if be: L=L+be*torch.diff(s,dim=1).square().mean()
            opt.zero_grad(set_to_none=True);L.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),5);opt.step();step+=1
            if step in(93,400): cl.append(rm(P('test'),d['test'][2]))
            if step==93:p93=P('test')
            if step%4==0:rec()
    return dict(lead=lead,noise=noise,arm=arm,seed=seed,hist=hist,c93=cl[0],c400=cl[1],best_step=bs,clean=rm(bp,d['test'][2]),noisy=rm(bp,d['test'][3])),bp,p93
if __name__=='__main__':
    from multiprocessing import Pool
    J=[(l,n,a,s) for l in(4,8) for n in(0.,.1,.25,.5) for a in('mse','kl','smooth','both') for s in range(3000,3005)]
    J+=[(l,n,'mse',s) for l in(4,8) for n in(0.,.1,.25,.5) for s in range(3200,3204)]
    with Pool(4) as p: R=p.starmap(fit,J,chunksize=2)
    json.dump([r[0] for r in R],open(OUT+'synthetic_mlp_runs.json','w'))
    np.savez_compressed(OUT+'synthetic_mlp_predictions.npz',best=np.array([r[1] for r in R]),p93=np.array([r[2] for r in R]))
