"""Independent-seed PM10 revision experiment. Test data are used only by evaluate()."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse, hashlib, json, math, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
GPU=os.environ.setdefault('CUDA_VISIBLE_DEVICES', '0')
GRID=[.001,.01,.1,1.,10.]
PILOT=[4100,4101]; CAL=[4200,4201,4202,4203]; FINAL=list(range(4300,4316))
ARMS=['mse','kl','smooth','both']; SCALES=[.98,1.,1.02]
class MLP(nn.Module):
 def __init__(self):
  super().__init__();self.fc1=nn.Linear(4865,128);self.fc2=nn.Linear(128,64);self.head=nn.Linear(64,4)
 def forward(self,x):return self.head(F.relu(self.fc2(F.relu(self.fc1(x.flatten(1))))))
def loss(s,y,lam,beta):
 lp=F.log_softmax(y/3,1);lq=F.log_softmax(s/3,1)
 return F.mse_loss(s,y)+lam*9*(lp.exp()*(lp-lq)).sum(1).mean()+beta*torch.diff(s,dim=1).square().mean()
def save(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix(p.suffix+'.tmp');q.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n');q.replace(p)
def read(p):return json.loads(Path(p).read_text())
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for c in iter(lambda:f.read(8388608),b''):h.update(c)
 return h.hexdigest()
def ah(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def mh(m):return ah(np.concatenate([v.detach().cpu().numpy().reshape(-1) for v in m.state_dict().values()]))
def rmse(p,y):return float(np.sqrt(np.mean((np.asarray(p,dtype=np.float64)-np.asarray(y,dtype=np.float64))**2)))
def freeze(p,v):
 if Path(p).exists():assert read(p)==v,f'Frozen artifact differs: {p}'
 else:save(p,v)
def load_data(args,lead,test=False):
 raw=np.load(args.cache/'X.npy',mmap_mode='r').reshape(-1,5,973);y=np.load(args.cache/'Y4.npy');n=min(len(y),len(raw)-17);rows=np.arange(n);shift=14-lead
 for h in range(4):assert np.array_equal(y[:n,h],raw[rows+14+h,-1,491])
 tr=np.arange(15684);va=np.arange(15705,20919);te=np.arange(20940,26153)
 assert n>te[-1] and tr[-1]+21<va[0]+shift and va[-1]+21<te[0]+shift
 end=n if test else int(va[-1])+1
 x=np.array(raw[rows[:end]+shift],dtype=np.float32);mu=x[tr].mean((0,1),dtype=np.float64);sd=x[tr].std((0,1),dtype=np.float64);sd[sd<1e-8]=1
 ym=float(y[tr].mean(dtype=np.float64));ys=float(y[tr].std(dtype=np.float64))
 meta=dict(input_shift=shift,verified_rows=n,forecast_offsets=list(range(lead,lead+4)),feature_mean_sha256=ah(mu),feature_std_sha256=ah(sd),target_mean=ym,target_std=ys,train_rows=len(tr),val_rows=len(va),test_rows=len(te),source_inputs=sha(args.cache/'X.npy'),source_observations=sha(args.cache/'Y4.npy'))
 old=read(args.old/f'lead{lead}/preprocessing.json')
 for k,v in meta.items():assert old[k]==v,(k,v,old[k])
 freeze(args.out/f'lead{lead}/preprocessing.json',meta)
 persistence=np.repeat(x[te,-1,491,None],4,axis=1) if test else None
 x=(x-mu.astype(np.float32))/sd.astype(np.float32)
 return dict(x=torch.tensor(x,device='cuda'),y=torch.tensor((y[:end]-ym)/ys,device='cuda'),raw=y[:end],train=tr,val=va,test=te if test else None,ym=ym,ys=ys,persistence=persistence)
@torch.no_grad()
def predict(m,d,ids):
 m.eval();return torch.cat([m(d['x'][b]) for b in np.array_split(ids,math.ceil(len(ids)/512))]).cpu().numpy()*d['ys']+d['ym']
def fit(args,d,lead,phase,seed,lam=0.,beta=0.,goals=None):
 assert not (args.out/'test_release.json').exists()
 dest=args.out/f'lead{lead}'/phase/f's{seed}_l{lam:g}_b{beta:g}';dest.mkdir(parents=True,exist_ok=True)
 cfg=dict(lead=lead,phase=phase,seed=seed,lam=lam,beta=beta,goals=goals,code_sha256=sha(__file__))
 if (dest/'complete.json').exists():
  r=read(dest/'complete.json');assert r['config']==cfg;return r
 torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);m=MLP().cuda();assert sum(p.numel() for p in m.parameters())==631364
 initial=mh(m);opt=torch.optim.Adam(m.parameters(),lr=.001);gen=torch.Generator().manual_seed(10000+seed);sampler=hashlib.sha256();hist=[];best=float('inf');hits={};step=0;start=time.time()
 def record():
  nonlocal best
  p=predict(m,d,d['val']);v=rmse(p,d['raw'][d['val']]);hist.append(dict(step=step,validation_rmse=v))
  if v<best:
   best=v;torch.save(m.state_dict(),dest/'best.pt');np.savez_compressed(dest/'best_validation.npz',predictions=p,rows=d['val']);save(dest/'selection.json',dict(step=step,validation_rmse=v))
  if goals and step>=3:
   for key,threshold in goals.items():
    if key not in hits and max(r['validation_rmse'] for r in hist[-3:])<=threshold:
     hits[key]=dict(step=step,threshold=threshold,validation_rmse=v)
     torch.save(m.state_dict(),dest/f'threshold_{key}.pt');np.savez_compressed(dest/f'threshold_{key}_validation.npz',predictions=p,rows=d['val'])
 record()
 for epoch in range(30):
  order=d['train'][torch.randperm(len(d['train']),generator=gen).numpy()];sampler.update(order.tobytes())
  for off in range(0,len(order),256):
   ids=order[off:off+256];m.train();z=loss(m(d['x'][ids]),d['y'][ids],lam,beta);assert torch.isfinite(z)
   opt.zero_grad(set_to_none=True);z.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),5);opt.step();step+=1;record()
  save(dest/'history.json',hist);save(args.out/'progress.json',dict(lead=lead,phase=phase,seed=seed,lam=lam,beta=beta,epoch=epoch+1,elapsed_seconds=time.time()-start))
 assert step==1860
 r=dict(config=cfg,path=str(dest),initial_sha256=initial,sampler_sha256=sampler.hexdigest(),best=read(dest/'selection.json'),threshold_hits=hits,elapsed_seconds=time.time()-start,checkpoints={p.name:sha(p) for p in dest.glob('*.pt')})
 save(dest/'complete.json',r);print('COMPLETE',lead,phase,seed,lam,beta,round(best,5),round(r['elapsed_seconds'],1),flush=True)
 del m,opt;torch.cuda.empty_cache();return r

def train(args):
 registry=[]
 for lead in [4,8]:
  d=load_data(args,lead);choices={};scores={}
  for arm in ['kl','smooth']:
   scores[arm]={}
   for w in GRID:
    rr=[fit(args,d,lead,'pilot',s,w if arm=='kl' else 0,w if arm=='smooth' else 0) for s in PILOT]
    scores[arm][str(w)]=float(np.mean([r['best']['validation_rmse'] for r in rr]))
   choices[arm]=min(GRID,key=lambda w:(scores[arm][str(w)],w))
   if choices[arm]==10:
    rr=[fit(args,d,lead,'edge_diagnostic',s,100. if arm=='kl' else 0,100. if arm=='smooth' else 0) for s in PILOT]
    scores[arm]['100.0_diagnostic']=float(np.mean([r['best']['validation_rmse'] for r in rr]))
  freeze(args.out/f'lead{lead}/choices.json',dict(choices=choices,scores=scores,rule='separate equal-budget single-penalty selection; same coefficients in combined arm; 100 diagnostic is not used for primary selection'))
  cal=[fit(args,d,lead,'calibration',s) for s in CAL];mins=[]
  for r in cal:
   h=read(Path(r['path'])/'history.json')[1:];v=np.array([z['validation_rmse'] for z in h]);mins.append(float(np.min(np.maximum.reduce([v[:-2],v[1:-1],v[2:]]))))
  threshold=max(mins);goals={f'{scale:.2f}':threshold*scale for scale in SCALES}
  freeze(args.out/f'lead{lead}/goals.json',dict(calibration_seeds=CAL,calibration_minima=mins,goals=goals))
  for seed in FINAL:
   rr=[]
   for arm in ARMS:
    r=fit(args,d,lead,'final',seed,choices['kl'] if arm in ['kl','both'] else 0,choices['smooth'] if arm in ['smooth','both'] else 0,goals);r=dict(r,arm=arm);rr.append(r);registry.append(r)
   assert len({r['initial_sha256'] for r in rr})==1 and len({r['sampler_sha256'] for r in rr})==1
  del d;torch.cuda.empty_cache()
 freeze(args.out/'registry.json',registry);freeze(args.out/'test_release.json',dict(registry_sha256=sha(args.out/'registry.json'),code_sha256=sha(__file__)))

def evaluate(args):
 lock=read(args.out/'test_release.json');assert lock['code_sha256']==sha(__file__) and lock['registry_sha256']==sha(args.out/'registry.json');registry=read(args.out/'registry.json');results=[]
 for lead in [4,8]:
  d=load_data(args,lead,True);yy=d['raw'][d['test']]
  np.savez_compressed(args.out/f'lead{lead}/persistence.npz',predictions=d['persistence'],observations=yy,rows=d['test'])
  for r in registry:
   if r['config']['lead']!=lead:continue
   dest=Path(r['path']);m=MLP().cuda()
   for name,h in r['checkpoints'].items():
    assert sha(dest/name)==h;m.load_state_dict(torch.load(dest/name,weights_only=True,map_location='cuda'))
    key=Path(name).stem;vp=predict(m,d,d['val']);assert np.array_equal(vp,np.load(dest/f'{key}_validation.npz')['predictions'])
    pred=predict(m,d,d['test']);np.savez_compressed(dest/f'{key}_test.npz',predictions=pred,observations=yy,rows=d['test'])
    results.append(dict(lead=lead,seed=r['config']['seed'],arm=r['arm'],checkpoint=key,rmse=rmse(pred,yy),mae=float(np.abs(pred.astype(float)-yy).mean()),step=r['best']['step'] if key=='best' else r['threshold_hits'][key[len('threshold_'):]]['step'],path=str(dest/f'{key}_test.npz')))
   del m
  del d;torch.cuda.empty_cache()
 save(args.out/'test_metrics.json',results)

def main():
 p=argparse.ArgumentParser();p.add_argument('phase',choices=['train','test','all']);p.add_argument('--cache',type=Path,required=True);p.add_argument('--old',type=Path,required=True);p.add_argument('--out',type=Path,required=True);args=p.parse_args()
 assert os.environ.get('CUDA_VISIBLE_DEVICES')==GPU
 assert torch.cuda.device_count()==1 and 'RTX 6000 Ada' in torch.cuda.get_device_name(0)
 torch.set_num_threads(4);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False;torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.cuda.set_per_process_memory_fraction(.30)
 args.out.mkdir(parents=True,exist_ok=True);freeze(args.out/'protocol.json',dict(grid=GRID,pilot=PILOT,calibration=CAL,final=FINAL,arms=ARMS,scales=SCALES,eval_every=1,steps=1860,gpu=GPU,torch=torch.__version__,code_sha256=sha(__file__)))
 if args.phase in ['train','all']:train(args)
 if args.phase in ['test','all']:evaluate(args)
if __name__=='__main__':main()
