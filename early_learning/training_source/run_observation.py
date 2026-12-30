"""Fresh same-observation supervision. No separate teacher data or target transform."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse, gc, hashlib, json, math, platform, time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from models import new_model
UUID=os.environ.setdefault('CUDA_VISIBLE_DEVICES', '0')
MODELS=['full_lstm','small_lstm','mlp'];METHODS=['sup','probkl','histkl','dtw','pearson']
COUNTS={'full_lstm':2525101,'small_lstm':382016,'mlp':631364}
ROOT=Path(os.environ.get('EXPERIMENT_ROOT', 'runs'), 'pm10_and_synthetic/results')
CACHE=Path(os.environ.get('EXPERIMENT_ROOT', 'runs'), 'pm10_cache')
SPLIT=Path(os.environ.get('EXPERIMENT_ROOT', 'runs'), 'splits/split_indices.npz')
CONFIG=dict(models=MODELS,methods=METHODS,leads=[4,8],pilot_seeds=[1000,1001],seeds=list(range(2000,2008)),alphas=[.01,.1,.5],epochs=30,updates=1860,batch_size=256,eval_every=4,learning_rate=.001,temperature=3,histogram_bins=8,teacher='same observation y; no separate data',target_transform='none',test='previously exposed fixed cohort; retrospective comparison',gpu_uuid=UUID,pilot_fits=156,final_fits=240)
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def ah(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def save(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n');tmp.replace(p)
def freeze(p,v):
 if p.exists():assert json.loads(p.read_text())==v,str(p)
 else:save(p,v)
def rmse(a,b):return float(np.sqrt(np.mean((np.asarray(a,dtype=np.float64)-b)**2)))
def aux_loss(s,y,kind,centers):
 if kind=='sup':return s.sum()*0
 if kind=='probkl':
  ly=F.log_softmax(y/3,1);ls=F.log_softmax(s/3,1);return 9*(ly.exp()*(ly-ls)).sum(1).mean()
 if kind=='histkl':
  width=centers[1]-centers[0]
  def lp(v):return torch.logsumexp(F.log_softmax(-.5*((v[:,:,None]-centers)/width).square(),2),1)-math.log(v.shape[1])
  ly,ls=lp(y),lp(s);return (ly.exp()*(ly-ls)).sum(1).mean()
 if kind=='dtw':
  h=s.shape[1];zero=s[:,0]*0;inf=zero+float('inf');prev=[zero]+[inf]*h
  for i in range(h):
   row=[inf]
   for j in range(h):row.append((s[:,i]-y[:,j]).square()+torch.minimum(torch.minimum(prev[j+1],row[j]),prev[j]))
   prev=row
  return prev[-1].mean()/h
 if kind=='pearson':
  u=s-s.mean(1,keepdim=True);v=y-y.mean(1,keepdim=True);vv=v.square().sum(1);valid=vv/s.shape[1]>1e-6
  r=(u*v).sum(1)/torch.sqrt((u.square().sum(1)+1e-6)*(vv+1e-6))
  return ((1-r)*valid).sum()/valid.sum().clamp_min(1)
 raise ValueError(kind)
def objective(s,y,kind,alpha,centers):return (1-alpha)*F.mse_loss(s,y)+alpha*aux_loss(s,y,kind,centers)
def setup():
 assert os.environ.get('CUDA_VISIBLE_DEVICES')==UUID
 assert torch.cuda.device_count()==1
 assert torch.cuda.get_device_name(0)=='NVIDIA RTX 6000 Ada Generation'
 torch.set_num_threads(4);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
 torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 torch.cuda.set_per_process_memory_fraction(.30)
 ROOT.mkdir(parents=True,exist_ok=True);freeze(ROOT/'config.json',CONFIG)
 freeze(ROOT/'code_manifest.json',{p.name:sha(p) for p in [Path(__file__),Path(__file__).with_name('models.py')]})
 save(ROOT/'device.json',dict(host=platform.node(),gpu=torch.cuda.get_device_name(0),gpu_uuid=UUID,torch=torch.__version__,cuda=torch.version.cuda))
def data(lead,include_test=False):
 raw=np.load(CACHE/'X.npy',mmap_mode='r').reshape(-1,5,973);y=np.load(CACHE/'Y4.npy');n=min(len(y),len(raw)-17)
 rows=np.arange(n);shift=14-lead
 for h in range(4):assert np.array_equal(y[:n,h],raw[rows+14+h,-1,491])
 assert np.array_equal(y[:n-1,1:],y[1:n,:-1])
 sp=np.load(SPLIT);tr=sp['train'];va=sp['val'];te=np.arange(20940,26153)
 assert np.array_equal(tr,np.arange(15684));assert np.array_equal(va,np.arange(15705,20919))
 assert tr[-1]+21<va[0]+shift and va[-1]+21<te[0]+shift
 end=n if include_test else int(va[-1])+1
 x=np.array(raw[rows[:end]+shift],dtype=np.float32)
 mu=x[tr].mean((0,1),dtype=np.float64);sd=x[tr].std((0,1),dtype=np.float64);sd[sd<1e-8]=1
 ym=float(y[tr].mean(dtype=np.float64));ys=float(y[tr].std(dtype=np.float64));assert ys>0
 low,high=float(y[tr].min()),float(y[tr].max());pad=.1*(high-low)
 centers=np.linspace((low-pad-ym)/ys,(high+pad-ym)/ys,8,dtype=np.float32)
 out=ROOT/f'lead{lead}';out.mkdir(exist_ok=True)
 meta=dict(lead=lead,input_shift=shift,verified_rows=n,forecast_offsets=list(range(lead,lead+4)),feature_mean_sha256=ah(mu),feature_std_sha256=ah(sd),target_mean=ym,target_std=ys,centers=centers.tolist(),teacher_equals_labels=True,train_rows=len(tr),val_rows=len(va),test_rows=len(te),source_inputs=sha(CACHE/'X.npy'),source_observations=sha(CACHE/'Y4.npy'),split_sha256=sha(SPLIT),limitations=['sample steps not verified hours','upstream preprocessing unverified','test period previously examined'])
 freeze(out/'preprocessing.json',meta)
 np.savez_compressed(out/'scalers.npz',mu=mu,sd=sd,ym=ym,ys=ys,centers=centers)
 x=(x-mu.astype(np.float32))/sd.astype(np.float32)
 return dict(x=torch.tensor(x,device='cuda'),y=torch.tensor((y[:end]-ym)/ys,device='cuda'),raw_y=y[:end],ym=ym,ys=ys,centers=torch.tensor(centers,device='cuda'),train=tr,val=va,test=te if include_test else None,probe=tr[np.linspace(0,len(tr)-1,1024,dtype=int)],lead=lead,out=out)
@torch.no_grad()
def predict(m,d,ids):
 m.eval();return torch.cat([m(d['x'][b]) for b in np.array_split(ids,math.ceil(len(ids)/512))]).cpu().numpy()*d['ys']+d['ym']
def modelhash(m):return hashlib.sha256(b''.join(v.detach().cpu().numpy().tobytes() for v in m.state_dict().values())).hexdigest()
def fit(d,model,method,seed,alpha,phase):
 assert not (ROOT/'test_release.json').exists(), 'Training forbidden after final selection freeze'
 tag=f'{model}_{method}_s{seed}_a{alpha:g}';dest=d['out']/phase/tag;dest.mkdir(parents=True,exist_ok=True)
 cfg=dict(model=model,method=method,seed=seed,alpha=alpha,phase=phase,lead=d['lead'],parameters=COUNTS[model],code_sha256=sha(Path(__file__)))
 if (dest/'complete.json').exists():
  r=json.loads((dest/'complete.json').read_text());assert r['config']==cfg;return r
 torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);m=new_model(model).cuda();assert sum(p.numel() for p in m.parameters())==COUNTS[model]
 initial=modelhash(m);opt=torch.optim.Adam(m.parameters(),lr=.001);gen=torch.Generator().manual_seed(10000+seed);sampler=hashlib.sha256();hist=[];best=float('inf');step=0;start=time.time()
 def record():
  nonlocal best
  v=predict(m,d,d['val']);r=rmse(v,d['raw_y'][d['val']]);row=dict(step=step,epoch=step/62,validation_rmse=r)
  if step%62==0 or step==0:row['train_probe_rmse']=rmse(predict(m,d,d['probe']),d['raw_y'][d['probe']])
  hist.append(row)
  if r<best:best=r;torch.save(m.state_dict(),dest/'best.pt');np.savez_compressed(dest/'best_validation.npz',predictions=v,rows=d['val']);save(dest/'selection.json',dict(step=step,validation_rmse=r))
 record()
 for epoch in range(30):
  order=d['train'][torch.randperm(len(d['train']),generator=gen).numpy()];sampler.update(order.tobytes())
  for off in range(0,len(order),256):
   ids=order[off:off+256];m.train();p=m(d['x'][ids]);loss=objective(p,d['y'][ids],method,alpha,d['centers']);assert torch.isfinite(loss)
   opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),5);opt.step();step+=1
   if step%4==0:record()
  save(dest/'history.json',hist);save(ROOT/'progress.json',dict(phase=phase,lead=d['lead'],model=model,method=method,seed=seed,alpha=alpha,epoch=epoch+1,step=step,elapsed_seconds=time.time()-start))
  if (epoch+1)%10==0:print('PROGRESS',d['lead'],tag,epoch+1,round(best,4),flush=True)
 assert step==1860
 sel=json.loads((dest/'selection.json').read_text())
 r=dict(config=cfg,path=str(dest),initial_sha256=initial,sampler_sha256=sampler.hexdigest(),best_validation_rmse=best,best_step=sel['step'],checkpoint_sha256=sha(dest/'best.pt'),updates=step,elapsed_seconds=time.time()-start,test_evaluated=False)
 save(dest/'complete.json',r);print('DONE',phase,d['lead'],tag,round(best,5),flush=True)
 del opt,m;gc.collect();torch.cuda.empty_cache();return r

def pilot():
 allr=[];choices={}
 for lead in [4,8]:
  d=data(lead)
  for model in MODELS:
   for seed in CONFIG['pilot_seeds']:allr.append(fit(d,model,'sup',seed,0.,'pilot'))
   for method in METHODS[1:]:
    scores={}
    for alpha in CONFIG['alphas']:
     rr=[fit(d,model,method,seed,alpha,'pilot') for seed in CONFIG['pilot_seeds']];allr+=rr
     scores[str(alpha)]=float(np.mean([r['best_validation_rmse'] for r in rr]))
    choice=min(CONFIG['alphas'],key=lambda x:(scores[str(x)],x));choices[f'{lead}/{model}/{method}']=dict(alpha=choice,mean_best_validation_rmse=scores,rule='mean of each pilot seed best-checkpoint validation RMSE; exact tie smaller alpha')
  del d;gc.collect();torch.cuda.empty_cache()
 assert len(allr)==156;freeze(ROOT/'pilot_registry.json',allr);freeze(ROOT/'coefficients.json',choices)

def controls_and_goals():
 assert len(json.loads((ROOT/'pilot_registry.json').read_text()))==156
 assert (ROOT/'coefficients.json').exists()
 rr=[];goals={}
 for lead in [4,8]:
  d=data(lead)
  for model in MODELS:
   results=[fit(d,model,'sup',seed,0.,'final') for seed in CONFIG['seeds']];rr+=results;best3=[]
   for r in results:
    hist=json.loads((Path(r['path'])/'history.json').read_text());v=np.array([x['validation_rmse'] for x in hist if x['step']>0]);best3.append(float(np.min(np.maximum.reduce([v[:-2],v[1:-1],v[2:]]))))
   goals[f'{lead}/{model}']=dict(threshold=max(best3),per_seed_minimum_three_check_max=best3,rule='max over reference seeds of each minimum rolling-three validation maximum; excludes update0 from goal construction')
  del d;gc.collect();torch.cuda.empty_cache()
 assert len(rr)==48;freeze(ROOT/'control_registry.json',rr);freeze(ROOT/'goals.json',goals)

def final_aux():
 choices=json.loads((ROOT/'coefficients.json').read_text());allr=json.loads((ROOT/'control_registry.json').read_text());assert (ROOT/'goals.json').exists()
 for lead in [4,8]:
  d=data(lead)
  for model in MODELS:
   for method in METHODS[1:]:
    alpha=choices[f'{lead}/{model}/{method}']['alpha']
    for seed in CONFIG['seeds']:allr.append(fit(d,model,method,seed,alpha,'final'))
  del d;gc.collect();torch.cuda.empty_cache()
 assert len(allr)==240
 for lead in [4,8]:
  for model in MODELS:
   for seed in CONFIG['seeds']:
    group=[r for r in allr if r['config']['lead']==lead and r['config']['model']==model and r['config']['seed']==seed]
    assert len(group)==5 and len({r['initial_sha256'] for r in group})==1 and len({r['sampler_sha256'] for r in group})==1
 freeze(ROOT/'final_registry.json',allr)
 freeze(ROOT/'test_release.json',dict(registry_sha256=sha(ROOT/'final_registry.json'),coefficients_sha256=sha(ROOT/'coefficients.json'),goals_sha256=sha(ROOT/'goals.json'),fits=240))

def test():
 lock=json.loads((ROOT/'test_release.json').read_text());assert lock['registry_sha256']==sha(ROOT/'final_registry.json')
 assert lock['coefficients_sha256']==sha(ROOT/'coefficients.json')
 assert lock['goals_sha256']==sha(ROOT/'goals.json')
 registry=json.loads((ROOT/'final_registry.json').read_text());results=[]
 for lead in [4,8]:
  d=data(lead,True);yy=d['raw_y'][d['test']]
  for r in registry:
   if r['config']['lead']!=lead:continue
   dest=Path(r['path']);assert sha(dest/'best.pt')==r['checkpoint_sha256'];m=new_model(r['config']['model']).cuda();m.load_state_dict(torch.load(dest/'best.pt',weights_only=True,map_location='cuda'))
   v=predict(m,d,d['val']);saved=np.load(dest/'best_validation.npz')['predictions'];assert np.array_equal(v,saved)
   pred=predict(m,d,d['test']);err=pred.astype(np.float64)-yy
   np.savez_compressed(dest/'test_predictions.npz',predictions=pred,observations=yy,rows=d['test'])
   result=dict(config=r['config'],path=r['path'],rmse=rmse(pred,yy),mae=float(np.abs(err).mean()),per_lead_rmse=np.sqrt(np.mean(err**2,0)).tolist(),per_lead_mae=np.abs(err).mean(0).tolist(),validation_replay_exact=True)
   save(dest/'test_result.json',result);results.append(result);del m
  del d;gc.collect();torch.cuda.empty_cache()
 assert len(results)==240;save(ROOT/'test_results.json',results);save(ROOT/'complete.json',dict(pilot_fits=156,final_fits=240,test_evaluations=240,source_sha256=sha(Path(__file__)),status='COMPLETE'))
if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['pilot','controls','final','test']);args=parser.parse_args();setup();{'pilot':pilot,'controls':controls_and_goals,'final':final_aux,'test':test}[args.phase]()
