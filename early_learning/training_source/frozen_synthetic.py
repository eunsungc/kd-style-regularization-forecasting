"""Frozen same-observation synthetic experiment; no independent teacher/target blend.
The clean analytic solution is simulator truth. It is not a teacher input to NN loss.
Train checkpoint selection uses noisy validation only. Clean validation is an oracle
learning-curve diagnostic, never a selection criterion. No WRF equivalence is claimed.
"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse, gc, hashlib, json, math, platform, time, shutil
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
UUID=os.environ.setdefault('CUDA_VISIBLE_DEVICES', '0')
ROOT=Path(os.environ.get('EXPERIMENT_ROOT', 'runs'), 'pm10_and_synthetic/synthetic_multiarch_results')
BANK_ROOT=Path(os.environ.get('EXPERIMENT_ROOT', 'runs'), 'pm10_and_synthetic/synthetic_results')
MODELS=['full_lstm','small_lstm','mlp']
COUNTS={'full_lstm':265345,'small_lstm':20257,'mlp':12516}
METHODS=['sup','probkl','histkl','dtw','pearson'];NOISES=[0.,.1,.25,.5];LEADS=[4,8];SEEDS=list(range(3000,3005))
CONFIG=dict(protocol='same-y multiarchitecture synthetic v1',models=MODELS,domain=2*math.pi,grid=32,modes=5,v=.4,kappa=.01,dt=.25,input_indices=list(range(5)),target_indices={'4':list(range(8,12)),'8':list(range(12,16))},input_noise_ratio=.25,label_noise_ratios=NOISES,leads=LEADS,methods=METHODS,seeds=SEEDS,independent_dataset_banks=1,split_trajectory_seeds={'train':5101,'val':5102,'test':5103},split_counts={'train':1024,'val':256,'test':1024},alpha=.1,updates=400,eval_every=4,batch_size=256,learning_rate=.001,clip_norm=5.,parameters=COUNTS,nn_fits=600,temperature=3.,histogram_bins=8,selection='minimum noisy-validation RMSE; strict improvement, earlier tie',goal='lead-specific common FULL LSTM goal: max over five sigma0 full_lstm SUP seeds of minimum rolling-three clean-validation RMSE maximum; no step0; oracle diagnostic only',same_y=True,gpu_uuid=UUID,limitations=['one independent bank; five optimization seeds are not five datasets','linear passive-scalar toy PDE, not full weather/WRF equations','clean-validation goal privileged and diagnostic only','alpha fixed .1 without pilot; no test tuning','same frozen simulated holdout bank reused; no independent dataset replication'])
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def ah(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def save(p,obj):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix(p.suffix+'.tmp');q.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n');q.replace(p)
def freeze(p,obj):
 p=Path(p)
 if p.exists():assert json.loads(p.read_text())==obj,str(p)
 else:save(p,obj)
def rmse(a,b):return float(np.sqrt(np.mean((np.asarray(a,dtype=np.float64)-np.asarray(b,dtype=np.float64))**2)))
def release_absent():assert not (ROOT/'test_release.json').exists(),'No training/selection after test release'
class LSTMStudent(nn.Module):
 def __init__(self,wide,narrow):
  super().__init__();self.e1=nn.LSTM(32,wide,batch_first=True);self.e2=nn.LSTM(wide,narrow,batch_first=True);self.d1=nn.LSTM(narrow,narrow,batch_first=True);self.d2=nn.LSTM(narrow,wide,batch_first=True);self.head=nn.Linear(wide,1)
 def forward(self,x):
  a,_=self.e1(x);a,_=self.e2(a);a=a[:,-1:,:].expand(-1,4,-1).contiguous();a,_=self.d1(a);a,_=self.d2(a);return self.head(a).squeeze(-1)
class MLPStudent(nn.Module):
 def __init__(self):
  super().__init__();self.fc1=nn.Linear(160,64);self.fc2=nn.Linear(64,32);self.head=nn.Linear(32,4)
 def forward(self,x):return self.head(F.relu(self.fc2(F.relu(self.fc1(x.flatten(1))))))
def new_model(name):
 if name=='full_lstm':return LSTMStudent(128,64)
 if name=='small_lstm':return LSTMStudent(32,16)
 if name=='mlp':return MLPStudent()
 raise ValueError(name)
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
  r=(u*v).sum(1)/torch.sqrt((u.square().sum(1)+1e-6)*(vv+1e-6));return ((1-r)*valid).sum()/valid.sum().clamp_min(1)
 raise ValueError(kind)
def objective(s,y,kind,alpha,centers):return (1-alpha)*F.mse_loss(s,y)+alpha*aux_loss(s,y,kind,centers)
def exact_profiles(amplitude,phase,times):
 # Exact periodic Fourier propagator for c_t+v*c_x=kappa*c_xx.
 x=np.arange(32,dtype=np.float64)*2*np.pi/32;k=np.arange(1,6,dtype=np.float64)
 angles=k[None,None,None,:]*(x[None,None,:,None]-.4*np.asarray(times)[None,:,None,None])+phase[:,None,None,:]
 decay=np.exp(-.01*np.asarray(times)[None,:,None]*k[None,None,:]**2)
 return 30+np.sum(amplitude[:,None,None,:]*decay[:,:,None,:]*np.cos(angles),axis=-1)
def prepare():
 release_absent();ROOT.mkdir(parents=True,exist_ok=True);freeze(ROOT/'config.json',CONFIG);freeze(ROOT/'code_manifest.json',{Path(__file__).name:sha(Path(__file__))})
 bankdir=ROOT/'banks';bankdir.mkdir(exist_ok=True)
 if (ROOT/'bank_manifest.json').exists():
  manifest=json.loads((ROOT/'bank_manifest.json').read_text())
  for name,digest in manifest['files'].items():assert sha(bankdir/name)==digest
  assert sha(ROOT/'input_scalers.npz')==manifest['input_scalers_sha256']
  return
 assert BANK_ROOT.resolve()!=ROOT.resolve() and (BANK_ROOT/'bank_manifest.json').exists(),'Existing frozen source bank required'
 manifest=json.loads((BANK_ROOT/'bank_manifest.json').read_text())
 for name,digest in manifest['files'].items():
  src=BANK_ROOT/'banks'/name;assert sha(src)==digest;shutil.copy2(src,bankdir/name);assert sha(bankdir/name)==digest
 assert sha(BANK_ROOT/'input_scalers.npz')==manifest['input_scalers_sha256'];shutil.copy2(BANK_ROOT/'input_scalers.npz',ROOT/'input_scalers.npz')
 freeze(ROOT/'bank_manifest.json',manifest);freeze(ROOT/'bank_origin.json',dict(source_path=str(BANK_ROOT),source_bank_manifest_sha256=sha(BANK_ROOT/'bank_manifest.json'),copy='byte-identical frozen data bank; no model or result imported'))

def bank(split,allow_test=False):
 assert split in ['train','val','test']
 if split=='test':assert allow_test and (ROOT/'test_release.json').exists()
 manifest=json.loads((ROOT/'bank_manifest.json').read_text());assert sha(ROOT/'input_scalers.npz')==manifest['input_scalers_sha256'];p=ROOT/'banks'/(split+'.npz');assert sha(p)==manifest['files'][p.name]
 with np.load(p) as f:return {k:f[k] for k in f.files}
def context(lead,noise,device,include_test=False):
 meta=json.loads((ROOT/'bank_manifest.json').read_text());ym=meta['target_normalization_mean'];ys=meta['target_normalization_std'];sigma=meta['label_noise_clean_train_std'][str(lead)]
 out={};splits=['train','val']+(['test'] if include_test else [])
 for split in splits:
  b=bank(split,include_test);truth=b['clean_future'][:,lead:lead+4];obs=(truth+noise*sigma*b['label_eps'][:,lead:lead+4]).astype('float32')
  out[split]=dict(x=torch.tensor(b['x'],device=device),y=torch.tensor((obs-ym)/ys,device=device),truth=truth,observed=obs)
 y=out['train']['observed'];lo,hi=float(y.min()),float(y.max());pad=.1*(hi-lo);c=np.linspace((lo-pad-ym)/ys,(hi+pad-ym)/ys,8,dtype='float32')
 out.update(ym=ym,ys=ys,centers=torch.tensor(c,device=device),centers_numpy=c,clean_std=sigma,lead=lead,noise=noise)
 return out
@torch.no_grad()
def predict(m,b,d):
 m.eval();return torch.cat([m(x) for x in b['x'].split(256)]).cpu().numpy()*d['ys']+d['ym']
def modelhash(m):return hashlib.sha256(b''.join(v.detach().cpu().numpy().tobytes() for v in m.state_dict().values())).hexdigest()
def tag(model,lead,noise,method,seed):return f'{model}_lead{lead}_noise{noise:g}_{method}_s{seed}'
def fit(model,lead,noise,method,seed,device):
 release_absent();dest=ROOT/'nn'/tag(model,lead,noise,method,seed);cfg=dict(model=model,parameters=COUNTS[model],lead=lead,noise=noise,method=method,seed=seed,alpha=0. if method=='sup' else .1,source_sha256=sha(Path(__file__)))
 if (dest/'complete.json').exists():
  r=json.loads((dest/'complete.json').read_text());assert r['config']==cfg;return r
 prep_start=time.perf_counter();d=context(lead,noise,device);prep_seconds=time.perf_counter()-prep_start;dest.mkdir(parents=True,exist_ok=True);torch.manual_seed(seed)
 if device.type=='cuda':torch.cuda.manual_seed_all(seed)
 m=new_model(model).to(device);assert sum(p.numel() for p in m.parameters())==COUNTS[model];initial=modelhash(m);opt=torch.optim.Adam(m.parameters(),lr=.001);gen=torch.Generator().manual_seed(10000+seed);sampler=hashlib.sha256();history=[];best=float('inf');step=0;start=time.perf_counter()
 def record():
  nonlocal best
  pred=predict(m,d['val'],d);noisy=rmse(pred,d['val']['observed']);clean=rmse(pred,d['val']['truth']);row=dict(step=step,epoch=step/4,noisy_validation_rmse=noisy,clean_validation_rmse=clean,elapsed_seconds=time.perf_counter()-start);history.append(row)
  if noisy<best:
   best=noisy;torch.save(m.state_dict(),dest/'best.pt');np.savez_compressed(dest/'best_validation.npz',predictions=pred);save(dest/'selection.json',dict(step=step,noisy_validation_rmse=noisy,clean_rmse_at_noisy_selected_checkpoint=clean))
 record()
 for epoch in range(100):
  order=torch.randperm(1024,generator=gen).numpy();sampler.update(order.tobytes())
  for off in range(0,1024,256):
   ids=order[off:off+256];m.train();p=m(d['train']['x'][ids]);loss=objective(p,d['train']['y'][ids],method,cfg['alpha'],d['centers']);assert torch.isfinite(loss);opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),5);opt.step();step+=1
   if step%4==0:record()
  if (epoch+1)%25==0:save(dest/'history.json',history)
  save(ROOT/'progress.json',dict(model=model,lead=lead,noise=noise,method=method,seed=seed,epoch=epoch+1,step=step))
 assert step==400;save(dest/'history.json',history);result=dict(config=cfg,path=str(dest),initial_sha256=initial,sampler_sha256=sampler.hexdigest(),checkpoint_sha256=sha(dest/'best.pt'),selection=json.loads((dest/'selection.json').read_text()),updates=400,elapsed_seconds=time.perf_counter()-start,target_preparation_clock_included=False,target_preparation_seconds=prep_seconds)
 save(dest/'complete.json',result);print('DONE',tag(model,lead,noise,method,seed),round(best,6),flush=True);del opt,m,d;gc.collect()
 if device.type=='cuda':torch.cuda.empty_cache()
 return result

def train(device):
 release_absent();prepare();allr=[];goals={}
 # Identical FULL LSTM sigma0 MSE reference goals across all architectures/noises.
 for lead in LEADS:
  controls=[fit('full_lstm',lead,0.,'sup',seed,device) for seed in SEEDS];allr+=controls;best3=[]
  for r in controls:
   h=json.loads((Path(r['path'])/'history.json').read_text());v=np.array([a['clean_validation_rmse'] for a in h if a['step']>0]);best3.append(float(np.min(np.maximum.reduce([v[:-2],v[1:-1],v[2:]]))))
  goals[str(lead)]=dict(reference_model='full_lstm',threshold=max(best3),control_minima=best3,diagnostic='privileged clean-validation; sigma0 FULL LSTM MSE reference; excludes step0; no checkpoint selection/test use')
 freeze(ROOT/'goals.json',goals)
 for model in MODELS:
  for lead in LEADS:
   for noise in NOISES:
    for method in METHODS:
     if model=='full_lstm' and noise==0 and method=='sup':continue
     for seed in SEEDS:allr.append(fit(model,lead,noise,method,seed,device))
 assert len(allr)==600 and len({tag(r['config']['model'],r['config']['lead'],r['config']['noise'],r['config']['method'],r['config']['seed']) for r in allr})==600
 for model in MODELS:
  for seed in SEEDS:
   group=[r for r in allr if r['config']['model']==model and r['config']['seed']==seed];assert len(group)==40 and len({r['initial_sha256'] for r in group})==1 and len({r['sampler_sha256'] for r in group})==1
 for seed in SEEDS:assert len({r['sampler_sha256'] for r in allr if r['config']['seed']==seed})==1
 freeze(ROOT/'nn_registry.json',allr);freeze(ROOT/'training_complete.json',dict(nn_fits=600,nn_registry_sha256=sha(ROOT/'nn_registry.json'),goals_sha256=sha(ROOT/'goals.json'),source_sha256=sha(Path(__file__)),config_sha256=sha(ROOT/'config.json'),bank_manifest_sha256=sha(ROOT/'bank_manifest.json'),bank_origin_sha256=sha(ROOT/'bank_origin.json')))

def release():
 meta=json.loads((ROOT/'training_complete.json').read_text());assert meta['source_sha256']==sha(Path(__file__)) and meta['config_sha256']==sha(ROOT/'config.json') and meta['bank_manifest_sha256']==sha(ROOT/'bank_manifest.json')
 for key,file in [('nn_registry_sha256','nn_registry.json'),('goals_sha256','goals.json'),('bank_origin_sha256','bank_origin.json')]:assert meta[key]==sha(ROOT/file)
 p=ROOT/'test_release.json'
 if p.exists():assert json.loads(p.read_text())['freeze']==meta
 else:
  fd=os.open(p,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
  with os.fdopen(fd,'w') as f:json.dump(dict(freeze=meta,first_release_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())),f,indent=2)
 return sha(p)
def attainment(history,goal):
 h=[r for r in history if r['step']>0];hits=[i for i in range(2,len(h)) if max(r['clean_validation_rmse'] for r in h[i-2:i+1])<=goal]
 return dict(reached=bool(hits),confirmed_step=h[hits[0]]['step'] if hits else None,confirmed_seconds=h[hits[0]]['elapsed_seconds'] if hits else None,initially_at_or_below=history[0]['clean_validation_rmse']<=goal,censored_step=400,censored_seconds=history[-1]['elapsed_seconds'],goal=goal,scope='clean-validation diagnostic; confirmation requires three consecutive checks')
def evaluate(device):
 release_sha=release();registry=json.loads((ROOT/'nn_registry.json').read_text());goals=json.loads((ROOT/'goals.json').read_text());results=[]
 for lead in LEADS:
  for noise in NOISES:
   d=context(lead,noise,device,True)
   for r in registry:
    cfg=r['config']
    if cfg['lead']!=lead or cfg['noise']!=noise:continue
    dest=Path(r['path']);assert sha(dest/'best.pt')==r['checkpoint_sha256'];m=new_model(cfg['model']).to(device);m.load_state_dict(torch.load(dest/'best.pt',weights_only=True,map_location=device));v=predict(m,d['val'],d);assert np.array_equal(v,np.load(dest/'best_validation.npz')['predictions']);pred=predict(m,d['test'],d);truth=d['test']['truth'];obs=d['test']['observed'];np.savez_compressed(dest/'test_predictions.npz',predictions=pred,truth=truth,observations=obs)
    result=dict(config=cfg,clean_rmse=rmse(pred,truth),clean_nrmse=rmse(pred,truth)/d['clean_std'],observed_rmse=rmse(pred,obs),per_lead_clean_rmse=np.sqrt(np.mean((pred.astype('float64')-truth)**2,0)).tolist(),noisy_validation_replay_exact=True,attainment=attainment(json.loads((dest/'history.json').read_text()),goals[str(lead)]['threshold']));save(dest/'test_result.json',result);results.append(result);del m
   del d;gc.collect()
   if device.type=='cuda':torch.cuda.empty_cache()
 save(ROOT/'nn_test_results.json',results);assert len(results)==600 and release_sha==sha(ROOT/'test_release.json');release();save(ROOT/'complete.json',dict(status='COMPLETE',nn_evaluations=600,source_sha256=sha(Path(__file__)),first_release_sha256=release_sha))

def setup(device):
 if device.type=='cuda':
  assert os.environ.get('CUDA_VISIBLE_DEVICES')==UUID and torch.cuda.device_count()==1 and torch.cuda.get_device_name(0)=='NVIDIA RTX 6000 Ada Generation';torch.cuda.set_per_process_memory_fraction(.30)
 torch.set_num_threads(4);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False;torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 ROOT.mkdir(parents=True,exist_ok=True);freeze(ROOT/'config.json',CONFIG);freeze(ROOT/'code_manifest.json',{Path(__file__).name:sha(Path(__file__))});save(ROOT/'environment.json',dict(host=platform.node(),python=platform.python_version(),numpy=np.__version__,torch=torch.__version__,device=str(device),gpu=torch.cuda.get_device_name(0) if device.type=='cuda' else None))
def main():
 global ROOT,BANK_ROOT
 p=argparse.ArgumentParser();p.add_argument('phase',choices=['prepare','train','evaluate']);p.add_argument('--out',type=Path,default=ROOT);p.add_argument('--bank-root',type=Path,default=BANK_ROOT);p.add_argument('--device',choices=['cpu','cuda'],default='cuda');a=p.parse_args();ROOT=a.out;BANK_ROOT=a.bank_root;device=torch.device(a.device);setup(device);{'prepare':prepare,'train':lambda:train(device),'evaluate':lambda:evaluate(device)}[a.phase]()
if __name__=='__main__':main()
