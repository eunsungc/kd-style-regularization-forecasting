"""Four-arm direct-loss MLP ablation; no target transform, PDE, or separate teacher.
Only original noisy validation RMSE selects beta/checkpoints. Shared beta is selected
across BOTH smoothing arms and two pilot seeds. Old matched MLP MSE histories fix
condition-specific noisy-validation goals before any new fit. Test use is gated.
"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse,gc,hashlib,json,math,platform,shutil,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
UUID=os.environ.setdefault('CUDA_VISIBLE_DEVICES', '0')
ROOT=Path(os.environ.get('EXPERIMENT_ROOT', 'runs'), 'pm10_and_synthetic/mlp_factorial/synthetic_results')
BANK_ROOT=Path(os.environ.get('EXPERIMENT_ROOT', 'runs'), 'pm10_and_synthetic/synthetic_results')
OLD_ROOT=Path(os.environ.get('EXPERIMENT_ROOT', 'runs'), 'pm10_and_synthetic/synthetic_multiarch_results')
METHODS=['mse','kl','smooth','kl_smooth'];SMOOTH_ARMS=['smooth','kl_smooth'];LEADS=[4,8];NOISES=[0.,.1,.25,.5]
PILOT_SEEDS=[1000,1001];SEEDS=list(range(3000,3005));BETAS=[.001,.01,.1,1.]
CONFIG=dict(protocol='MLP direct-loss factorial ablation v1',model='mlp',parameters=12516,methods=METHODS,lambda_kl=.1,temperature=3.,beta_candidates=BETAS,shared_beta_selection='Mean best noisy validation RMSE across both smooth arms and two pilot seeds; tie lower beta',pilot_seeds=PILOT_SEEDS,final_seeds=SEEDS,leads=LEADS,noises=NOISES,pilot_fits=128,final_fits=160,updates=400,eval_every=4,batch_size=256,learning_rate=.001,clip_norm=5.,loss='MSE(s,y) + 0.1*9*KL(softmax(y/3)||softmax(s/3)) if KL arm + beta*mean((s[:,1:]-s[:,:-1])**2) if smoothing arm',normalization='unchanged frozen noisy-train-input scalers',targets='original noisy y only; no preprocessing of y',primary_goal='old matched same-MLP MSE noisy-validation max-seed min-rolling-three maximum; no step0; one goal per lead/noise',secondary_goal='old noise-free full-LSTM clean-validation goal; privileged simulation diagnostic only',checkpoint_selection='minimum noisy validation RMSE; first exact tie',gpu_uuid=UUID,scope='reused previously examined simulation bank; exploratory, not independent dataset replication')
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def save(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix(p.suffix+'.tmp');q.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n');q.replace(p)
def read(p):return json.loads(Path(p).read_text())
def freeze(p,x):
 p=Path(p)
 if p.exists():assert read(p)==x,str(p)
 else:save(p,x)
def source_sha():return sha(Path(__file__))
def require_preflight():
 p=ROOT.parent/'preflight.json';a=read(p);assert a['status']=='PASS' and a['source_sha256'][Path(__file__).name]==source_sha(),'Independent preflight source mismatch'
def release_absent():assert not (ROOT/'test_release.json').exists(),'No fitting/selection after test release'
def rmse(a,b):return float(np.sqrt(np.mean((np.asarray(a,dtype='float64')-np.asarray(b,dtype='float64'))**2)))
def independent_rmse(a,b):
 residual=(np.asarray(a,dtype='float64')-np.asarray(b,dtype='float64')).ravel();return math.sqrt(math.fsum(float(x)*float(x) for x in residual)/len(residual))
class MLPStudent(nn.Module):
 def __init__(self):
  super().__init__();self.fc1=nn.Linear(160,64);self.fc2=nn.Linear(64,32);self.head=nn.Linear(32,4)
 def forward(self,x):return self.head(F.relu(self.fc2(F.relu(self.fc1(x.flatten(1))))))
def loss_terms(s,y):
 assert s.shape==y.shape and s.ndim==2 and s.shape[1]==4
 ly=F.log_softmax(y/3,1);ls=F.log_softmax(s/3,1)
 return dict(mse=F.mse_loss(s,y),kl=9*(ly.exp()*(ly-ls)).sum(1).mean(),smooth=(s[:,1:]-s[:,:-1]).square().mean())
def objective(s,y,method,beta):
 assert method in METHODS and beta>=0
 terms=loss_terms(s,y);out=terms['mse']
 if method in ['kl','kl_smooth']:out=out+.1*terms['kl']
 if method in SMOOTH_ARMS:out=out+beta*terms['smooth']
 else:assert beta==0
 return out

def prepare():
 release_absent();ROOT.mkdir(parents=True,exist_ok=True);freeze(ROOT/'config.json',CONFIG);freeze(ROOT/'code_manifest.json',{Path(__file__).name:source_sha()})
 assert ROOT.resolve()!=BANK_ROOT.resolve() and ROOT.resolve()!=OLD_ROOT.resolve()
 manifest=read(BANK_ROOT/'bank_manifest.json');dest=ROOT/'banks';dest.mkdir(exist_ok=True)
 for name,digest in manifest['files'].items():
  src=BANK_ROOT/'banks'/name;assert sha(src)==digest
  if not (dest/name).exists():shutil.copy2(src,dest/name)
  assert sha(dest/name)==digest
 src=BANK_ROOT/'input_scalers.npz';assert sha(src)==manifest['input_scalers_sha256']
 if not (ROOT/'input_scalers.npz').exists():shutil.copy2(src,ROOT/'input_scalers.npz')
 assert sha(ROOT/'input_scalers.npz')==manifest['input_scalers_sha256'];freeze(ROOT/'bank_manifest.json',manifest)
 freeze(ROOT/'bank_origin.json',dict(root=str(BANK_ROOT),manifest_sha256=sha(BANK_ROOT/'bank_manifest.json'),copy='byte-identical frozen banks and scalers'))
 # Only old MSE validation histories define primary goals. Never use clean errors here.
 oldfreeze=read(OLD_ROOT/'training_complete.json');assert oldfreeze['nn_registry_sha256']==sha(OLD_ROOT/'nn_registry.json');registry=read(OLD_ROOT/'nn_registry.json');primary={};provenance=[]
 for lead in LEADS:
  for noise in NOISES:
   minima=[]
   for seed in SEEDS:
    item=next(r for r in registry if all(r['config'][k]==v for k,v in dict(model='mlp',lead=lead,noise=noise,method='sup',seed=seed).items()))
    p=OLD_ROOT/'nn'/Path(item['path']).name;h=read(p/'history.json');assert [x['step'] for x in h]==[0]+list(range(4,401,4))
    assert min(h,key=lambda x:(x['noisy_validation_rmse'],x['step']))['step']==item['selection']['step']
    v=np.array([x['noisy_validation_rmse'] for x in h[1:]],float);assert np.isfinite(v).all();minima.append(float(min(max(v[i:i+3]) for i in range(len(v)-2))))
    provenance.append(dict(lead=lead,noise=noise,seed=seed,path=str(p/'history.json'),history_sha256=sha(p/'history.json'),old_source_sha256=item['config']['source_sha256']))
   primary[f'{lead}/{noise:g}']=dict(threshold=max(minima),control_minima=minima,reference='old MLP MSE',metric='noisy_validation_rmse',seeds=SEEDS)
 assert oldfreeze['goals_sha256']==sha(OLD_ROOT/'goals.json')
 freeze(ROOT/'goals.json',dict(primary=primary,secondary_clean_full=read(OLD_ROOT/'goals.json'),provenance=provenance,old_registry_sha256=sha(OLD_ROOT/'nn_registry.json'),old_goals_sha256=sha(OLD_ROOT/'goals.json')))

def bank(split,allow_test=False):
 assert split in ['train','val','test']
 if split=='test':assert allow_test and (ROOT/'test_release.json').exists(),'Test bank requires frozen release'
 manifest=read(ROOT/'bank_manifest.json');p=ROOT/'banks'/(split+'.npz');assert sha(p)==manifest['files'][p.name];assert sha(ROOT/'input_scalers.npz')==manifest['input_scalers_sha256']
 with np.load(p) as f:return {k:f[k] for k in f.files}
def context(lead,noise,device,include_test=False):
 meta=read(ROOT/'bank_manifest.json');ym=meta['target_normalization_mean'];ys=meta['target_normalization_std'];sigma=meta['label_noise_clean_train_std'][str(lead)];out={}
 for split in ['train','val']+(['test'] if include_test else []):
  b=bank(split,include_test);truth=b['clean_future'][:,lead:lead+4];obs=(truth+noise*sigma*b['label_eps'][:,lead:lead+4]).astype('float32')
  out[split]=dict(x=torch.tensor(b['x'],device=device),y=torch.tensor((obs-ym)/ys,device=device),truth=truth,observed=obs)
 out.update(ym=ym,ys=ys,clean_std=sigma,lead=lead,noise=noise);return out
@torch.no_grad()
def predict(m,b,d):
 m.eval();return torch.cat([m(x) for x in b['x'].split(256)]).cpu().numpy()*d['ys']+d['ym']
def modelhash(m):return hashlib.sha256(b''.join(x.detach().cpu().numpy().tobytes() for x in m.state_dict().values())).hexdigest()
def tag(lead,noise,method,seed,beta):return f'lead{lead}_noise{noise:g}_{method}_s{seed}_b{beta:g}'
def fit(phase,lead,noise,method,seed,beta,device):
 release_absent();require_preflight();assert phase in ['pilot','final'];dest=ROOT/phase/tag(lead,noise,method,seed,beta)
 cfg=dict(phase=phase,model='mlp',parameters=12516,lead=lead,noise=noise,method=method,seed=seed,beta=beta,lambda_kl=.1 if method in ['kl','kl_smooth'] else 0.,source_sha256=source_sha())
 if (dest/'complete.json').exists():
  record=read(dest/'complete.json');assert record['config']==cfg and sha(dest/'best.pt')==record['checkpoint_sha256'];return record
 d=context(lead,noise,device);dest.mkdir(parents=True,exist_ok=True);torch.manual_seed(seed)
 if device.type=='cuda':torch.cuda.manual_seed_all(seed)
 m=MLPStudent().to(device);assert sum(p.numel() for p in m.parameters())==12516;initial=modelhash(m);old_reference=None
 if phase=='final':
  old_reference=next(r for r in read(OLD_ROOT/'nn_registry.json') if all(r['config'][k]==v for k,v in dict(model='mlp',lead=lead,noise=noise,method='sup',seed=seed).items()))
  assert initial==old_reference['initial_sha256'],'Initial weights differ from old MLP MSE'
 opt=torch.optim.Adam(m.parameters(),lr=.001);gen=torch.Generator().manual_seed(10000+seed);sampler=hashlib.sha256();history=[];best=float('inf');step=0;start=time.perf_counter()
 def record():
  nonlocal best
  pred=predict(m,d['val'],d);noisy=rmse(pred,d['val']['observed']);clean=rmse(pred,d['val']['truth']);history.append(dict(step=step,epoch=step/4,noisy_validation_rmse=noisy,clean_validation_rmse=clean,elapsed_seconds=time.perf_counter()-start))
  if noisy<best:
   best=noisy;torch.save(m.state_dict(),dest/'best.pt');np.savez_compressed(dest/'best_validation.npz',predictions=pred);save(dest/'selection.json',dict(step=step,noisy_validation_rmse=noisy,clean_rmse_at_noisy_selected_checkpoint=clean))
 record()
 for epoch in range(100):
  order=torch.randperm(1024,generator=gen).numpy();sampler.update(order.tobytes())
  for off in range(0,1024,256):
   ids=order[off:off+256];m.train();pred=m(d['train']['x'][ids]);loss=objective(pred,d['train']['y'][ids],method,beta);assert torch.isfinite(loss);opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),5);opt.step();step+=1
   if step%4==0:record()
  if (epoch+1)%25==0:save(dest/'history.json',history)
  save(ROOT/'progress.json',dict(phase=phase,lead=lead,noise=noise,method=method,beta=beta,seed=seed,epoch=epoch+1,step=step))
 assert step==400
 if old_reference is not None:assert sampler.hexdigest()==old_reference['sampler_sha256'],'Batch order differs from old MLP MSE'
 save(dest/'history.json',history)
 result=dict(config=cfg,path=str(dest),initial_sha256=initial,sampler_sha256=sampler.hexdigest(),checkpoint_sha256=sha(dest/'best.pt'),history_sha256=sha(dest/'history.json'),old_MSE_initial_sampler_match=(phase=='final'),selection=read(dest/'selection.json'),updates=400,elapsed_seconds=time.perf_counter()-start)
 save(dest/'complete.json',result);print('DONE',phase,tag(lead,noise,method,seed,beta),round(best,6),flush=True);del m,opt,d;gc.collect()
 if device.type=='cuda':torch.cuda.empty_cache()
 return result

def pilot(device):
 release_absent();prepare();records=[];choices={}
 for lead in LEADS:
  for noise in NOISES:
   scores=[]
   for beta in BETAS:
    group=[]
    for method in SMOOTH_ARMS:
     for seed in PILOT_SEEDS:group.append(fit('pilot',lead,noise,method,seed,beta,device))
    records+=group;scores.append(dict(beta=beta,mean_noisy_validation_rmse=float(np.mean([r['selection']['noisy_validation_rmse'] for r in group])),arm_seed_scores=[dict(method=r['config']['method'],seed=r['config']['seed'],score=r['selection']['noisy_validation_rmse']) for r in group]))
   selected=min(scores,key=lambda x:(x['mean_noisy_validation_rmse'],x['beta']));choices[f'{lead}/{noise:g}']=dict(beta=selected['beta'],score=selected['mean_noisy_validation_rmse'],candidates=scores,selection='same beta for both smoothing arms; original noisy validation only')
 assert len(records)==128
 for seed in PILOT_SEEDS:
  g=[r for r in records if r['config']['seed']==seed];assert len({r['initial_sha256'] for r in g})==1 and len({r['sampler_sha256'] for r in g})==1
 freeze(ROOT/'pilot_registry.json',records);freeze(ROOT/'beta_selection.json',choices)

def final(device):
 release_absent();assert (ROOT/'pilot_registry.json').exists();choices=read(ROOT/'beta_selection.json');assert len(read(ROOT/'pilot_registry.json'))==128 and len(choices)==8;records=[]
 for lead in LEADS:
  for noise in NOISES:
   for method in METHODS:
    beta=choices[f'{lead}/{noise:g}']['beta'] if method in SMOOTH_ARMS else 0.
    for seed in SEEDS:records.append(fit('final',lead,noise,method,seed,beta,device))
 assert len(records)==160
 for seed in SEEDS:
  g=[r for r in records if r['config']['seed']==seed];assert len({r['initial_sha256'] for r in g})==1 and len({r['sampler_sha256'] for r in g})==1
 freeze(ROOT/'final_registry.json',records)
 freeze(ROOT/'training_complete.json',dict(pilot_fits=128,final_fits=160,source_sha256=source_sha(),files={f:sha(ROOT/f) for f in ['config.json','code_manifest.json','bank_manifest.json','bank_origin.json','goals.json','pilot_registry.json','beta_selection.json','final_registry.json']}))
def release():
 meta=read(ROOT/'training_complete.json');assert meta['source_sha256']==source_sha()
 for name,digest in meta['files'].items():assert sha(ROOT/name)==digest
 p=ROOT/'test_release.json'
 if p.exists():assert read(p)['freeze']==meta
 else:
  fd=os.open(p,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
  with os.fdopen(fd,'w') as f:json.dump(dict(freeze=meta,first_release_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())),f,indent=2)
 return sha(p)
def attainment(history,goal,metric):
 pos=[r for r in history if r['step']>0];hits=[i for i in range(2,len(pos)) if max(x[metric] for x in pos[i-2:i+1])<=goal]
 return dict(reached=bool(hits),confirmed_step=pos[hits[0]]['step'] if hits else None,initially_at_or_below=history[0][metric]<=goal,censored_step=400,goal=goal,metric=metric,rule='three consecutive positive-update checks')
def test(device):
 digest=release();registry=read(ROOT/'final_registry.json');goals=read(ROOT/'goals.json');results=[];max_metric_error=0.
 for lead in LEADS:
  for noise in NOISES:
   d=context(lead,noise,device,True)
   for item in registry:
    c=item['config']
    if c['lead']!=lead or c['noise']!=noise:continue
    dest=Path(item['path']);assert sha(dest/'best.pt')==item['checkpoint_sha256'] and sha(dest/'history.json')==item['history_sha256']
    m=MLPStudent().to(device);m.load_state_dict(torch.load(dest/'best.pt',weights_only=True,map_location=device));v=predict(m,d['val'],d);assert np.array_equal(v,np.load(dest/'best_validation.npz')['predictions']);pred=predict(m,d['test'],d);truth=d['test']['truth'];obs=d['test']['observed'];np.savez_compressed(dest/'test_predictions.npz',predictions=pred,truth=truth,observations=obs)
    clean=rmse(pred,truth);observed=rmse(pred,obs);max_metric_error=max(max_metric_error,abs(clean-independent_rmse(pred,truth)),abs(observed-independent_rmse(pred,obs)));assert max_metric_error<1e-10
    h=read(dest/'history.json');primary=attainment(h,goals['primary'][f'{lead}/{noise:g}']['threshold'],'noisy_validation_rmse');result=dict(**c,config=c,path=str(dest),confirmed_step=primary['confirmed_step'],reached=primary['reached'],clean_rmse=clean,clean_nrmse=clean/d['clean_std'],observed_rmse=observed,per_lead_clean_rmse=np.sqrt(np.mean((pred.astype('float64')-truth.astype('float64'))**2,0)).tolist(),noisy_validation_replay_exact=True,primary_attainment=primary,secondary_clean_attainment=attainment(h,goals['secondary_clean_full'][str(lead)]['threshold'],'clean_validation_rmse'))
    save(dest/'test_result.json',result);results.append(result);del m
   del d;gc.collect()
   if device.type=='cuda':torch.cuda.empty_cache()
 assert len(results)==160;save(ROOT/'test_results.json',results);assert digest==sha(ROOT/'test_release.json');release()
 save(ROOT/'complete.json',dict(status='COMPLETE',pilot_fits=128,final_fits=160,test_evaluations=160,independent_fsum_metric_max_error=max_metric_error,source_sha256=source_sha(),first_release_sha256=digest))
def setup(device):
 if device.type=='cuda':
  assert os.environ.get('CUDA_VISIBLE_DEVICES')==UUID and torch.cuda.device_count()==1 and torch.cuda.get_device_name(0)=='NVIDIA RTX 6000 Ada Generation';torch.cuda.set_per_process_memory_fraction(.30)
 torch.set_num_threads(4);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False;torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 ROOT.mkdir(parents=True,exist_ok=True);freeze(ROOT/'config.json',CONFIG);freeze(ROOT/'code_manifest.json',{Path(__file__).name:source_sha()});save(ROOT/'environment.json',dict(host=platform.node(),python=platform.python_version(),numpy=np.__version__,torch=torch.__version__,device=str(device),gpu=torch.cuda.get_device_name(0) if device.type=='cuda' else None))
def main():
 global ROOT,BANK_ROOT,OLD_ROOT
 p=argparse.ArgumentParser();p.add_argument('phase',choices=['prepare','pilot','final','test','all']);p.add_argument('--out',type=Path,default=ROOT);p.add_argument('--bank-root',type=Path,default=BANK_ROOT);p.add_argument('--old-root',type=Path,default=OLD_ROOT);p.add_argument('--device',choices=['cpu','cuda'],default='cuda');a=p.parse_args();ROOT=a.out;BANK_ROOT=a.bank_root;OLD_ROOT=a.old_root;device=torch.device(a.device);setup(device)
 if a.phase=='all':prepare();pilot(device);final(device);test(device)
 else:{'prepare':prepare,'pilot':lambda:pilot(device),'final':lambda:final(device),'test':lambda:test(device)}[a.phase]()
if __name__=='__main__':main()
