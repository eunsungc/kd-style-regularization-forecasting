"""Direct-output MLP factorial on fixed PM10 cohort; no smoothed labels/teacher.
One common beta per forecast lead is selected jointly from both smooth arms.
All final arms, including MSE, are freshly fitted with paired initialization.
"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse,gc,hashlib,json,math,platform,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
UUID=os.environ.setdefault('CUDA_VISIBLE_DEVICES', '0')
ROOT=Path(os.environ.get('EXPERIMENT_ROOT', 'runs'), 'pm10_and_synthetic/mlp_factorial/real_results')
BASELINE=Path(os.environ.get('EXPERIMENT_ROOT', 'runs'), 'pm10_and_synthetic/results')
CACHE=Path(os.environ.get('EXPERIMENT_ROOT', 'runs'), 'pm10_cache');SPLIT=Path(os.environ.get('EXPERIMENT_ROOT', 'runs'), 'splits/split_indices.npz')
ARMS=['mse','kl','smooth','kl_smooth'];BETAS=[.001,.01,.1,1.];LEADS=[4,8];SEEDS=list(range(2000,2008));PILOT_SEEDS=[1000,1001]
CONFIG=dict(protocol='direct MLP KL/output-roughness factorial v1',arms=ARMS,leads=LEADS,seeds=SEEDS,pilot_seeds=PILOT_SEEDS,betas=BETAS,lambda_=.1,temperature=3.,epochs=30,updates=1860,batch_size=256,eval_every=4,learning_rate=.001,parameters=631364,target_transform='none; train-only standardization unchanged',teacher='none; same original y in MSE and KL',roughness='mean((s[:,1:]-s[:,:-1])^2); student output only',beta_selection='one beta per lead; mean best original-validation RMSE over both smooth arms and two pilot seeds; exact tie smaller beta',pilot_fits=32,final_fits=64,primary_goal='frozen old same-MLP MSE three-check threshold',secondary_goal='frozen old Full-LSTM MSE three-check threshold',test_scope='previously exposed fixed cohort; exploratory extension',gpu_uuid=UUID)
class MLP(nn.Module):
 def __init__(self):
  super().__init__();self.fc1=nn.Linear(4865,128);self.fc2=nn.Linear(128,64);self.head=nn.Linear(64,4)
 def forward(self,x):return self.head(F.relu(self.fc2(F.relu(self.fc1(x.flatten(1))))))
def new_model():return MLP()
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def ah(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def save(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix(p.suffix+'.tmp');q.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n');q.replace(p)
def freeze(p,v):
 p=Path(p)
 if p.exists():assert json.loads(p.read_text())==v,str(p)
 else:save(p,v)
def rmse(a,b):return float(np.sqrt(np.mean((np.asarray(a,dtype=np.float64)-np.asarray(b,dtype=np.float64))**2)))
def loss_components(s,y):
 assert s.ndim==2 and s.shape==y.shape and s.shape[1]==4
 ly=F.log_softmax(y/3.,dim=1);ls=F.log_softmax(s/3.,dim=1)
 return {'mse':F.mse_loss(s,y),'kl':9.*(ly.exp()*(ly-ls)).sum(1).mean(),'smooth':torch.diff(s,dim=1).square().mean()}
def objective(s,y,arm,beta=0.):
 assert arm in ARMS and beta>=0
 loss=F.mse_loss(s,y)
 if arm in ['kl','kl_smooth']:
  ly=F.log_softmax(y/3.,dim=1);ls=F.log_softmax(s/3.,dim=1);loss=loss+.1*9.*(ly.exp()*(ly-ls)).sum(1).mean()
 if arm in ['smooth','kl_smooth']:loss=loss+beta*torch.diff(s,dim=1).square().mean()
 else:assert beta==0.
 return loss

def setup():
 assert os.environ.get('CUDA_VISIBLE_DEVICES')==UUID
 assert torch.cuda.device_count()==1 and torch.cuda.get_device_name(0)=='NVIDIA RTX 6000 Ada Generation'
 torch.set_num_threads(4);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False;torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.cuda.set_per_process_memory_fraction(.30)
 ROOT.mkdir(parents=True,exist_ok=True);freeze(ROOT/'config.json',CONFIG);freeze(ROOT/'code_manifest.json',{Path(__file__).name:sha(Path(__file__))});freeze(ROOT/'environment.json',dict(host=platform.node(),gpu=torch.cuda.get_device_name(0),gpu_uuid=UUID,torch=torch.__version__,cuda=torch.version.cuda,numpy=np.__version__))
def data(lead,include_test=False):
 assert lead in LEADS
 if include_test:assert (ROOT/'test_release.json').exists()
 raw=np.load(CACHE/'X.npy',mmap_mode='r').reshape(-1,5,973);y=np.load(CACHE/'Y4.npy');n=min(len(y),len(raw)-17);rows=np.arange(n);shift=14-lead
 for h in range(4):assert np.array_equal(y[:n,h],raw[rows+14+h,-1,491])
 assert np.array_equal(y[:n-1,1:],y[1:n,:-1]);sp=np.load(SPLIT);tr=sp['train'];va=sp['val'];te=np.arange(20940,26153)
 assert np.array_equal(tr,np.arange(15684)) and np.array_equal(va,np.arange(15705,20919));assert tr[-1]+21<va[0]+shift and va[-1]+21<te[0]+shift
 end=n if include_test else int(va[-1])+1;x=np.array(raw[rows[:end]+shift],dtype=np.float32);mu=x[tr].mean((0,1),dtype=np.float64);sd=x[tr].std((0,1),dtype=np.float64);sd[sd<1e-8]=1
 ym=float(y[tr].mean(dtype=np.float64));ys=float(y[tr].std(dtype=np.float64));assert ys>0;out=ROOT/f'lead{lead}';out.mkdir(exist_ok=True)
 meta=dict(lead=lead,input_shift=shift,verified_rows=n,forecast_offsets=list(range(lead,lead+4)),feature_mean_sha256=ah(mu),feature_std_sha256=ah(sd),target_mean=ym,target_std=ys,train_rows=len(tr),val_rows=len(va),test_rows=len(te),source_inputs=sha(CACHE/'X.npy'),source_observations=sha(CACHE/'Y4.npy'),split_sha256=sha(SPLIT),target_transform='none',target='original observations PM10_Seoul_4',limitations=['sample steps not verified hours','upstream preprocessing unverified','test period previously examined'])
 old=json.loads((BASELINE/f'lead{lead}'/'preprocessing.json').read_text())
 for key in ['input_shift','verified_rows','forecast_offsets','feature_mean_sha256','feature_std_sha256','target_mean','target_std','train_rows','val_rows','test_rows','source_inputs','source_observations','split_sha256']:assert meta[key]==old[key],key
 freeze(out/'preprocessing.json',meta);np.savez_compressed(out/'scalers.npz',mu=mu,sd=sd,ym=ym,ys=ys);x=(x-mu.astype(np.float32))/sd.astype(np.float32)
 return dict(x=torch.tensor(x,device='cuda'),y=torch.tensor((y[:end]-ym)/ys,device='cuda'),raw_y=y[:end],ym=ym,ys=ys,train=tr,val=va,test=te if include_test else None,probe=tr[np.linspace(0,len(tr)-1,1024,dtype=int)],lead=lead,out=out)
@torch.no_grad()
def predict(m,d,ids):
 m.eval();return torch.cat([m(d['x'][b]) for b in np.array_split(ids,math.ceil(len(ids)/512))]).cpu().numpy()*d['ys']+d['ym']
def modelhash(m):return hashlib.sha256(b''.join(v.detach().cpu().numpy().tobytes() for v in m.state_dict().values())).hexdigest()
def gate():
 assert not (ROOT/'test_release.json').exists(),'No fit after frozen test release'
 p=read(ROOT.parent/'preflight.json');assert p['status']=='PASS' and p['source_sha256']['real_runner.py']==sha(Path(__file__))
def read(p):return json.loads(Path(p).read_text())
def fit(d,arm,seed,beta,phase):
 gate();assert phase in ['pilot','final'];assert (arm in ['smooth','kl_smooth']) or beta==0
 name=f'mlp_{arm}_s{seed}_b{beta:g}';dest=d['out']/phase/name;dest.mkdir(parents=True,exist_ok=True)
 oldpath=BASELINE/f"lead{d['lead']}"/phase/f'mlp_sup_s{seed}_a0';old=read(oldpath/'complete.json')
 cfg=dict(model='mlp',arm=arm,method=arm,seed=seed,beta=beta,lambda_=.1 if arm in ['kl','kl_smooth'] else 0.,temperature=3.,phase=phase,lead=d['lead'],parameters=631364,source_sha256=sha(Path(__file__)),baseline_path=str(oldpath),baseline_complete_sha256=sha(oldpath/'complete.json'))
 if (dest/'complete.json').exists():
  result=read(dest/'complete.json');assert result['config']==cfg;return result
 torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);m=new_model().cuda();assert sum(p.numel() for p in m.parameters())==631364;initial=modelhash(m);assert initial==old['initial_sha256'];opt=torch.optim.Adam(m.parameters(),lr=.001);gen=torch.Generator().manual_seed(10000+seed);sampler=hashlib.sha256();hist=[];best=float('inf');step=0;start=time.perf_counter()
 def record():
  nonlocal best
  p=predict(m,d,d['val']);v=rmse(p,d['raw_y'][d['val']]);row=dict(step=step,epoch=step/62,validation_rmse=v)
  if step%62==0 or step==0:row['train_probe_rmse']=rmse(predict(m,d,d['probe']),d['raw_y'][d['probe']])
  hist.append(row)
  if v<best:
   best=v;torch.save(m.state_dict(),dest/'best.pt');np.savez_compressed(dest/'best_validation.npz',predictions=p,rows=d['val']);save(dest/'selection.json',dict(step=step,validation_rmse=v))
 record()
 for epoch in range(30):
  order=d['train'][torch.randperm(len(d['train']),generator=gen).numpy()];sampler.update(order.tobytes())
  for off in range(0,len(order),256):
   ids=order[off:off+256];m.train();p=m(d['x'][ids]);loss=objective(p,d['y'][ids],arm,beta);assert torch.isfinite(loss);opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),5);opt.step();step+=1
   if step%4==0:record()
  save(dest/'history.json',hist);save(ROOT/'progress.json',dict(phase=phase,lead=d['lead'],arm=arm,seed=seed,beta=beta,epoch=epoch+1,step=step,elapsed_seconds=time.perf_counter()-start))
 assert step==1860 and sampler.hexdigest()==old['sampler_sha256'];sel=read(dest/'selection.json');result=dict(config=cfg,path=str(dest),initial_sha256=initial,sampler_sha256=sampler.hexdigest(),checkpoint_sha256=sha(dest/'best.pt'),selection=sel,updates=step,elapsed_seconds=time.perf_counter()-start,test_evaluated=False)
 save(dest/'complete.json',result);print('DONE',phase,d['lead'],arm,seed,beta,round(best,6),flush=True);del opt,m;gc.collect();torch.cuda.empty_cache();return result

def prepare():
 assert not (ROOT/'test_release.json').exists();assert read(BASELINE/'complete.json')['status']=='COMPLETE';oldgoals=read(BASELINE/'goals.json');goals={};sources={}
 for lead in LEADS:
  bymodel={}
  for model in ['mlp','full_lstm']:
   minima=[]
   for seed in SEEDS:
    p=BASELINE/f'lead{lead}'/'final'/f'{model}_sup_s{seed}_a0'/'history.json';hist=read(p);v=np.array([r['validation_rmse'] for r in hist if r['step']>0]);minima.append(float(min(max(v[i:i+3]) for i in range(len(v)-2))));sources[str(p)]=sha(p)
   threshold=max(minima);assert threshold==oldgoals[f'{lead}/{model}']['threshold'];bymodel[model]=dict(threshold=threshold,control_minima=minima,reference='frozen old MSE controls, not new arms')
  goals[str(lead)]=bymodel;d=data(lead);del d;gc.collect();torch.cuda.empty_cache()
 freeze(ROOT/'goals.json',goals);freeze(ROOT/'goal_origin.json',dict(root=str(BASELINE),original_goals_sha256=sha(BASELINE/'goals.json'),history_sha256=sources,construction='max across8seeds ofminimumrolling3positive-updatevalidationmaximum',primary='mlp',secondary='full_lstm'))
def pilot():
 gate();prepare();rr=[];choices={}
 for lead in LEADS:
  d=data(lead);scores={}
  for beta in BETAS:
   group=[fit(d,arm,seed,beta,'pilot') for arm in ['smooth','kl_smooth'] for seed in PILOT_SEEDS];rr+=group;scores[str(beta)]=float(np.mean([r['selection']['validation_rmse'] for r in group]))
  choice=min(BETAS,key=lambda b:(scores[str(b)],b));choices[str(lead)]=dict(beta=choice,pooled_validation_scores=scores,arms=['smooth','kl_smooth'],pilot_seeds=PILOT_SEEDS,rule='mean over BOTH smooth arms and BOTH seeds; same beta in both final arms; exact tie smaller beta')
  del d;gc.collect();torch.cuda.empty_cache()
 assert len(rr)==32;freeze(ROOT/'pilot_registry.json',rr);freeze(ROOT/'beta_choices.json',choices)
def final_train():
 gate();assert len(read(ROOT/'pilot_registry.json'))==32;choices=read(ROOT/'beta_choices.json');allr=[]
 for lead in LEADS:
  d=data(lead)
  for arm in ARMS:
   beta=choices[str(lead)]['beta'] if arm in ['smooth','kl_smooth'] else 0.
   for seed in SEEDS:allr.append(fit(d,arm,seed,beta,'final'))
  del d;gc.collect();torch.cuda.empty_cache()
 assert len(allr)==64 and len({r['path'] for r in allr})==64
 for lead in LEADS:
  for seed in SEEDS:
   g=[r for r in allr if r['config']['lead']==lead and r['config']['seed']==seed];assert len(g)==4 and len({r['initial_sha256'] for r in g})==1 and len({r['sampler_sha256'] for r in g})==1
 freeze(ROOT/'final_registry.json',allr);freeze(ROOT/'test_release.json',dict(final_registry_sha256=sha(ROOT/'final_registry.json'),pilot_registry_sha256=sha(ROOT/'pilot_registry.json'),beta_choices_sha256=sha(ROOT/'beta_choices.json'),goals_sha256=sha(ROOT/'goals.json'),goal_origin_sha256=sha(ROOT/'goal_origin.json'),source_sha256=sha(Path(__file__)),final_fits=64))
def attainment(hist,threshold):
 h=[r for r in hist if r['step']>0];confirmed=None
 for i in range(2,len(h)):
  if max(r['validation_rmse'] for r in h[i-2:i+1])<=threshold:confirmed=h[i]['step'];break
 first=next((r['step'] for r in hist if r['validation_rmse']<=threshold),None)
 return dict(reached=confirmed is not None,confirmed_step=confirmed,first_step=first,initially_at_or_below=hist[0]['validation_rmse']<=threshold,threshold=threshold,budget=1860)
def test():
 lock=read(ROOT/'test_release.json');assert lock['source_sha256']==sha(Path(__file__))
 for key,name in [('final_registry_sha256','final_registry.json'),('pilot_registry_sha256','pilot_registry.json'),('beta_choices_sha256','beta_choices.json'),('goals_sha256','goals.json'),('goal_origin_sha256','goal_origin.json')]:assert lock[key]==sha(ROOT/name)
 registry=read(ROOT/'final_registry.json');goals=read(ROOT/'goals.json');results=[]
 for lead in LEADS:
  d=data(lead,True);yy=d['raw_y'][d['test']]
  for r in registry:
   if r['config']['lead']!=lead:continue
   p=Path(r['path']);assert sha(p/'best.pt')==r['checkpoint_sha256'];m=new_model().cuda();m.load_state_dict(torch.load(p/'best.pt',weights_only=True,map_location='cuda'));v=predict(m,d,d['val']);assert np.array_equal(v,np.load(p/'best_validation.npz')['predictions']);pred=predict(m,d,d['test']);err=pred.astype(np.float64)-yy.astype(np.float64);np.savez_compressed(p/'test_predictions.npz',predictions=pred,observations=yy,rows=d['test']);hist=read(p/'history.json')
   result=dict(config=r['config'],path=str(p),rmse=rmse(pred,yy),mae=float(abs(err).mean()),per_lead_rmse=np.sqrt(np.mean(err**2,axis=0)).tolist(),validation_replay_exact=True,mlp_goal=attainment(hist,goals[str(lead)]['mlp']['threshold']),full_goal=attainment(hist,goals[str(lead)]['full_lstm']['threshold']));result.update(lead=lead,method=r['config']['arm'],arm=r['config']['arm'],seed=r['config']['seed'],beta=r['config']['beta'],lambda_=r['config']['lambda_'],parameters=631364,confirmed_step=result['mlp_goal']['confirmed_step'],reached=result['mlp_goal']['reached'],full_confirmed_step=result['full_goal']['confirmed_step'],full_reached=result['full_goal']['reached']);save(p/'test_result.json',result);results.append(result);del m
  del d;gc.collect();torch.cuda.empty_cache()
 assert len(results)==64;save(ROOT/'test_results.json',results);save(ROOT/'complete.json',dict(status='COMPLETE',pilot_fits=32,final_fits=64,test_evaluations=64,source_sha256=sha(Path(__file__)),test_release_sha256=sha(ROOT/'test_release.json')))
def main():
 parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['prepare','pilot','final','test','all']);a=parser.parse_args();setup()
 if a.phase=='all':pilot();final_train();test()
 else:{'prepare':prepare,'pilot':pilot,'final':final_train,'test':test}[a.phase]()
if __name__=='__main__':main()
