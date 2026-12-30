"""Recompute the second-round analyses from the released per-seed results.
usage: python3 additional_analyses/code/additional_tables.py   (from the repository root; needs NumPy and SciPy)"""
import csv,json,os
import numpy as np
from scipy import stats
H=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
j=lambda p:json.load(open(os.path.join(H,p)))
def tci(d):
    d=np.asarray(d,float);h=stats.t.ppf(.975,len(d)-1)*d.std(ddof=1)/len(d)**.5
    return '%.5f [%.5f, %.5f]'%(d.mean(),d.mean()-h,d.mean()+h)
# ---- simulation: thresholds from the calibration seeds
R=j('additional_analyses/data/synthetic_mlp_histories.json')
def m3(r): v=np.array(r['validation_rmse_every_4_updates'][1:]);return np.maximum.reduce([v[:-2],v[1:-1],v[2:]])
def hit(r,t): k=m3(r)<=t;return 4*(np.argmax(k)+3) if k.any() else np.inf
print('Tables 8 and 9 (U, Reach) and Table 10 (update contrasts)')
for lead in(4,8):
  for noise in(0.,.1,.25,.5):
    q=sorted((r for r in R if r['lead']==lead and r['noise']==noise),key=lambda r:r['seed'])
    t=max(m3(r).min() for r in q if r['role']=='calibration')
    U={a:np.array([hit(r,t) for r in q if r['arm']==a and r['role']=='evaluation']) for a in('mse','kl','smooth','both')}
    print(lead,noise,'threshold %.6f'%t,{a:('%.1f'%np.minimum(u,400).mean(),int(np.isfinite(u).sum())) for a,u in U.items()})
    for a in('smooth','both'): print('    ',a,'- mse, capped updates',tci(np.minimum(U[a],400)-np.minimum(U['mse'],400)))
print('\nTable 20 (update 93) and the validation-selected checkpoints')
for k,x in j('additional_analyses/data/synthetic_filter_rmse.json').items():
    print(k,'mse %.5f filtered %.5f trained %.5f'%tuple(np.mean(x[a]) for a in('mse','filtered','smooth')),'trained - filtered',tci(np.array(x['smooth'])-x['filtered']))
# ---- 40 new seeds
print('\nTable S3 (40 seeds; capped updates, smooth - mse and both - mse)')
Z=j('additional_analyses/data/synthetic_mlp_40seed_histories.json')
for lead in(4,8):
  for noise in(0.,.1,.25,.5):
    t=max(m3(r).min() for r in j('additional_analyses/data/synthetic_mlp_histories.json') if r['role']=='calibration' and (r['lead'],r['noise'])==(lead,noise))
    U={a:np.array([hit(r,t) for r in Z if (r['lead'],r['noise'],r['arm'])==(lead,noise,a)]) for a in('mse','smooth','both')}
    k={a:np.minimum(u,400) for a,u in U.items()}
    print(lead,noise,{a:('%.1f'%k[a].mean(),int(np.isfinite(U[a]).sum())) for a in U},tci(k['smooth']-k['mse']),'|',tci(k['both']-k['mse']))
# ---- PM10 MLP, 16 evaluation seeds
C=j('data/pm10_checkpoint_metrics.json');S=range(4300,4316);A=('mse','kl','smooth','both')
I=np.random.default_rng(20261230).integers(0,16,(20000,16))
def bci(d,f=1): return '%.3f [%.3f, %.3f]'%((d.mean(),)+tuple(np.percentile(d[I].mean(1),[2.5,97.5])))
for lead in(4,8):
    T=lambda c:{(r['seed'],r['arm']):r for r in C if r['lead']==lead and r['checkpoint']==c}
    b=T('best');print('\nTable 15, lead',lead)
    for a in A:
        g=lambda k,z:np.array([b[s,z][k] for s in S],float)
        print(a,'%.1f %.3f %.3f'%(g('step',a).mean(),g('rmse',a).mean(),g('mae',a).mean()),'' if a=='mse' else 'dRMSE '+bci(g('rmse',a)-g('rmse','mse'))+' dMAE '+bci(g('mae',a)-g('mae','mse')))
    for c in('1.00','0.98','1.02'):
        k=T('threshold_'+c);U={a:np.array([k[s,a]['step'] if (s,a) in k else np.inf for s in S],float) for a in A};print('Table 14, lead',lead,'threshold x',c)
        for a in A:
            o='%s reach %d median %.1f'%(a,np.isfinite(U[a]).sum(),np.median(U[a]))
            if a!='mse' and c=='1.00': o+=' diff %.1f [%.1f, %.1f]'%((np.median(U[a])-np.median(U['mse']),)+tuple(np.percentile(np.median(U[a][I],1)-np.median(U['mse'][I],1),[2.5,97.5])))
            for tau in(186,1860):
                o+=' | RM%d %.1f'%(tau,np.minimum(U[a],tau).mean())
                if a!='mse': o+=' diff '+bci(np.minimum(U[a],tau)-np.minimum(U['mse'],tau))
            print('  ',o)
# ---- PM10 LSTM
print('\nPM10 LSTM forecasts at update 93, filter with beta = 10')
L=list(csv.DictReader(open(os.path.join(H,'additional_analyses/data/pm10_lstm_update93_filter.csv'))))
for m in('full_lstm','small_lstm'):
  for lead in('4','8'):
    v=lambda f,k='rmse':np.array([float(r[k]) for r in L if r['model']==m and r['lead']==lead and r['forecast']==f])
    print(m,lead,'mse_filtered - mse',tci(v('mse_filtered')-v('mse')),'| both - kl_filtered',tci(v('both')-v('kl_filtered')),'| direction',[round(v(f,'direction_accuracy_large').mean(),3) for f in('mse','kl','both')])
# ---- PM10 MLP, update 93 and validation-selected checkpoints
for name,label in(('update93','at update 93'),('selected','at the validation-selected checkpoints')):
  print('\nPM10 MLP forecasts',label+', filter with beta = 10')
  L=list(csv.DictReader(open(os.path.join(H,'additional_analyses/data/pm10_mlp_%s_filter.csv'%name))))
  for lead in('4','8'):
    for k in('rmse','mae','increment_mae_all','increment_mae_large','direction_accuracy_large'):
      v={f:np.array([float(r[k]) for r in L if r['lead']==lead and r['forecast']==f]) for f in('mse','mse_filtered','smooth')}
      print(lead,k,{f:round(x.mean(),4) for f,x in v.items()},'filtered - mse',bci(v['mse_filtered']-v['mse']),'| trained - filtered',bci(v['smooth']-v['mse_filtered']),'| trained - mse',bci(v['smooth']-v['mse']))
