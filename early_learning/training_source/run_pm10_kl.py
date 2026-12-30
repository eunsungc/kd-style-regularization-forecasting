"""PM10 follow-up on independent seeds; prespecified 186-update LSTM training budget."""
import argparse
import fcntl
import hashlib
import os
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import revision_pm10 as common
import run_observation as original
import torch
from torch.nn import functional as F

BASE = Path(os.environ.get('EXPERIMENT_ROOT', 'runs'), 'pm10_mlp')
DEFAULT_OUT = Path(os.environ.get('EXPERIMENT_ROOT', 'runs'), 'lstm/pm_results')
FIXED = (31, 62, 93, 124, 186)
STEPS = 186
EVAL_SEEDS = tuple(range(4300, 4316))
ARMS = {'mse': (0., 0.), 'kl': (.1, 0.), 'both': (.1, 10.)}
HERE = Path(__file__).resolve().parent
SHA = {f.name: common.sha(f) for f in (Path(__file__), HERE/'models.py', Path(common.__file__),
                                        Path(original.__file__), HERE/'archived_goals.json')}


def initialize(name, seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    m = original.new_model(name).cuda()
    assert sum(p.numel() for p in m.parameters()) == original.COUNTS[name]
    return m


def objective(pred, y, alpha, beta):
    name = 'probkl' if alpha else 'sup'
    data_loss = original.objective(pred, y, name, alpha, None)
    if beta:
        increment = torch.diff(pred, dim=1)
        return data_loss + (1. - alpha) * beta * increment.square().mean()
    return data_loss


def preflight():
    if os.environ.get('CUDA_VISIBLE_DEVICES') != common.GPU:
        raise RuntimeError('Requires the selected RTX 6000 Ada GPU')
    assert torch.cuda.device_count() == 1 and 'RTX 6000 Ada' in torch.cuda.get_device_name(0)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    y = torch.tensor([[1.,4.,3.,1.],[0.,1.,3.,8.]],device='cuda',dtype=torch.float64)
    p = torch.tensor([[4.,3.,1.,1.],[0.,3.,6.,8.]],device='cuda',dtype=torch.float64,requires_grad=True)
    for a,b in ARMS.values():
        obj = objective(p,y,a,b)
        ref = ((1-a)*F.mse_loss(p,y) +
               9*a*F.kl_div(F.log_softmax(p/3.,dim=1), F.softmax(y/3.,dim=1),reduction='batchmean') +
               (1-a)*b*((p[:,1:]-p[:,:-1])**2).mean())
        torch.testing.assert_close(obj,ref,rtol=1e-12,atol=1e-12)
        grad = torch.autograd.grad(obj,p)[0]
        grad_ref = torch.autograd.grad(ref,p)[0]
        torch.testing.assert_close(grad,grad_ref,rtol=1e-12,atol=1e-12)


def immutable_snapshot(model):
    return {key:v.detach().cpu().clone() for key,v in model.state_dict().items()}


def fit(args, data, seed, label, threshold):
    alpha,beta = ARMS[label]
    dest = args.cell/f's{seed}'/label
    dest.mkdir(parents=True,exist_ok=True)
    cfg = dict(seed=seed,model=args.model,lead=args.lead,arm=label,alpha=alpha,beta=beta,
               threshold=threshold,steps=STEPS,dependency_sha256=SHA)
    done = dest/'complete.json'
    if done.exists():
        r = common.read(done)
        assert r['config'] == cfg and r['prediction_sha256'] == common.sha(dest/'test_predictions.npz')
        return r
    model = initialize(args.model,seed)
    initial = original.modelhash(model)
    opt = torch.optim.Adam(model.parameters(),lr=.001)
    rng = torch.Generator().manual_seed(10000+seed)
    order_hash = hashlib.sha256()
    validation = []
    targets = {}
    snapshots = {}
    stop = None
    start = time.monotonic()
    step = 0

    def checkpoint():
        nonlocal stop
        roles = []
        if step % 4 == 0:
            # Only cadence-four checkpoints contribute to threshold decisions; exclude update zero.
            val = common.predict(model,data,data['val'])
            score = common.rmse(val,data['raw'][data['val']])
            assert np.isfinite(score)
            validation.append(dict(step=step,validation_rmse=score))
            if step >= 12 and stop is None and max(row['validation_rmse'] for row in validation[-3:]) <= threshold:
                stop = step
                roles.append('threshold')
        if step in FIXED:
            roles.append(f'update_{step}')
        if roles:
            snap=immutable_snapshot(model)
            for role in roles:
                targets[role]=step
                snapshots[role]=snap

    checkpoint()
    for epoch in range(3):
        order = data['train'][torch.randperm(len(data['train']),generator=rng).numpy()]
        order_hash.update(order.tobytes())
        for off in range(0,len(order),256):
            batch=order[off:off+256]
            model.train()
            obj=objective(model(data['x'][batch]),data['y'][batch],alpha,beta)
            assert torch.isfinite(obj)
            opt.zero_grad(set_to_none=True)
            obj.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),5)
            opt.step()
            step+=1
            if step % 4 == 0 or step in FIXED:
                checkpoint()
        common.save(args.cell/'progress.json',dict(seed=seed,arm=label,step=step,
                    seconds=time.monotonic()-start,completed_fits=sum(1 for _ in args.cell.glob('s*/*/complete.json'))))
    assert step==STEPS and [r['step'] for r in validation]==list(range(0,STEPS+1,4))
    recomputed=next((validation[j]['step'] for j in range(3,len(validation))
                     if max(r['validation_rmse'] for r in validation[j-2:j+1]) <= threshold),None)
    assert recomputed==stop
    # Only evaluate saved, predetermined/evaluation-rule-selected weights after training is over.
    rows=data['test']
    truth=data['raw'][rows]
    forecasts=[]
    metrics={}
    for role,snap in snapshots.items():
        model.load_state_dict(snap)
        if targets[role]%4==0:
            p=common.predict(model,data,data['val'])
            assert common.rmse(p,data['raw'][data['val']])==validation[targets[role]//4]['validation_rmse']
        forecast=common.predict(model,data,rows)
        forecasts.append(forecast)
        metrics[role]=common.rmse(forecast,truth)
    pred_file=dest/'test_predictions.npz'
    tmp=pred_file.with_suffix('.tmp')
    with tmp.open('wb') as fh:
        np.savez_compressed(fh,roles=list(snapshots),predictions=np.stack(forecasts),observations=truth,rows=rows)
    tmp.replace(pred_file)
    with np.load(pred_file,allow_pickle=False) as ar:
        assert np.array_equal(ar['observations'],truth) and np.array_equal(ar['rows'],rows)
        for role,k in zip(ar['roles'].tolist(),ar['predictions']):
            error=k.astype(np.float64)-ar['observations'].astype(np.float64)
            assert abs(np.linalg.norm(error.ravel()) / np.sqrt(error.size)-metrics[role])<1e-10
    result=dict(config=cfg,seed=seed,arm=label,model=args.model,lead=args.lead,
                initial_sha256=initial,sampler_sha256=order_hash.hexdigest(),threshold=threshold,
                threshold_step=stop,reach=stop is not None,censor_at=STEPS,capped_updates=STEPS if stop is None else stop,
                test_rmse=metrics,selected_steps=targets,validation_history=validation,
                seconds=time.monotonic()-start,prediction_sha256=common.sha(pred_file))
    common.save(done,result)
    print('FIT',args.model,args.lead,seed,label,'hit',stop,'seconds',round(result['seconds'],1),flush=True)
    return result


def study(args):
    preflight()
    model=args.model
    lead=args.lead
    archived=common.read(HERE/'archived_goals.json')
    key=f'{lead}/{model}'
    record=archived[key]
    goal=record['threshold']
    archive_seeds=original.CONFIG['seeds']
    assert archive_seeds==list(range(2000,2008)) and set(archive_seeds).isdisjoint(EVAL_SEEDS)
    assert len(record['per_seed_minimum_three_check_max'])==8 and goal==max(record['per_seed_minimum_three_check_max'])
    # If the original registry is present, compare against its copy in the local analysis archive.
    master=args.old/'goals.json'
    if master.is_file():
        assert common.read(master)[key]==record
    common.freeze(args.cell/'protocol.json',dict(model=model,lead=lead,n_parameters=original.COUNTS[model],
                  arms={k:list(v) for k,v in ARMS.items()},temperature=3.,fixed_updates=list(FIXED),primary_fixed=93,early_budget=STEPS,
                  threshold=goal,threshold_rule=record,threshold_seeds=archive_seeds,
                  source='pm10_and_synthetic/results/goals.json, archived copy in analysis/summary.json',
                  eval_seeds=list(EVAL_SEEDS),validation_every=4,earliest_confirmation=12,last_possible_confirmation=184,
                  beta_source='PM10 MLP revision validation selected 10 for both lead windows; fixed transfer without LSTM retuning',
                  smoothness='(1-alpha)*beta times mean squared adjacent forecast differences in standardized units',
                  coefficients='(1-alpha)*(MSE + beta*smoothness) + alpha*9*KL(target || prediction)',
                  learning_rate=.001,batch_size=256,gpu=common.GPU,torch=str(torch.__version__),dependency_sha256=SHA))
    d=common.load_data(SimpleNamespace(cache=args.cache,old=args.old,out=args.cell),lead,test=True)
    results=[]
    for s in EVAL_SEEDS:
        pair=[fit(args,d,s,lab,goal) for lab in ARMS]
        for field in ['sampler_sha256','initial_sha256']:
            assert len({r[field] for r in pair})==1
        results.extend(pair)
    common.save(args.cell/'complete.json',dict(lead=lead,model=model,threshold=goal,records=results))
    print('CELL COMPLETE',model,lead,len(results),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',required=True,choices=['full_lstm','small_lstm'])
    p.add_argument('--lead',type=int,required=True,choices=[4,8])
    p.add_argument('--out',type=Path,default=DEFAULT_OUT)
    p.add_argument('--cache',type=Path,default=BASE/'data_cache')
    p.add_argument('--old',type=Path,default=Path(os.environ.get('EXPERIMENT_ROOT', 'runs'), 'pm10_and_synthetic/results'))
    a=p.parse_args()
    a.cell=a.out/a.model/f'lead{a.lead}'
    a.cell.mkdir(parents=True,exist_ok=True)
    with (a.cell/'writer.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        study(a)

if __name__=='__main__':
    main()
