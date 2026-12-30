"""Matched synthetic LSTM probability-KL comparison on the original transport bank."""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import argparse
import fcntl
import hashlib
import json
import math
import platform
import shutil
from pathlib import Path

import numpy as np
import torch
import frozen_synthetic as original


MODELS = ("full_lstm", "small_lstm")
LEADS = (4, 8)
NOISES = (0., .1, .25, .5)
CALIBRATION = tuple(range(3000, 3005))
PILOT = (1000, 1001)  # original, independent MLP coefficient-selection seeds
EVALUATION = tuple(range(3100, 3105))
CHECKPOINTS = (93, 400)
ORIGINAL_DIGEST = "c6e91eda3b2ef7e93bc6598e829e4d52bc81a4078a68e3720f99751d2364331e"
SOURCE = Path(os.environ.get('EXPERIMENT_ROOT', 'runs'), 'pm10_and_synthetic/synthetic_multiarch_results')


def read(path):
    return json.loads(path.read_text())


def key(model, lead, noise):
    return f"{model}_lead{lead}_noise{noise:g}"


def protocol(out, source, mlp):
    assert original.sha(original.__file__) == ORIGINAL_DIGEST
    original.ROOT = source
    old = read(source / "training_complete.json")
    registry_file = source / "nn_registry.json"
    assert original.sha(registry_file) == old["nn_registry_sha256"]
    assert original.sha(source / "bank_manifest.json") == old["bank_manifest_sha256"]
    assert old["source_sha256"] == ORIGINAL_DIGEST
    assert (source / "test_release.json").is_file()
    mlp_freeze = read(mlp / "training_complete.json")
    choices_file = mlp / "beta_selection.json"
    assert original.sha(choices_file) == mlp_freeze["files"]["beta_selection.json"]
    mlp_config = read(mlp / "config.json")
    assert original.sha(mlp / "config.json") == mlp_freeze["files"]["config.json"]
    assert mlp_config["pilot_seeds"] == list(PILOT)
    selection = read(choices_file)
    betas = {f"{lead}/{noise:g}":selection[f"{lead}/{noise:g}"]["beta"] for lead in LEADS for noise in NOISES}
    assert all(math.isfinite(v) and v>=0 for v in betas.values())
    params = dict(models=MODELS, leads=LEADS, noises=NOISES, evaluation_seeds=EVALUATION,
                  calibration_seeds=CALIBRATION, transferred_beta_pilot_seeds=PILOT, betas=betas,
                  alpha=.1, temperature=3, beta_file_sha256=original.sha(choices_file),
                  checkpoints=CHECKPOINTS, steps=400, validation_interval=4, batch_size=256,
                  objective="(1-alpha)*(MSE + beta*mean(diff(s)**2)) + alpha*9*KL(softmax(y/3)||softmax(s/3)); alpha=beta=0 control",
                  data_scope="previously examined simulation bank; fresh optimizer seeds",
                  initial_seed_rule="same initialization and sample order per seed and architecture",
                  goal_rule="max of old five within-model and within-noise MSE minima of three consecutive positive-step noisy validation maxima",
                  source_sha256=ORIGINAL_DIGEST, driver_sha256=original.sha(__file__),
                  registry_sha256=old["nn_registry_sha256"], bank_sha256=old["bank_manifest_sha256"],
                  numpy=np.__version__, torch=str(torch.__version__))
    original.freeze(out / "protocol.json", json.loads(json.dumps(params)))
    target_file = out / "calibration.json"
    if target_file.exists():
        return read(target_file), betas
    reg = read(registry_file)
    records = {}
    for rec in reg:
        c = rec["config"]
        if c["method"] != "sup" or c["model"] not in MODELS: continue
        name = key(c["model"],c["lead"],c["noise"])
        history = source / "nn" / Path(rec["path"]).name / "history.json"
        hist = read(history)
        assert [v["step"] for v in hist] == list(range(0,401,4))
        assert min(hist, key=lambda h:(h["noisy_validation_rmse"],h["step"]))["step"] == rec["selection"]["step"]
        v = np.array([h["noisy_validation_rmse"] for h in hist[1:]])
        score = float(np.maximum.reduce([v[:-2],v[1:-1],v[2:]]).min())
        records.setdefault(name,[]).append(dict(seed=c["seed"],rolling_best=score,history_sha256=original.sha(history)))
    assert len(records)==16
    goals = {}
    for name, arr in records.items():
        assert sorted(x["seed"] for x in arr)==list(CALIBRATION)
        goals[name] = dict(threshold=max(x["rolling_best"] for x in arr), inputs=arr)
    original.freeze(target_file,goals)
    return goals, betas


def snapshot(model):
    return {name: t.detach().cpu().clone() for name,t in model.state_dict().items()}


def run_fit(data, model_name, seed, alpha, beta, goal):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model = original.new_model(model_name).to("cuda")
    assert sum(v.numel() for v in model.parameters()) == original.COUNTS[model_name]
    initial_hash = original.modelhash(model)
    gen = torch.Generator().manual_seed(10000+seed)
    sampler = hashlib.sha256()
    opt = torch.optim.Adam(model.parameters(), lr=.001)
    history = []
    best_error, best_step, crossed = float("inf"), None, None
    states = {}
    def capture(label):
        states[label] = snapshot(model)
    def validate(step):
        nonlocal best_error, best_step, crossed
        predicted = original.predict(model,data["val"],data)
        v = original.rmse(predicted,data["val"]["observed"])
        assert math.isfinite(v)
        history.append(dict(step=step,noisy_validation_rmse=v))
        if v < best_error:
            best_error, best_step = v, step
            capture("best")
        if crossed is None and len(history)>=4 and all(h["noisy_validation_rmse"]<=goal for h in history[-3:]):
            crossed=step
            capture("threshold")
    validate(0)
    for epoch in range(100):
        order=torch.randperm(1024,generator=gen).numpy()
        sampler.update(order.tobytes())
        for offset in range(0,1024,256):
            i=order[offset:offset+256]
            step=epoch*4+offset//256+1
            model.train()
            s=model(data["train"]["x"][i])
            loss=original.objective(s,data["train"]["y"][i],"probkl" if alpha else "sup",alpha,data["centers"])
            if beta:
                loss = loss + (1-alpha)*beta*s.diff(dim=1).square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),5,error_if_nonfinite=True)
            opt.step()
            if step%4==0: validate(step)
            if step in CHECKPOINTS: capture(str(step))
    assert [v["step"] for v in history] == list(range(0,401,4))
    return model,states,dict(seed=seed,alpha=alpha,beta=beta,history=history,threshold=goal,attained_step=crossed,
                             best_step=best_step,best_val_rmse=best_error,initial_sha256=initial_hash,
                             sampler_sha256=sampler.hexdigest())


def scores(model, states, test, data, result, path):
    predictions={}
    outcome={}
    for tag,state in states.items():
        model.load_state_dict(state)
        pred=original.predict(model,test,data)
        truth=test["truth"]
        clean=original.rmse(pred,truth)
        flat=(pred.astype(np.float64)-truth.astype(np.float64)).ravel()
        assert abs(clean-math.sqrt(math.fsum(float(x)*float(x) for x in flat)/len(flat)))<1e-10
        outcome[tag]=dict(clean_rmse=clean,observed_rmse=original.rmse(pred,test["observed"]))
        predictions["pred_"+tag]=pred
        if tag=="best":
            val=original.predict(model,data["val"],data)
            assert original.rmse(val,data["val"]["observed"]) == result["best_val_rmse"]
    tmp=path.with_suffix(".part")
    with tmp.open("wb") as f:
        np.savez_compressed(f,truth=test["truth"],observed=test["observed"],**predictions)
    tmp.replace(path)
    return outcome


def compare(args):
    assert os.environ.get("CUDA_VISIBLE_DEVICES")==original.UUID
    assert torch.cuda.device_count()==1 and torch.cuda.get_device_name(0)=="NVIDIA RTX 6000 Ada Generation"
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    directory=args.out.resolve()
    directory.mkdir(parents=True,exist_ok=True)
    assert args.source.resolve()!=directory and args.source.resolve() not in directory.parents
    with (directory/"protocol.lock").open("a+") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        goals,betas=protocol(directory,args.source.resolve(),args.mlp_source.resolve())
    for model_name in args.models:
        for lead in args.leads:
            for noise in NOISES:
                name=key(model_name,lead,noise)
                dest=directory/name
                dest.mkdir(exist_ok=True)
                with (dest/"run.lock").open("a+") as lock:
                    fcntl.flock(lock,fcntl.LOCK_EX)
                    goal=goals[name]["threshold"]
                    train=original.context(lead,noise,torch.device("cuda"))
                    decision=dest/"coefficients.json"
                    beta=betas[f"{lead}/{noise:g}"]
                    original.freeze(decision,dict(alpha=.1,beta=beta,temperature=3,
                                     provenance="capacity study KL alpha; model-independent transfer of original MLP pilot beta"))
                    # Test arrays are used only for scoring immutable snapshots, after complete fits.
                    test=original.context(lead,noise,torch.device("cuda"),include_test=True)["test"]
                    for seed in EVALUATION:
                        arms=[]
                        for method,coef,weight in [("mse",0.,0.),("kl",.1,0.),("kl_smooth",.1,beta)]:
                            path=dest/f"s{seed}_{method}.json"
                            archive=path.with_suffix(".npz")
                            if path.exists():
                                row=read(path)
                                assert row["alpha"]==coef and row["beta"]==weight and row["seed"]==seed and row["threshold"]==goal
                                assert row["prediction_sha256"]==original.sha(archive)
                            elif method=="kl_smooth" and weight==0:
                                row=dict(arms[-1],method=method,equivalent_to="kl: beta is zero")
                                shutil.copy2(dest/f"s{seed}_kl.npz",archive)
                                assert original.sha(archive)==row["prediction_sha256"]
                                original.save(path,row)
                            else:
                                model,states,row=run_fit(train,model_name,seed,coef,weight,goal)
                                row["test"]=scores(model,states,test,train,row,archive)
                                row.update(architecture=model_name,lead=lead,noise=noise,method=method,
                                           prediction_sha256=original.sha(archive))
                                original.save(path,row)
                                print("DONE",name,seed,method,flush=True)
                            arms.append(row)
                        assert len({r["initial_sha256"] for r in arms})==1
                        assert len({r["sampler_sha256"] for r in arms})==1


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--source",type=Path,default=SOURCE)
    parser.add_argument("--mlp-source",type=Path,default=SOURCE.parent / "mlp_factorial/synthetic_results")
    parser.add_argument("--models",choices=MODELS,nargs="+",default=list(MODELS))
    parser.add_argument("--leads",type=int,choices=LEADS,nargs="+",default=list(LEADS))
    compare(parser.parse_args())
