"""Audit and summarize MSE, MSE+KL and MSE+KL+smoothness on matched seeds.

Read immutable trainer outputs. Censoring affects reach counts; unreached runs never
become numeric crossing times. Intervals concern training seeds on one fixed dataset.
"""
import argparse
import array
import ast
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, median, stdev
import sys
import zipfile


MODELS = ("full_lstm", "small_lstm")
ARMS = ("mse", "kl", "kl_smooth")
PAIRS = (("mse", "kl"), ("kl", "kl_smooth"), ("mse","kl_smooth"))
# t_.975 for degrees of freedom 1 to 15 (the largest matched group has 16 seeds).
T975 = (None,12.7062,4.3027,3.1824,2.7764,2.5706,2.4469,2.3646,2.3060,
        2.2622,2.2281,2.2010,2.1788,2.1604,2.1448,2.1314)


def read(p):
    return json.loads(p.read_text())


def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def npy(archive, key):
    """Read C-order float, row-index and Unicode arrays from an NPZ, without NumPy."""
    with archive.open(key+".npy") as f:
        assert f.read(6)==b"\x93NUMPY"
        major,minor=f.read(2)
        assert major in (1,2,3)
        size=int.from_bytes(f.read(2 if major==1 else 4),"little")
        head=ast.literal_eval(f.read(size).decode("latin1" if major<3 else "utf-8"))
        assert not head["fortran_order"]
        desc=head["descr"]
        data=f.read()
    shape=head["shape"]
    count=math.prod(shape)
    endian="big" if desc[0]==">" else "little"
    if desc[1]=="U":
        width=4*int(desc[2:])
        assert len(data)==count*width
        values=[data[i:i+width].decode("utf-32-be" if endian=="big" else "utf-32-le").rstrip("\x00")
                for i in range(0,len(data),width)]
    else:
        code={"f4":"f","f8":"d","i4":"i","i8":"q"}[desc[1:]]
        values=array.array(code)
        values.frombytes(data)
        if sys.byteorder!=endian: values.byteswap()
        assert len(values)==count
    return shape,values


def archive_check(path, test, synthetic):
    def err(pred,obs):
        assert len(pred)==len(obs)
        return math.sqrt(math.fsum((p-o)**2 for p,o in zip(pred,obs))/len(obs))
    with zipfile.ZipFile(path) as archive:
        if synthetic:
            shape,truth=npy(archive,"truth")
            assert shape==(1024,4)
            observed_shape,observed=npy(archive,"observed")
            assert observed_shape==shape
            for tag,values in test.items():
                ps,pred=npy(archive,"pred_"+tag)
                assert ps==shape and close(err(pred,truth),values["clean_rmse"])
                assert close(err(pred,observed),values["observed_rmse"])
        else:
            shape,observed=npy(archive,"observations")
            assert shape==(5213,4)
            _,rows=npy(archive,"rows"); _,tags=npy(archive,"roles")
            assert list(rows)==list(range(20940,26153))
            ps,predictions=npy(archive,"predictions")
            assert ps==(len(tags),*shape) and set(tags)==set(test)
            for i,tag in enumerate(tags):
                start=i*len(observed)
                assert close(err(predictions[start:start+len(observed)],observed),test[tag])


def close(a,b):
    return math.isclose(a,b,rel_tol=1e-11,abs_tol=1e-12)


def first_sustained(history, target):
    positive = [(s,v) for s,v in history if s>0]
    for i in range(2,len(positive)):
        if max(v for _,v in positive[i-2:i+1]) <= target:
            return positive[i][0]
    return None


def interval(diffs):
    if len(diffs)<2:
        return None,None
    radius = T975[len(diffs)-1]*stdev(diffs)/math.sqrt(len(diffs))
    return mean(diffs)-radius,mean(diffs)+radius


def require_arms(rows):
    # The three arms must share the full starting state, batch order, and target.
    assert set(rows)==set(ARMS)
    assert all(len({r[k] for r in rows.values()})==1
               for k in ("initial_sha256","sampler_sha256","target","budget"))
    assert all(len(rows["mse"][k])==64 for k in ("initial_sha256","sampler_sha256"))
    assert rows["mse"]["kl_weight"]==0 and rows["mse"]["beta"]==0
    assert rows["kl"]["beta"]==0 and rows["kl"]["kl_weight"]>0
    assert rows["kl"]["kl_weight"]==rows["kl_smooth"]["kl_weight"]
    assert rows["kl_smooth"]["beta"]>=0
    for r in rows.values():
        assert (r["hit"] is None)==(r["crossing_rmse"] is None)
        assert r["hit"] is None or 0<r["hit"]<=r["budget"]
        assert all(s<=r["budget"] and math.isfinite(v) and v>=0 for s,v in r["fixed"].items())
    if rows["kl_smooth"]["beta"]==0:
        a,b = rows["kl"],rows["kl_smooth"]
        assert a["hit"]==b["hit"] and a["fixed"]==b["fixed"] and a["crossing_rmse"]==b["crossing_rmse"]


def synthetic(root, model, lead, noise, verify_hash):
    name = f"{model}_lead{lead}_noise{noise:g}"
    cell = root/name
    files = [cell/f"s{s}_{arm}.json" for s in range(3100,3105) for arm in ARMS]
    if not all(p.is_file() for p in files):
        return None
    protocol = read(root/"protocol.json")
    evaluation = set(protocol["evaluation_seeds"])
    assert evaluation==set(range(3100,3105))
    assert not evaluation.intersection(protocol["calibration_seeds"])
    target_info = read(root/"calibration.json")[name]
    assert close(target_info["threshold"],max(r["rolling_best"] for r in target_info["inputs"]))
    coefficient = read(cell/"coefficients.json")
    assert coefficient["alpha"]==protocol["alpha"]==.1
    assert coefficient["beta"]==protocol["betas"][f"{lead}/{noise:g}"]
    assert set(protocol["calibration_seeds"])=={r["seed"] for r in target_info["inputs"]}
    grouped = {}
    for p in files:
        r = read(p)
        seed,arm = r["seed"],r["method"]
        assert (model,lead,noise)==(r["architecture"],r["lead"],r["noise"])
        assert seed in evaluation and p.name==f"s{seed}_{arm}.json"
        assert close(r["threshold"],target_info["threshold"])
        assert r["alpha"]==(0 if arm=="mse" else coefficient["alpha"])
        assert r["beta"]==(coefficient["beta"] if arm=="kl_smooth" else 0)
        history = [(h["step"],h["noisy_validation_rmse"]) for h in r["history"]]
        assert [s for s,_ in history]==list(range(0,401,4))
        assert first_sustained(history,r["threshold"])==r["attained_step"]
        best = min(history,key=lambda v:(v[1],v[0]))
        assert best[0]==r["best_step"] and close(best[1],r["best_val_rmse"])
        if verify_hash:
            archive=p.with_suffix(".npz")
            assert sha(archive)==r["prediction_sha256"]
            archive_check(archive,r["test"],True)
        test = r["test"]
        record = dict(kl_weight=r["alpha"],beta=r["beta"],initial_sha256=r["initial_sha256"],
                      sampler_sha256=r["sampler_sha256"],target=r["threshold"],budget=400,
                      fixed={n:test[str(n)]["clean_rmse"] for n in (93,400)},
                      best=test["best"]["clean_rmse"],hit=r["attained_step"],
                      crossing_rmse=test.get("threshold",{}).get("clean_rmse"))
        grouped.setdefault(seed,{})[arm]=record
    return grouped


def pm10(root, model, lead, verify_hash):
    cell = root/model/f"lead{lead}"
    if not (cell/"complete.json").is_file(): return None
    proto = read(cell/"protocol.json")
    assert set(proto["eval_seeds"])==set(range(4300,4316))
    assert set(proto["threshold_seeds"])==set(range(2000,2008))
    assert not set(proto["eval_seeds"]).intersection(proto["threshold_seeds"])
    assert proto["arms"]=={"mse":[0,0],"kl":[.1,0],"both":[.1,10]}
    assert proto["early_budget"]==186 and proto["validation_every"]==4
    assert close(proto["threshold"],max(proto["threshold_rule"]["per_seed_minimum_three_check_max"]))
    complete = read(cell/"complete.json")
    assert len(complete["records"])==48
    grouped = {}
    for r in complete["records"]:
        cfg = r["config"]
        seed = cfg["seed"]
        assert (cfg["model"],cfg["lead"],r["seed"])==(model,lead,seed)
        assert seed in proto["eval_seeds"] and cfg["arm"]==r["arm"]
        lab = r["arm"]; arm = "kl_smooth" if lab=="both" else lab
        assert [cfg["alpha"],cfg["beta"]]==proto["arms"][lab]
        hist=[(h["step"],h["validation_rmse"]) for h in r["validation_history"]]
        assert [s for s,_ in hist]==list(range(0,187,4))
        assert close(r["threshold"],proto["threshold"])
        assert first_sustained(hist,r["threshold"])==r["threshold_step"]
        assert r["reach"]==(r["threshold_step"] is not None)
        assert r["capped_updates"]==(r["threshold_step"] if r["reach"] else 186)
        assert r["censor_at"]==cfg["steps"]==186
        if verify_hash:
            path=cell/f"s{seed}"/lab
            assert r==read(path/"complete.json")
            archive=path/"test_predictions.npz"
            assert sha(archive)==r["prediction_sha256"]
            archive_check(archive,r["test_rmse"],False)
        test=r["test_rmse"]
        assert r["selected_steps"].get("threshold")==r["threshold_step"]
        row=dict(kl_weight=cfg["alpha"],beta=cfg["beta"],initial_sha256=r["initial_sha256"],
                 sampler_sha256=r["sampler_sha256"],target=r["threshold"],budget=cfg["steps"],
                 fixed={n:test[f"update_{n}"] for n in proto["fixed_updates"]},
                 best=None,hit=r["threshold_step"],crossing_rmse=test.get("threshold"))
        assert arm not in grouped.setdefault(seed,{})
        grouped[seed][arm]=row
    assert set(grouped)==set(proto["eval_seeds"])
    return grouped


def summaries(dataset, model, lead, noise, grouped):
    seed_rows, effects, arm_summaries = [], [], []
    for seed,arms in sorted(grouped.items()):
        require_arms(arms)
        for arm,r in arms.items():
            for step,rmse in r["fixed"].items():
                seed_rows.append(dict(dataset=dataset,model=model,lead=lead,noise=noise,seed=seed,
                   arm=arm,kl_weight=r["kl_weight"],beta=r["beta"],threshold=r["target"],
                   fixed_update=step,fixed_test_rmse=rmse,attained=r["hit"] is not None,
                   confirmed_update=r["hit"],test_rmse_at_confirmation=r["crossing_rmse"],
                   best_validation_checkpoint_test_rmse=r["best"],budget=r["budget"]))
    for arm in ARMS:
        records=[r[arm] for r in grouped.values()]
        threshold=records[0]["target"]
        budget=records[0]["budget"]
        reached=[r for r in records if r["hit"] is not None]
        arm_summaries.append(dict(dataset=dataset,model=model,lead=lead,noise=noise,arm=arm,
            n_seeds=len(records),alpha=records[0]["kl_weight"],beta=records[0]["beta"],threshold=threshold,
            test_rmse_at_93=mean(r["fixed"][93] for r in records),final_update=budget,
            test_rmse_at_final_update=mean(r["fixed"][budget] for r in records),
            attained=len(reached),unreached=len(records)-len(reached),
            mean_updates_among_attained=mean(r["hit"] for r in reached) if reached else None,
            median_updates_among_attained=median(r["hit"] for r in reached) if reached else None,
            mean_test_rmse_at_confirmation_among_attained=(
                mean(r["crossing_rmse"] for r in reached) if reached else None)))
    for left,right in PAIRS:
        base=[r[left] for r in grouped.values()]
        aug=[r[right] for r in grouped.values()]
        paired=[(a,b) for a,b in zip(base,aug) if a["hit"] is not None and b["hit"] is not None]
        common=dict(dataset=dataset,model=model,lead=lead,noise=noise,contrast=right+" minus "+left,
                    contrast_role="secondary" if (left,right)==("mse","kl_smooth") else "primary",
                    total_pairs=len(base),reference_attained=sum(a["hit"] is not None for a in base),
                    comparison_attained=sum(b["hit"] is not None for b in aug),
                    both_attained=len(paired),threshold=base[0]["target"],budget=base[0]["budget"])
        def add(endpoint,values):
            a=[x for x,y in values];b=[y for x,y in values]
            differences=[y-x for x,y in values]
            low,high=interval(differences)
            effects.append(dict(common,endpoint=endpoint,n=len(values),
                reference_mean=mean(a) if a else None,comparison_mean=mean(b) if b else None,
                mean_difference=mean(differences) if differences else None,
                paired_seed_t95_lower=low,paired_seed_t95_upper=high,
                lower_count=sum(d<0 for d in differences),tie_count=sum(d==0 for d in differences)))
        for step in base[0]["fixed"]:
            add(f"test_rmse_update_{step}",[(a["fixed"][step],b["fixed"][step]) for a,b in zip(base,aug)])
        if base[0]["best"] is not None:
            add("test_rmse_best_validation",[(a["best"],b["best"]) for a,b in zip(base,aug)])
        add("first_confirmed_update_paired_attainers",[(a["hit"],b["hit"]) for a,b in paired])
        add("test_rmse_at_own_confirmation_paired_attainers",[(a["crossing_rmse"],b["crossing_rmse"])
                                                             for a,b in paired])
    return seed_rows,effects,arm_summaries


def write_csv(path,rows):
    if not rows: return
    tmp = path.with_suffix(".tmp")
    with tmp.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pm",type=Path)
    p.add_argument("--synthetic",type=Path)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--partial",action="store_true")
    p.add_argument("--prediction-hashes",action="store_true")
    args=p.parse_args()
    if args.pm is None and args.synthetic is None: p.error("Choose --pm or --synthetic or both.")
    seed_rows,contrasts,arms,missing=[],[],[],[]
    for dataset,root in (("PM10",args.pm),("synthetic",args.synthetic)):
        if root is None: continue
        for model in MODELS:
            for lead in (4,8):
                for noise in ((None,) if dataset=="PM10" else (0,.1,.25,.5)):
                    group=(pm10(root,model,lead,args.prediction_hashes) if dataset=="PM10" else
                           synthetic(root,model,lead,noise,args.prediction_hashes))
                    if group is None:
                        missing.append([dataset,model,lead,noise])
                        continue
                    rows,summary,arm_summary=summaries(dataset,model,lead,noise,group)
                    seed_rows.extend(rows);contrasts.extend(summary);arms.extend(arm_summary)
    if missing and not args.partial: raise RuntimeError(f"Incomplete cells: {missing}")
    args.out.mkdir(parents=True,exist_ok=True)
    prefix="partial_" if missing else ""
    write_csv(args.out/(prefix+"lstm_contrasts.csv"),contrasts)
    write_csv(args.out/(prefix+"lstm_by_seed.csv"),seed_rows)
    write_csv(args.out/(prefix+"lstm_per_arm_summary.csv"),arms)
    print(json.dumps(dict(verified_seed_checkpoint_rows=len(seed_rows),contrast_rows=len(contrasts),
                          missing_cells=missing,prediction_archive_hashes_checked=args.prediction_hashes)))


if __name__=="__main__":
    main()
