"""Reproduce Tables 14 and 15 and verify threshold decisions from released aggregate errors."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean, stdev

from scipy.stats import t


def load(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with path.open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(data, out):
    def key(row):
        return (row["dataset"],row["model"],int(row["lead"]),row["noise"],
                int(row["seed"]),row["arm"])
    cases={}
    for r in load(data/"lstm_by_seed.csv"):
        k=key(r)
        case=cases.setdefault(k,dict(
            hit=int(r["confirmed_update"]) if r["confirmed_update"] else None,history=[],
            crossing_rmse=float(r["test_rmse_at_confirmation"]) if r["test_rmse_at_confirmation"] else None,
            target=float(r["threshold"]),test={}))
        step=int(r["fixed_update"])
        assert step not in case["test"]
        case["test"][step]=float(r["fixed_test_rmse"])
    for row in load(data/"validation_history.csv"):
        cases[key(row)]["history"].append((int(row["update"]),float(row["validation_rmse"])))
    assert len(cases)==432
    for k,v in cases.items():
        history=sorted(v["history"])
        assert [u for u,_ in history]==list(range(0,185 if k[0]=="PM10" else 401,4))
        first=next((history[j][0] for j in range(3,len(history))
                    if max(error for _,error in history[j-2:j+1])<=v["target"]),None)
        assert v["hit"]==first and (first is None)==(v["crossing_rmse"] is None),k
    fingerprints={key(r):(r["initial_sha256"],r["sampler_sha256"])
                  for r in load(data/"run_fingerprints.csv")}
    assert set(fingerprints)==set(cases)
    groups={k[:-1] for k in cases}
    assert len(groups)==144
    for group in groups:
        tags=("mse","kl","kl_smooth")
        assert len({fingerprints[group+(a,)] for a in tags})==1
        assert len({min(cases[group+(a,)]["history"])[1] for a in tags})==1

    def paired(d, precision):
        estimate=mean(d);h=t.ppf(.975,len(d)-1)*stdev(d)/len(d)**.5
        return [f"{v:.{precision}f}" for v in (estimate,estimate-h,estimate+h)]

    table14=[];table15=[]
    for arch in ("full_lstm","small_lstm"):
        for lead in (4,8):
            pairs=[(cases[("PM10",arch,lead,"",s,"kl")],cases[("PM10",arch,lead,"",s,"kl_smooth")])
                   for s in range(4300,4316)]
            both=[(a,b) for a,b in pairs if a["hit"] is not None and b["hit"] is not None]
            assert len(both)==16
            step=paired([b["hit"]-a["hit"] for a,b in both],2)
            rmse=paired([b["crossing_rmse"]-a["crossing_rmse"] for a,b in both],3)
            table14.append(dict(model=arch,leads=f"{lead}–{lead+3}",
                mean_KL_updates=f"{mean(a['hit'] for a,b in both):.2f}",
                mean_Both_updates=f"{mean(b['hit'] for a,b in both):.2f}",
                delta_updates=step[0],updates_lower=step[1],updates_upper=step[2],
                delta_RMSE=rmse[0],RMSE_lower=rmse[1],RMSE_upper=rmse[2]))
            counts=dict(model=arch,leads=f"{lead}–{lead+3}")
            for update in (93,400):
                for cand,base in (("kl","mse"),("kl_smooth","kl")):
                    deltas=[]
                    for noise in ("0","0.1","0.25","0.5"):
                        keys=[("synthetic",arch,lead,noise,s) for s in range(3100,3105)]
                        deltas.append(mean(cases[k+(cand,)]["test"][update]-cases[k+(base,)]["test"][update]
                                           for k in keys))
                    counts[f"step{update}_{cand}_improved"]=f"{sum(x<0 for x in deltas)}/4"
            table15.append(counts)
    out.mkdir(parents=True,exist_ok=True)
    write(out/"table14.csv",table14)
    write(out/"table15.csv",table15)
    print(json.dumps({"verified_runs":len(cases),"matched_seed_groups":len(groups),
                      "validation_crossings_checked":len(cases),"tables":[14,15]}))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    run(args.data,args.out)
