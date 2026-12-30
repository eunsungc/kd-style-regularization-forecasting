"""Figure 13 and a retrospective analysis of early validation RMSE.

Run with Python, NumPy, SciPy and Matplotlib. Use --data for released metrics
and validation histories; --archive is an alternative for the original laboratory record.
"""
import argparse
import csv
import json
import re
import tarfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
from scipy.stats import t as student_t


HERE=Path(__file__).resolve().parent
DEFAULT_ARCHIVE=HERE.parents[1]/"lstm_kl_followup_20261211/verified/verified_lstm_20261211.tar.gz"
STEPS=np.arange(0,93,4)
ARMS=("mse","kl","kl_smooth")
CONTRASTS=(("kl","mse"),("kl_smooth","kl"),("kl_smooth","mse"))
REAL=re.compile(r"pm_results/(full_lstm|small_lstm)/lead(4|8)/s(43\d\d)/(mse|kl|both)/complete.json")
SYN=re.compile(r"synthetic_results/(full_lstm|small_lstm)_lead(4|8)_noise([0-9.]+)/s(31\d\d)_(mse|kl|kl_smooth)\.json")


def mean_ci(x):
    x=np.asarray(x,dtype=float)
    m=x.mean(axis=0)
    hw=student_t.ppf(.975,len(x)-1)*x.std(axis=0,ddof=1)/np.sqrt(len(x))
    return m,m-hw,m+hw


def read_runs(archive):
    runs={}
    with tarfile.open(archive,mode="r|gz") as f:
        for member in f:
            real,syn=REAL.fullmatch(member.name),SYN.fullmatch(member.name)
            if not real and not syn: continue
            r=json.load(f.extractfile(member))
            if real:
                model,lead,seed,arm=real.groups()
                dataset,noise="PM10",None
                hist=r["validation_history"];field="validation_rmse"
                test={93:r["test_rmse"]["update_93"],186:r["test_rmse"]["update_186"]}
                if arm=="both":arm="kl_smooth"
            else:
                model,lead,noise,seed,arm=syn.groups()
                dataset,noise="synthetic",float(noise)
                hist=r["history"];field="noisy_validation_rmse"
                test={s:r["test"][str(s)]["clean_rmse"] for s in (93,400)}
            early=[(x["step"],x[field]) for x in hist if x["step"]<=92]
            np.testing.assert_array_equal([s for s,_ in early],STEPS)
            observations=np.array([y for _,y in early])
            assert np.isfinite(observations).all()
            key=(dataset,model,int(lead),noise,int(seed),arm)
            assert key not in runs
            runs[key]=(observations,test,r["initial_sha256"],r["sampler_sha256"])
    assert len(runs)==432
    return runs


def released_runs(folder):
    """Rebuild each run from aggregate validation errors, test errors and pairing IDs."""
    def key(r):
        return (r["dataset"],r["model"],int(r["lead"]),
                float(r["noise"]) if r["noise"] else None,int(r["seed"]),r["arm"])

    def rows(name):
        with (folder/name).open(encoding="utf-8-sig",newline="") as stream:
            yield from csv.DictReader(stream)

    val={};test={};hashes={}
    for r in rows("validation_history.csv"):
        step=int(r["update"]);k=key(r)
        if step<=92:
            assert step not in val.setdefault(k,{})
            val[k][step]=float(r["validation_rmse"])
    for r in rows("lstm_by_seed.csv"):
        k=key(r);step=int(r["fixed_update"])
        if step in (93,186 if r["dataset"]=="PM10" else 400):
            assert step not in test.setdefault(k,{})
            test[k][step]=float(r["fixed_test_rmse"])
    for r in rows("run_fingerprints.csv"):
        k=key(r)
        assert k not in hashes
        hashes[k]=(r["initial_sha256"],r["sampler_sha256"])
    assert len(val)==432 and set(val)==set(test)==set(hashes)
    runs={}
    for k,v in val.items():
        assert sorted(v)==list(STEPS) and len(test[k])==2
        runs[k]=(np.array([v[s] for s in STEPS]),test[k],*hashes[k])
    return runs


def csvwrite(file, rows):
    with file.open("w",newline="",encoding="utf-8-sig") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def integrate(matrix):
    return np.sum(np.diff(STEPS)*(matrix[:,1:]+matrix[:,:-1])/2.,axis=1)/(STEPS[-1]-STEPS[0])


def analyze(runs,out):
    condition_keys=sorted({k[:4] for k in runs})
    auc=[];curves=[];test_points=[];paired_areas=[];raw_curves=[]
    for cell in condition_keys:
        dataset,model,lead,noise=cell
        seeds=sorted({key[4] for key in runs if key[:4]==cell})
        assert seeds==list(range(4300,4316) if dataset=="PM10" else range(3100,3105))
        group=dict(dataset=dataset,model=model,lead=lead,noise_ratio=noise)
        for seed in seeds:
            triple=[runs[cell+(seed,arm)] for arm in ARMS]
            assert len({(v[0][0],v[2],v[3]) for v in triple})==1
            for arm,(values,_,_,_) in zip(ARMS,triple):
                for step,val in zip(STEPS,values):
                    raw_curves.append(dict(**group,seed=seed,method=arm,update=step,validation_rmse=val))
        for candidate,baseline in CONTRASTS:
            base=np.stack([runs[cell+(s,baseline)][0] for s in seeds])
            new=np.stack([runs[cell+(s,candidate)][0] for s in seeds])
            a,b=integrate(new),integrate(base)
            d=a-b
            np.testing.assert_allclose(integrate(new-base),d,atol=1e-13)
            ci=mean_ci(d)
            pair=dict(**group,candidate=candidate,baseline=baseline)
            means,lows,highs=mean_ci(new-base)
            auc.append(dict(**pair,paired_seeds=len(seeds),baseline_area=b.mean(),
                candidate_area=a.mean(),mean_delta=ci[0],lower_t95=ci[1],upper_t95=ci[2],
                relative_to_baseline_pct=100*ci[0]/b.mean(),
                n_seeds_lower=int((d<0).sum()),n_positive_updates_mean_lower=int((means[1:]<0).sum()),
                n_positive_checks=len(STEPS)-1))
            for i,seed in enumerate(seeds):
                paired_areas.append(dict(**pair,seed=seed,baseline_area=b[i],candidate_area=a[i],area_delta=d[i]))
            for j,step in enumerate(STEPS):
                curves.append(dict(**pair,update=step,paired_seeds=len(seeds),
                    mean_delta=means[j],lower_t95=lows[j],upper_t95=highs[j]))
            for step in (93,186 if dataset=="PM10" else 400):
                x=np.array([runs[cell+(s,candidate)][1][step]-runs[cell+(s,baseline)][1][step] for s in seeds])
                m,lo,hi=mean_ci(x)
                test_points.append(dict(**pair,update=step,paired_seeds=len(seeds),
                                      mean_delta=m,lower_t95=lo,upper_t95=hi))
    csvwrite(out/"early_validation_area.csv",auc)
    csvwrite(out/"early_validation_area_by_seed.csv",paired_areas)
    csvwrite(out/"early_validation_rmse_by_seed.csv",raw_curves)
    csvwrite(out/"early_validation_contrasts.csv",curves)
    csvwrite(out/"fixed_test_contrasts.csv",test_points)
    return curves,test_points


def figure(curves,test_points,out):
    matplotlib.rcParams.update({"font.family":"DejaVu Sans","font.size":7.3,"axes.labelsize":7.5,
        "axes.titlesize":8.5,"legend.fontsize":6.8,"xtick.labelsize":6.7,"ytick.labelsize":6.7,
        "axes.spines.top":False,"axes.spines.right":False,"axes.linewidth":.6})
    colors=["#173d61","#cf5a20","#138277","#765495"]
    linestyles=["-","--","-.",":"]
    noise_levels=[0.,.1,.25,.5]
    names=["0","0.10","0.25","0.50"]
    fig,ax=plt.subplots(2,2,figsize=(5.45,3.60),sharey="row")
    fig.subplots_adjust(left=.150,right=.987,bottom=.099,top=.857,wspace=.15,hspace=.91)
    upperlegend=[Line2D([],[],color=c,ls=s,lw=1.35) for c,s in zip(colors,linestyles)]
    lowerlegend=[]
    top=sorted(row["mean_delta"] for row in curves if row["dataset"]=="synthetic" and row["model"]=="full_lstm"
               and row["candidate"]=="kl" and row["baseline"]=="mse")
    ax[0,0].set_ylim(1.09*top[0],max(.0008,1.09*top[-1]))
    def selected(rows,lead):
        return [r for r in rows if r["dataset"]=="synthetic" and r["model"]=="full_lstm" and r["lead"]==lead
                and r["candidate"]=="kl" and r["baseline"]=="mse"]
    for j,lead in enumerate((4,8)):
        curve=selected(curves,lead);test=selected(test_points,lead)
        for k,noise in enumerate(noise_levels):
            v=[r for r in curve if r["noise_ratio"]==noise]
            ax[0,j].plot(STEPS,[r["mean_delta"] for r in v],c=colors[k],ls=linestyles[k],lw=1.05)
        ax[0,j].set_xticks([0,24,48,72,92]); ax[0,j].set_xlabel("Optimizer updates",labelpad=1)
        ax[0,j].set_xlim(-1,94)
        for k,(step,mark,color) in enumerate(((93,"o","#173d61"),(400,"s","#b15421"))):
            v=sorted((r for r in test if r["update"]==step),key=lambda r:r["noise_ratio"])
            means=np.array([r["mean_delta"] for r in v])
            lo=np.array([r["lower_t95"] for r in v]);hi=np.array([r["upper_t95"] for r in v])
            x=np.arange(4)+(-.10 if k==0 else .10)
            ax[1,j].errorbar(x,means,yerr=np.vstack((means-lo,hi-means)),color=color,fmt=mark,ls="none",
                             markersize=3.7,capsize=2,elinewidth=.9,markeredgewidth=.65)
            if j==0:lowerlegend.append(Line2D([],[],marker=mark,c=color,ms=4,linestyle="none"))
        ax[1,j].set_xlim(-.35,3.35);ax[1,j].set_xticks(range(4),names)
        ax[1,j].set_xlabel("Label-noise ratio",labelpad=1)
        for i in (0,1):
            a=ax[i,j];a.axhline(0,c="#626b74",ls=(0,(3,2)),lw=.7,zorder=0)
            a.grid(axis="y",c="#d6dadd",lw=.4,zorder=0)
            a.tick_params(length=2.4,width=.55,pad=2)
            a.yaxis.set_major_locator(MaxNLocator(nbins=4,symmetric=False,prune=None))
            a.set_title(f"({chr(97+2*i+j)})  Leads {lead}–{lead+3}",loc="left",pad=2,fontweight="bold")
    ax[0,0].set_ylabel("Validation ΔRMSE")
    ax[1,0].set_ylabel("Clean test ΔRMSE")
    fig.legend(upperlegend,names,loc="upper center",bbox_to_anchor=(.56,1.011),ncol=4,
               columnspacing=1.15,handlelength=2,frameon=False,title="Label-noise ratio",title_fontsize=7)
    fig.legend(lowerlegend,["93 updates","400 updates"],loc="center",bbox_to_anchor=(.56,.441),
               ncol=2,columnspacing=1.1,frameon=False,handletextpad=.3)
    fig.savefig(out/"Figure13_Early_LSTM.png",dpi=330,facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    source=parser.add_mutually_exclusive_group()
    source.add_argument("--archive",type=Path)
    source.add_argument("--data",type=Path,help="released validation histories and seed-level tables")
    parser.add_argument("--out",type=Path,default=HERE)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    runs=released_runs(args.data) if args.data else read_runs(args.archive or DEFAULT_ARCHIVE)
    histories,heldout=analyze(runs,args.out)
    figure(histories,heldout,args.out)
