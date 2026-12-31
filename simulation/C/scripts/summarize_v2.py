"""Summarize predeclared contrasts from C. No calls to solver or training code."""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"reports"
SITES=["ES_LM1","ES_LgS","FR_Pue"]
KEY=["template_site","task","time"]
FIELDS=["snc","sns","Rn_C","Rn_S","Rn","G","T_C","T_S","T_AC","T_R","H","LE","H_C","H_S","LE_C","LE_S"]
NAMES=["original","alternative","horizontal","targeted"]
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def js(path):return json.loads(path.read_text(encoding="utf-8-sig"))
def read(path):return pd.read_csv(path,encoding="utf-8-sig",float_precision="round_trip")
def output(name,frame):
    df=pd.DataFrame(frame)
    df.to_csv(OUT/(name+".csv"),index=False,encoding="utf-8-sig")
    return df
def close(a,b,tol=1e-10):
    np.testing.assert_allclose(a,b,rtol=0,atol=tol,equal_nan=False)


def manifest():
    files=["scripts/summarize_v2.py","checks/radiation.json","freeze/radiation.json",
           "freeze/runtime.json","inputs/alternative.json"]
    for name in NAMES:
        files += ["freeze/v2_"+name+".json","libraries/"+name+"/diagnostics.json"]
    return {f:digest(ROOT/f) for f in files}


def verify():
    assert manifest()==js(ROOT/"freeze/summaries_v2.json")
    rad=js(ROOT/"checks/radiation.json")
    assert rad["freeze"]==digest(ROOT/"freeze/radiation.json")
    for branch,r in rad["branches"].items():
        assert r["driver_sha256"]==digest(ROOT/f"checks/radiation_{branch}.csv")
        assert r["max_abs_energy_error"]<1e-9 and r["max_abs_incident_error"]<1e-9
    for branch in NAMES:
        freeze=ROOT/f"freeze/v2_{branch}.json"
        run=ROOT/f"libraries/{branch}"
        meta=js(run/"diagnostics.json")
        assert meta["freeze_sha256"]==digest(freeze)
        for path,h in js(freeze)["config"]["files"].items(): assert digest(ROOT/path)==h
        for path,h in meta["hashes"].items(): assert digest(run/path)==h
        if branch=="original": assert all(meta["bitwise_identity"].values())
        else: assert meta["hashes"]["real.csv"]==rad["branches"][branch]["real_sha256"]


def units(k):
    if k in ["T_C","T_S","T_AC","T_R"]:return "K"
    if "fraction" in k or k=="clear_ratio":return "1"
    return "W m-2"


def stats(rows,scope,branch,site,measure,a,b):
    assert len(a)==len(b) and len(a)>0
    a,b=np.asarray(a,float),np.asarray(b,float)
    diff=b-a
    assert np.isfinite(diff).all()
    low,median,high=np.quantile(diff,[.05,.5,.95])
    rows.append(dict(branch=branch,scope=scope,site=site,measure=measure,unit=units(measure),
                     n=len(a),original_mean=a.mean(),branch_mean=b.mean(),mean_delta=diff.mean(),
                     mean_abs_delta=abs(diff).mean(),rms_delta=np.sqrt((diff**2).mean()),
                     q05_delta=low,median_delta=median,q95_delta=high,
                     min_delta=diff.min(),max_delta=diff.max(),max_abs_delta=abs(diff).max()))


def radiation():
    data,summary=[],[]
    base=read(ROOT/"checks/radiation_original.csv")
    for branch in js(ROOT/"inputs/alternative.json")["branches"]:
        t=read(ROOT/f"checks/radiation_{branch}.csv")
        assert len(base)==len(t)==180 and t.record_id.equals(base.record_id)
        if branch=="original":continue
        fields=list(t.columns[t.columns.get_loc("w"):])
        for site in ["ALL"]+SITES:
            sel=base.site.eq(site) if site!="ALL" else np.ones(len(t),bool)
            for k in fields:stats(summary,"drivers",branch,site,k,base.loc[sel,k],t.loc[sel,k])
        row=t[["site","time","record_id"]].copy()
        row["branch"]=branch
        for k in fields: row["delta_"+k]=t[k]-base[k]
        data.append(row)
    output("radiation_deltas",pd.concat(data,ignore_index=True))
    return output("radiation_summary",summary)


def check_fold_data(branch,t):
    base=ROOT/"libraries"/branch
    ref=read(base/"real.csv")
    copies=[]
    for site in SITES:
        x=read(base/f"{site}.csv")
        assert len(x)==1824 and x.held.eq(site).all() and x.template_site.ne(site).all()
        assert x.task.nunique()==152 and x.groupby("task").size().eq(12).all()
        assert not x.duplicated("row_id").any()
        assert x.groupby("task").time.nunique().eq(12).all()
        assert x.status.eq("PASS").all() and x.slot.eq(np.arange(len(x))%12).all()
        copies.append(x.drop(columns="held"))
    combined=pd.concat(copies,ignore_index=True)
    assert combined.groupby(KEY).size().eq(2).all()
    rows=combined.drop_duplicates().set_index(KEY).sort_index()
    assert len(rows)==2736 and not rows.index.duplicated().any()
    used=t[t.used.eq(1)].set_index(KEY).sort_index()
    assert rows.index.equals(used.index)
    for k,j in zip("snc sns rn rnc rns g h_obs le_obs hc hs lec les lst_k".split(),
                   "snc sns Rn Rn_C Rn_S G H LE H_C H_S LE_C LE_S T_R".split()):
        close(rows[k],used[j])
    with_inputs=t.merge(ref[["site","time","snc","sns"]].rename(columns={"site":"template_site"}),
                        on=["template_site","time"],validate="m:1",suffixes=("", "_input"))
    assert len(with_inputs)==len(t)
    for k in ("snc","sns"):close(with_inputs[k],with_inputs[k+"_input"])
    return rows.reset_index()


def quality(branch,kind,t,summary):
    p=t.status.eq("PASS")
    assert not t.duplicated(KEY).any()
    assert set(t.status)<= {"PASS","ROOT_RESIDUAL","CONDENSATION","TEMPERATURE_SCOPE","ACTIVE_BOUND","NONFINITE"}
    assert (t.loc[p,"residual"]<=1e-7).all()
    assert t.loc[p,["LE_C","LE_S"]].ge(0).all().all()
    for k in ["T_C","T_S","T_AC"]: assert t.loc[p,k].between(250,360).all()
    pairs=t.assign(ok=p).groupby(["template_site","family_id","time"])
    assert pairs.size().eq(2).all()
    assert pairs.ok.transform("all").eq(t.paired_pass).all()
    u=t.loc[p].copy()
    checks={"c":abs(u.Rn_C-u.H_C-u.LE_C),"s":abs(u.Rn_S-u.G-u.H_S-u.LE_S),
            "total":abs(u.Rn-u.G-u.H-u.LE)}
    close(u.Rn_C+u.Rn_S,u.Rn)
    close(u.G,.35*u.Rn_S)
    close(u.H_C+u.H_S,u.H)
    close(u.LE_C+u.LE_S,u.LE)
    assert checks["c"].max()<2.01e-5 and checks["s"].max()<2.01e-5 and checks["total"].max()<4.01e-5
    for site in ["ALL"]+SITES:
        x=t if site=="ALL" else t[t.template_site.eq(site)]
        ok=x.status.eq("PASS")
        good=x.paired_pass.eq(1)
        kept=int(x.used.sum()) if "used" in x else None
        summary.append(dict(branch=branch,scope=kind,site=site,n_trials=len(x),
            pass_individual=int(ok.sum()),pass_pct=100*ok.mean(),fail=int((~ok).sum()),
            failed_residual=int(x.status.eq("ROOT_RESIDUAL").sum()),
            retry_trials=int(x.retries.gt(0).sum()),retry_pass=int((ok & x.retries.gt(0)).sum()),
            pass_unpaired=int((ok & ~good).sum()),n_pair_attempts=len(x)//2,
            success_pairs=int(good.sum()//2),pair_pass_pct=100*good.mean(),
            n_records_in_pairs=int(good.sum()),retained_in_library=kept,
            max_scaled_residual=x.loc[ok,"residual"].max(),
            **{"max_abs_"+k+"_balance":v.loc[x.index[ok]].max() for k,v in checks.items()}))


def compare():
    fixed,actual,retained={},{},{}
    quality_rows,transition,flux,selection,delta,composition,matched_status,library_changes=[],[],[],[],[],[],[],[]
    for b in NAMES:
        t=read(ROOT/f"libraries/{b}/attempts.csv")
        f=read(ROOT/f"libraries/{b}/fixed_attempts.csv")
        assert len(f)==3260 and t.used.sum()==2736
        retained[b]=check_fold_data(b,t)
        quality(b,"fixed",f,quality_rows)
        quality(b,"rescreened",t,quality_rows)
        actual[b]=t.set_index(KEY)
        fixed[b]=f.set_index(KEY)
    a=fixed["original"]
    assert a.status.eq("PASS").sum()==2784
    for b in NAMES[1:]:
        u=fixed[b]
        assert a.index.equals(u.index)
        for k in ["order","ell","b"]:close(a[k],u[k])
        common=a.index.intersection(actual[b].index)
        assert len(a)-len(common)==int(u.additional_for_fixed_set.sum())
        for col in ["status","paired_pass"]:assert u.loc[common,col].equals(actual[b].loc[common,col])
        for col in FIELDS:close(u.loc[common,col],actual[b].loc[common,col])
        left=actual["original"].query("used == 1")
        right=actual[b].query("used == 1")
        both=left.index.intersection(right.index)
        mask=a.status.eq("PASS") & u.status.eq("PASS")
        pairmask=a.paired_pass.eq(1)&u.paired_pass.eq(1)
        selected=a.index.isin(both)
        assert selected.sum()==(u.retained_in_original.eq(1)&u.retained_after_rescreening.eq(1)).sum()
        assert np.all(~selected|pairmask)
        full=u[["family_id","order","status","paired_pass","retained_in_original",
                "retained_after_rescreening","additional_for_fixed_set"]].copy()
        full["branch"]=b
        full["original_status"]=a.status
        full["original_paired_pass"]=a.paired_pass
        full["common_pass"]=mask
        full["common_pair"]=pairmask
        full["common_retained"]=selected
        full["rescreened_attempted"]=full.index.isin(common)
        matched_status.append(full.reset_index())
        z=full[mask].copy()
        for field in FIELDS:z["delta_"+field]=u.loc[mask,field]-a.loc[mask,field]
        delta.append(z.reset_index())
        for site in ["ALL"]+SITES:
            site_mask=a.index.get_level_values("template_site").isin(SITES if site=="ALL" else [site])
            pick=lambda x:x if site=="ALL" else x[x.index.get_level_values("template_site")==site]
            for flag,first,second in [("individual",a.status.eq("PASS"),u.status.eq("PASS")),
                                      ("paired_records",a.paired_pass.eq(1),u.paired_pass.eq(1))]:
                transition.append(dict(branch=b,site=site,comparison=flag,n=int(site_mask.sum()),
                  both_pass=int((site_mask&first&second).sum()),lost=int((site_mask&first&~second).sum()),
                  gained=int((site_mask&~first&second).sum()),both_fail=int((site_mask&~first&~second).sum())))
            for scope,condition in [("fixed_common_pass",mask),("fixed_common_pairs",pairmask),("common_retained",selected)]:
                keep=condition&site_mask
                for k in FIELDS:stats(flux,scope,b,site,k,a.loc[keep,k],u.loc[keep,k])
            l,r=pick(left),pick(right)
            ta,tb=pick(actual["original"]),pick(actual[b])
            shared=l.index.intersection(r.index)
            assert len(l)==len(r)
            selection.append(dict(branch=b,site=site,n_original_attempts=len(ta),n_branch_attempts=len(tb),
                extra_for_fixed=len(ta.index.difference(tb.index)),extra_after_rescreen=len(tb.index.difference(ta.index)),
                n_original_retained=len(l),n_branch_retained=len(r),shared_retained=len(shared),
                removed=len(l.index.difference(r.index)),added=len(r.index.difference(l.index)),
                stations_dates_original=len(l.index.droplevel("task").unique()),
                stations_dates_branch=len(r.index.droplevel("task").unique())))
            for k in FIELDS:
                composition.append(dict(branch=b,site=site,measure=k,unit=units(k),
                    n_retained=len(l),original_mean=l[k].mean(),branch_mean=r[k].mean(),
                    difference_of_means=r[k].mean()-l[k].mean()))
        orig=retained["original"].set_index("row_id")
        new=retained[b].set_index("row_id")
        assert orig.index.is_unique and new.index.is_unique and set(orig.index)==set(new.index)
        new=new.reindex(orig.index)
        mismatch=orig.time.ne(new.time)
        changes=orig.loc[mismatch,["template_site","task","slot","time"]].copy()
        changes["branch_time"]=new.loc[mismatch,"time"]
        changes["branch"]=b
        library_changes.append(changes.reset_index())
    output("fixed_status",pd.concat(matched_status,ignore_index=True))
    output("paired_flux_deltas",pd.concat(delta,ignore_index=True))
    output("retained_means",composition)
    output("changed_slots",pd.concat(library_changes,ignore_index=True))
    summaries=[output(name,rows) for name,rows in [("success",quality_rows),("transitions",transition),
                      ("selection",selection),("flux_summary",flux)]]
    for t in summaries[:3]:print(t[t.site.eq("ALL")].round(6).to_string(index=False))
    return summaries


if __name__=="__main__":
    assert __debug__
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=["freeze","run"])
    args=parser.parse_args()
    if args.action=="freeze":
        with (ROOT/"freeze/summaries_v2.json").open("x",encoding="utf-8") as f:
            json.dump(manifest(),f,indent=2)
    else:
        verify()
        radiation()
        compare()
        out={p.name:digest(p) for p in sorted(OUT.glob("*.csv"))}
        (OUT/"SHA256.json").write_text(json.dumps(out,indent=2)+"\n",encoding="utf-8")
