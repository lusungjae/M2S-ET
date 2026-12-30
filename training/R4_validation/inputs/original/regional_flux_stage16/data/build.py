"""Assemble the established three-site development cohort without using tower forcings."""
import json
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
JOINT = ROOT/"ts_pinn_joint/data"
MET = ROOT/"experiments/conditional_inversion_20261211/data_preparation"
FILES = [JOINT/"inputs.csv",JOINT/"contexts.json",JOINT/"reference_development.csv",
         MET/"overpass_inputs.csv",MET/"hourly_environment.csv"]
SITES = {"ES_LM1":(39.94269,-5.778683,9,8.),"ES_LgS":(37.0979,-2.9658,7,.2),
         "FR_Pue":(43.7413,3.5957,2,5.5)}


def main():
    keys = ["site","date"]
    select = pd.read_csv(FILES[0],usecols=["record_id","site","eligible_development"])
    ids = select.index[select.eligible_development]
    assert len(ids)==180 and set(select.loc[ids,"site"])==set(SITES)
    keep = "record_id site date year sensor overpass_time_utc physics_landcover_code physics_height_m input__f_c input__f_g lst_k air_temperature_k wind_m_s vpd_kpa shortwave_w_m2 longwave_w_m2 pressure_pa actual_vapor_pressure_kpa lai root_zone_soil_moisture vza_deg sza_deg h_obs_w_m2 le_obs_w_m2 et_daily_obs_mm_day daily_le_archive_qc daily_et_factor_mm_day_per_w_m2 H_F_MDS_QC LE_F_MDS_QC".split()
    d = pd.read_csv(FILES[0],usecols=keep,skiprows=lambda i:i>0 and i-1 not in ids)
    assert not d.duplicated(keys).any() and d.sensor.eq("Aqua").all()
    assert d.H_F_MDS_QC.eq(0).all() and d.LE_F_MDS_QC.eq(0).all()
    ctx = json.loads(FILES[1].read_text(encoding="utf8"))
    pt = pd.read_csv(FILES[2],usecols="record_id site date valid_reference h_pred_w_m2 le_pred_w_m2 failure_reason".split())
    d = d.merge(pt,on=keys+["record_id"],validate="1:1")
    x = pd.read_csv(FILES[3],low_memory=False)
    x = x.loc[x.site.isin(SITES)&x.sensor.eq("Aqua")].copy()
    assert not x.duplicated(keys).any()
    wp = np.where(x.site.eq("ES_LM1"),.151,.133)
    fc = np.where(x.site.eq("ES_LM1"),.347,.382)
    x["ws"] = np.clip((x.met_soil_water_layer_1-wp)/(fc-wp),.04,.98)
    x["wr"] = np.clip((x.sm_root_0_100cm-wp)/(fc-wp),.04,.98)
    x["time"] = pd.to_datetime(x.utc_time,utc=True).dt.strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    hist = x.loc[x.lst_strict_valid&x.time_valid&x.meteorology_interp_valid,["site","time","LST_K","wr","ws","met_downward_shortwave_hourly","met_downward_longwave_hourly"]].copy()
    hist.columns = ["site","time","lst_k","wr","ws","sw","lw"]
    assert not hist.isna().any().any() and not hist.duplicated(["site","time"]).any()
    for site,(lat,lon,lc,h) in SITES.items():
        xx = x.loc[x.site==site]
        dd = d.loc[d.site==site]
        assert np.allclose(xx.latitude,lat,rtol=0,atol=1e-6) and np.allclose(xx.longitude,lon,rtol=0,atol=1e-6)
        assert dd.physics_height_m.eq(h).all() and dd.physics_landcover_code.eq(lc).all()
    d = d.merge(x,on=keys+["sensor","year"],suffixes=("","_new"),validate="1:1")
    assert len(d)==180
    assert (pd.to_datetime(d.overpass_time_utc,utc=True)==pd.to_datetime(d.utc_time,utc=True)).all()
    for idx,j in [("lst_k","LST_K"),("shortwave_w_m2","met_downward_shortwave_hourly"),
                  ("longwave_w_m2","met_downward_longwave_hourly"),("root_zone_soil_moisture","sm_root_0_100cm")]:
        np.testing.assert_allclose(d[idx],d[j],atol=1e-7,rtol=0)
    np.testing.assert_allclose(d.input__f_c,1-np.exp(-.5*d.lai))
    hourly = pd.read_csv(FILES[4],usecols=["site","utc_time","downward_shortwave_hourly"])
    hourly = hourly[hourly.site.isin(SITES)].copy()
    dt = pd.to_datetime(hourly.utc_time,utc=True)
    assert dt.dt.minute.eq(0).all() and not hourly.duplicated(["site","utc_time"]).any()
    hourly["date"] = dt.dt.strftime("%Y-%m-%d")
    q = hourly.downward_shortwave_hourly
    hourly["sw_used"] = q.mask((q<0)&(q>=-3./3600.),0)
    daily = hourly.groupby(keys).sw_used.agg(["mean","count"]).rename(columns={"mean":"sw_day"})
    d = d.merge(daily.reset_index(),on=keys,validate="1:1")
    assert len(d)==180 and d["count"].eq(24).all() and d.sw_day.gt(0).all()
    data = pd.DataFrame(dict(site=d.site,time=d.time,date=d.date,sensor=d.sensor,year=d.year,ta_k=d.air_temperature_k,
        lst_k=d.lst_k,wind=d.wind_m_s,vpd_kpa=d.vpd_kpa,sw=d.shortwave_w_m2,lw=d.longwave_w_m2,lai=d.lai,
        fc=d.input__f_c,wr=d.wr,ws=d.ws,pressure_pa=d.pressure_pa,ea_kpa=d.actual_vapor_pressure_kpa,
        h_c=d.physics_height_m,h_c_m=d.physics_height_m,vza=d.vza_deg,sza=d.sza_deg,fg=d.input__f_g))
    for col,name in zip("snc sns emis_c emis_s albl taudl f_theta".split(),"Sn_C Sn_S emis_C emis_S albl taudl f_theta".split()):
        data[col] = [ctx[k][name] for k in d.record_id]
    lc = data.emis_c*5.670373e-8*data.lst_k**4
    ls = data.emis_s*5.670373e-8*data.lst_k**4
    data["rnc"] = data.snc+(1-data.albl)*(1-data.taudl)*(data.lw+ls)-2*(1-data.taudl)*lc
    data["rns"] = data.sns+data.emis_s*(data.taudl*data.lw+(1-data.taudl)*lc)-ls
    data["rn"] = data.rnc+data.rns
    data["g"] = .35*data.rns
    data["h_pt"] = d.h_pred_w_m2.where(d.valid_reference)
    data["le_pt"] = d.le_pred_w_m2.where(d.valid_reference)
    data["pt_valid"] = d.valid_reference
    data["pt_reason"] = d.failure_reason.fillna("PASS")
    data["h_obs"] = d.h_obs_w_m2
    data["le_obs"] = d.le_obs_w_m2
    data["et_obs"] = d.et_daily_obs_mm_day
    data["sw_day"] = d.sw_day
    data["et_factor"] = d.daily_et_factor_mm_day_per_w_m2*d.sw_day/data.sw
    data["record_id"] = d.record_id
    data["theta_root"] = d.sm_root_0_100cm
    data["theta_surface"] = d.met_soil_water_layer_1
    data["latitude"] = d.latitude
    data["longitude"] = d.longitude
    data["landcover"] = d.physics_landcover_code
    assert np.isfinite(data.drop(columns=["h_pt","le_pt","et_obs"]).select_dtypes("number")).all().all()
    assert data.sw.gt(0).all() and (data.et_obs.notna()==d.daily_le_archive_qc.ge(.8)).all()
    data.sort_values(["site","time"]).to_csv(OUT/"real.csv",index=False)
    hist.sort_values(["site","time"]).to_csv(OUT/"history.csv",index=False)
    (OUT/"sources.json").write_text(json.dumps({p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in FILES},indent=2),encoding="utf8")
    print(data.groupby("site")[["h_obs","le_obs","le_pt","et_obs"]].count(),hist.groupby("site").size())
    print(data.groupby("site")[["wr","ws","rn","g","et_factor"]].agg(["min","max"]).to_string())


if __name__=="__main__":
    main()
