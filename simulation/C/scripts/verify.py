"""Offline audit of existing shortwave and simulation files. No solver or training imports."""
import csv
import json
import hashlib
from pathlib import Path
from collections import Counter, defaultdict
from statistics import fmean

C = Path(__file__).resolve().parents[1]
FULL = ["original", "targeted", "alternative", "horizontal"]
SITES = ("ES_LM1", "ES_LgS", "FR_Pue")
RADIATION = ("snc", "sns", "rnc", "rns", "rn", "g")
TARGETS = {"snc":"snc", "sns":"sns", "rn":"Rn", "rnc":"Rn_C", "rns":"Rn_S",
           "lst_k":"T_R", "h_obs":"H", "le_obs":"LE", "g":"G", "hc":"H_C",
           "hs":"H_S", "lec":"LE_C", "les":"LE_S", "ell":"ell", "b":"b"}

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))
def js(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))
def hashes(root, filemap):
    for file, h in filemap.items():
        assert digest(root / file)==h, file
def key(r):
    return r["template_site"], r["task"], r["time"]
def same(r, a, b):
    assert abs(float(r[a])-b) <= 1e-10
def run():
    assert __debug__
    hashes(C, js(C/"freeze/radiation.json")["config"]["files"])
    hashes(C, js(C/"freeze/summaries_v2.json"))
    hashes(C/"reports", js(C/"reports/SHA256.json"))
    input_data = read(C/"inputs/real.csv")
    assert Counter(r["site"] for r in input_data) == dict(zip(SITES,[66,46,68]))
    rad = js(C/"checks/radiation.json")
    assert rad["freeze"]==digest(C/"freeze/radiation.json")
    for branch, meta in rad["branches"].items():
        path = C/f"checks/radiation_{branch}.csv"
        assert meta["driver_sha256"]==digest(path)
        data = read(path)
        assert len(data)==180
        for x,y in zip(input_data,data):
            assert all(x[k]==y[k] for k in ("record_id","site","time"))
            same(x, "sw", float(y["direct"])+float(y["diffuse"]))
            same(x, "sw", sum(float(y[k]) for k in ("snc","sns","reflected")))
            streams = ["vis_direct","vis_diffuse","nir_direct","nir_diffuse"]
            same(x, "sw", sum(float(y[k]) for k in streams))
            for stream in streams:
                same(y,stream,sum(float(y[t+"_"+stream]) for t in ("canopy","soil","reflected")))
        if branch in FULL:
            path = C/f"libraries/{branch}/real.csv"
            real = read(path)
            assert len(real)==180
            for x,y,z in zip(input_data,data,real):
                assert list(x)==list(z)
                assert all(x[k]==z[k] for k in x if k not in RADIATION)
                for k in RADIATION:
                    same(z,k,float(y[k]))
                same(z,"rn",float(z["rnc"])+float(z["rns"]))
                same(z,"g",.35*float(z["rns"]))
    print("PASS  six 180-row incident/absorbed stream checks and four real.csv files")
    originals = {}
    kept = {}
    for b in FULL:
        out = C/"libraries"/b
        freeze = C/f"freeze/v2_{b}.json"
        meta = js(out/"diagnostics.json")
        assert meta["freeze_sha256"]==digest(freeze)
        hashes(C, js(freeze)["config"]["files"])
        hashes(out, meta["hashes"])
        if b=="original":
            assert all(meta["bitwise_identity"].values())
            archived = js(C/"inputs/original_hashes.json")["inputs_relative_to_experiments"]
            for f in ["solver_audit.csv"]+[s+".csv" for s in SITES]:
                assert archived["regional_flux_stage16/prior/"+f] == digest(out/f)
        attempted = read(out/"attempts.csv")
        fixed = read(out/"fixed_attempts.csv")
        assert len(fixed)==3260 and len(set(map(key,fixed)))==3260
        if b=="original":
            originals = fixed
        assert all(key(x)==key(y) and all(x[k]==y[k] for k in ("ell","b","order","family_id"))
                   for x,y in zip(fixed,originals))
        tried = {key(x):x for x in attempted}
        assert len(tried)==len(attempted)
        for x in fixed:
            assert (key(x) not in tried) == (x["additional_for_fixed_set"]=="1")
            if key(x) in tried:
                assert all(x[k]==tried[key(x)][k] for k in ("status","residual","snc","sns","H","LE"))
        families = defaultdict(list)
        for j in range(0,len(attempted),2):
            a,both = attempted[j:j+2]
            assert (a["family_id"],a["time"])==(both["family_id"],both["time"])
            pair = str(int(a["status"]==both["status"]=="PASS"))
            assert a["paired_pass"]==both["paired_pass"]==pair
            families[a["family_id"]].append((a,both))
        expected = []
        for fid, dates in families.items():
            assert len(dates)<=24 and [int(x[0]["order"]) for x in dates]==list(range(len(dates)))
            passed = [pair for pair in dates if pair[0]["paired_pass"]=="1"]
            assert len(passed)<=12
            if len(passed)==12:
                assert passed[-1]==dates[-1]
                for response in range(2):
                    expected.extend(pair[response] for pair in passed)
            else:
                assert len(dates)==24
        assert len(expected)==2736
        selected = {key(x):x for x in attempted if x["used"]=="1"}
        assert set(map(key,expected))==set(selected)
        assert len({(x["template_site"],x["time"]) for x in expected})==159
        kept[b]=selected
        for s in SITES:
            rows = read(out/(s+".csv"))
            assert len(rows)==1824 and len({r["task"] for r in rows})==152
            assert all(r["held"]==s and r["template_site"]!=s for r in rows)
            assert list(map(key,rows))==[key(x) for x in expected if x["template_site"]!=s]
            for r in rows:
                a = selected[key(r)]
                assert r["status"]=="PASS" and all(r[k]==a[v] for k,v in TARGETS.items())
        print("PASS ", b, "fixed, independently screened, accepted records, fold order and targets")
    joint = sorted(set.intersection(*(set(m) for m in kept.values())))
    assert len(joint)==2718
    for b in FULL[1:]:
        fields = ["Rn","T_C","T_S","H","LE"]
        vals = [fmean(abs(float(kept[b][k][f])-float(kept["original"][k][f])) for k in joint) for f in fields]
        print("Shared retained",b,len(joint),dict(zip(fields,vals)))
    print("PASS  all files verified")
if __name__=="__main__":
    run()
