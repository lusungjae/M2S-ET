"""Generate one soil scenario and paired common-driver libraries using the frozen solver."""
from pathlib import Path
import json,hashlib,sys,subprocess,os,shutil
P=Path(__file__).resolve().parent;V=P.parents[1]/'R4_validation';C=V/'C'
sha=lambda x:hashlib.sha256(x.read_bytes()).hexdigest()
a=json.loads((C/'inputs/diagnostics.json').read_text())
import scipy,numpy
print(sys.version,scipy.__version__,numpy.__version__,flush=True)
assert scipy.__version__==a['scipy'] and numpy.__version__==a['numpy']
assert sha(C/'scripts/physics.py')==a['physics_sha256']
shutil.copyfile(C/'scripts/physics.py',P/'physics.py')
src=(C/'scripts/source_tasks.py').read_text(encoding='utf8')
for b in ['linear','jointSq','jointLin']:
 x=src.replace('rs = (50+1000*(1-ws)**2)*math.exp(b)','rs = (50+1000*(1-ws)**%d)*math.exp(b)'%(2 if b=='jointSq' else 1))
 if b.startswith('joint'):
  x=x.replace('            task = uid', '''            other_rs = (50+1000*(1-ws)**%d)*math.exp(b)
            other_status = physics.solve(c,met,rc,other_rs)[1]
            task = uid'''%(1 if b=='jointSq' else 2)).replace('status=status,residual=res','status=status,other_status=other_status,residual=res').replace('all(r["status"]=="PASS" for','all(r["status"]==r["other_status"]=="PASS" for').replace('"b","status","residual"','"b","status","other_status","residual"')
 f=P/(b+'.py');f.write_text(x,encoding='utf8')
 print(b,sha(f),flush=True)
 if not (P/'lib'/b/'diagnostics.json').exists():
  subprocess.run([sys.executable,'-B',str(f),'--input',str(C/'inputs/real.csv'),'--out',str(P/'lib'/b),'--jobs','3'],check=True)
