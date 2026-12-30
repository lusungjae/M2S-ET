from common import *
from datetime import datetime,timezone
keys=sorted([f for n in ('scripts','protocol','inputs') for f in (R/n).rglob('*') if f.is_file() and f.name!='lock.json']+[R/'Supplementary_Data_2.csv',R/'Supplementary_Data_3.csv'])
files={f.relative_to(R).as_posix():sha(f) for f in keys}
assert len(list((R/'protocol/schedules').rglob('*.npz')))==30
with (R/'protocol/lock.json').open('x',encoding='utf8') as h:json.dump(dict(utc=datetime.now(timezone.utc).isoformat(),files=files),h,indent=2)
print('locked',len(keys),check_lock())
