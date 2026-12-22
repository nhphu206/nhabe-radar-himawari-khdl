import copy, json, time, hashlib, sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path('src/02_tien_xu_ly').resolve()))
from nhabe_preprocessing.config import load_config
from nhabe_preprocessing.common_grid import build_common_grid
from nhabe_preprocessing.radar import read_radar, scan_metadata, classify_signature, extract_cappi
import pyart
config=load_config(); grid=build_common_grid(config)
radar_dir=Path('data/raw/radar/2025 Pro-Raw T08/01')
files={'A':'NHB250801000007.RAWLTHU','B':'NHB250801000303.RAWLTHY'}
bounds=[(0,25),(25,50),(50,75),(75,100),(100,120),(120,150),(150,200)]
result={'description':'New controlled comparison; two radar volumes on 2025-08-01, not a recreation of historical 5-day experiment','pyart_version':pyart.__version__,'min_radius_m':config['radar_processing']['min_radius_m'],'configuration_sha256':hashlib.sha256(Path('configs/pipeline.yaml').read_bytes()).hexdigest(),'extent_km':[400,400],'shape':[1,256,256],'altitudes_m':[1000,2000,3000],'boundaries':'first 0<=r<=25 km, subsequent lower<r<=upper','inputs':{},'results':[]}
for label,name in files.items():
 path=radar_dir/name; raw_hash=hashlib.sha256(path.read_bytes()).hexdigest(); radar=read_radar(path); meta=scan_metadata(radar); sig=classify_signature(meta,config)
 if sig!=label: raise ValueError(f'Expected {label}, got {sig}')
 result['inputs'][label]={'file':name,'sha256_before':raw_hash,'signature':sig}
 for z in [1000,2000,3000]:
  c=copy.deepcopy(config); c['radar_processing']['grid_z_m_above_grid_origin']=z
  start=time.perf_counter(); values,valid,support=extract_cappi(radar,meta,grid,c);elapsed=time.perf_counter()-start
  if not np.array_equal(valid,np.isfinite(values)): raise ValueError('Unexpected valid mask')
  rings=[]
  for low,high in bounds:
   r=grid.radius; mask=((r>=0) if low==0 else (r>low*1000))&(r<=high*1000)
   total=int(mask.sum()); count=int((mask&valid).sum())
   rings.append({'ring_km':[low,high],'total':total,'valid':count,'masked':total-count,'valid_percent':100*count/total if total else None})
  result['results'].append({'signature':label,'height_m':z,'runtime_seconds':elapsed,'rings':rings})
  print(label, z, 'm', [(q['ring_km'], round(q['valid_percent'],2)) for q in rings], flush=True)
 result['inputs'][label]['sha256_after']=hashlib.sha256(path.read_bytes()).hexdigest()
 if result['inputs'][label]['sha256_after']!=raw_hash:raise RuntimeError('Raw file hash changed')
Path('output/experiments/altitude_20261104_two_volumes').mkdir(parents=True,exist_ok=True)
Path('output/experiments/altitude_20261104_two_volumes/results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
print('RESULTS output/experiments/altitude_20261104_two_volumes/results.json',flush=True)
