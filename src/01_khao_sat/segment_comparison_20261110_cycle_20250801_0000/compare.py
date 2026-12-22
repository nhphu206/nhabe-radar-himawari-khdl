import argparse
from pathlib import Path
import sys,json,hashlib,time,gc
import numpy as np
from importlib.metadata import version
root = Path(__file__).resolve().parents[3]
parser = argparse.ArgumentParser(description="Đối chiếu S04/S05 với đủ 10 phân đoạn Himawari.")
parser.add_argument("output", type=Path, help="Thư mục mới để lưu kết quả")
out = parser.parse_args().output.resolve()
out.mkdir(parents=True, exist_ok=False)
sys.path.insert(0, str(root / "src/02_tien_xu_ly"))
from nhabe_preprocessing.config import load_config
from nhabe_preprocessing.common_grid import build_common_grid
from nhabe_preprocessing.himawari import hsd_filename
from satpy import Scene,DataQuery
cfg=load_config(root/'configs/pipeline.yaml');grid=build_common_grid(cfg);settings=cfg['himawari'];date='20250801';cycle='0000'
folder=root/'data/raw/himawari'/date/cycle
bands=settings['bands']; segments=[f'{i:02d}' for i in range(1,11)]
files={b:[folder/hsd_filename(date,cycle,b,s) for s in segments] for b in bands}
def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
 return h.hexdigest()
before={str(p.relative_to(root)):{'bytes':p.stat().st_size,'sha256':sha(p)} for ps in files.values() for p in ps}
print('Inputs hashed:',len(before),flush=True)
arrays={};results=[]
for b in bands:
 for mode,ps in [('all10',files[b]),('s04_s05',files[b][3:5])]:
  print('Running',b,mode,flush=True);t=time.perf_counter()
  q=DataQuery(name=b,calibration='brightness_temperature')
  scene=Scene(reader=settings['reader'],filenames=[str(p) for p in ps]);scene.load([q])
  target=scene.resample(grid.area,datasets=[q],resampler=settings['resampler'],radius_of_influence=settings['radius_of_influence_m'],neighbours=settings['neighbours'],epsilon=settings['epsilon_m'],fill_value=np.nan,reduce_data=settings['reduce_data'],unload=False)
  result=target[q].compute();assert result.attrs['units']=='K' and result.attrs['calibration']=='brightness_temperature'
  assert np.array_equal(result.x.values,grid.x) and np.array_equal(result.y.values,grid.y)
  arr=np.asarray(result.values,dtype=np.float32);arr[~np.isfinite(arr)]=np.nan
  assert arr.shape==(256,256);arrays[b+'_'+mode]=arr
  print('Completed',b,mode,'valid',np.isfinite(arr).sum(),'seconds',round(time.perf_counter()-t,1),flush=True)
  del target,scene,result;gc.collect()
 a=arrays[b+'_all10'];c=arrays[b+'_s04_s05'];ma=np.isfinite(a);mc=np.isfinite(c);both=ma&mc
 diff=np.abs(a[both].astype('float64')-c[both].astype('float64'))
 results.append({'band':b,'total':a.size,'full_valid':int(ma.sum()),'selected_valid':int(mc.sum()),'mask_different':int(np.count_nonzero(ma!=mc)),'both_valid':int(both.sum()),'different_values':int(np.count_nonzero(diff)),'max_abs_difference_K':float(diff.max()) if diff.size else None,'mean_abs_difference_K':float(diff.mean()) if diff.size else None})
 print('Result',json.dumps(results[-1]),flush=True)
np.savez_compressed(out/'comparison_arrays.npz',**arrays)
after={k:sha(root/k) for k in before}
unchanged=all(before[k]['sha256']==after[k] for k in before)
configsha=sha(root/'configs/pipeline.yaml')
report={'experiment':'S04/S05 versus all 10 segments, same resampling settings','date':date,'nominal_cycle_utc':cycle,'scope':'one cycle; no claim for other dates or grid configurations','config_sha256':configsha,'grid_id':cfg['grid']['grid_id'],'shape_yx':cfg['grid']['shape_yx'],'area_extent_m':cfg['grid']['area_extent_m'],'calibration':settings['calibration'],'resampler':settings['resampler'],'radius_of_influence_m':settings['radius_of_influence_m'],'neighbours':settings['neighbours'],'epsilon_m':settings['epsilon_m'],'reduce_data':settings['reduce_data'],'dtype':'float32','versions':{n:version(n) for n in ['satpy','pyresample','numpy']},'inputs':before,'inputs_unchanged_sha256':unchanged,'results':results,'arrays_file':'comparison_arrays.npz','status':'PASS' if unchanged and all(r['mask_different']==0 and r['different_values']==0 and r['both_valid']>0 for r in results) else 'DIFFERENT_OR_INVALID'}
(out/'results.json').write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False)+'\n');print('FINAL',report['status'],flush=True)
