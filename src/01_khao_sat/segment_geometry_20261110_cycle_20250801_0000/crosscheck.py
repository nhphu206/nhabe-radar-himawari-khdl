import argparse
from pathlib import Path
import json,sys,hashlib,numpy as np
from satpy import Scene,DataQuery
r = Path(__file__).resolve().parents[3]
parser = argparse.ArgumentParser(description="Đối chiếu đầu ra geometry.py cho năm band.")
parser.add_argument("output", type=Path, help="Thư mục kết quả vừa tạo bởi geometry.py")
out = parser.parse_args().output.resolve()
sys.path.insert(0, str(r / "src/02_tien_xu_ly"))
from nhabe_preprocessing.himawari import hsd_filename
folder=r/'data/raw/himawari/20250801/0000';bands=['B08','B13','B14','B15','B16'];areas={}
for b in bands:
 files=[str(folder/hsd_filename('20250801','0000',b,f'{i:02}')) for i in range(1,11)]
 scene=Scene(reader='ahi_hsd',filenames=files);q=DataQuery(name=b,calibration='brightness_temperature');scene.load([q]);area=scene[q].attrs['area'];areas[b]={'shape':list(area.shape),'extent':[float(x) for x in area.area_extent],'crs':area.crs.to_json_dict()}
print('Areas exactly equal',all(x==areas['B13'] for x in areas.values()),flush=True)
with np.load(out/'mapping.npz') as m:
 rows=m['target_row0']; counts={'S04':int((rows<2199.5).sum()),'S05':int((rows>=2199.5).sum())}
 print('Target-center counts by source line boundaries',counts,flush=True)
old=json.loads((r/'output/experiments/segment_comparison_20261110_cycle_20250801_0000/results.json').read_text());diff=[]
for name,metadata in old['inputs'].items():
 h=hashlib.sha256((r/name).read_bytes()).hexdigest()
 if h!=metadata['sha256']:diff.append(name)
assert not diff
geo=json.loads((out/'geometry_results.json').read_text());geo['source_areas_identical_for_all_five_bands']=all(x==areas['B13'] for x in areas.values());geo['target_center_counts_using_half_pixel_boundary']=counts;geo['inputs_sha256_match_previous_experiment']=not diff;geo['source_area_projection']=areas['B13']['crs'];geo['target_center_line_1_based_range']=[geo['target_full_disk_row0_float_range'][0]+1,geo['target_full_disk_row0_float_range'][1]+1]
geo['scope']='All five bands have identical area and 50 header line ranges; bilinear chosen corners checked for B13 finite output only, one cycle and current configuration; no inference for missing output pixels or other cycles.'
(out/'geometry_results.json').write_text(json.dumps(geo,indent=2,ensure_ascii=False)+'\n')
print('INPUT hashes match previous experiment:',not diff,flush=True)
