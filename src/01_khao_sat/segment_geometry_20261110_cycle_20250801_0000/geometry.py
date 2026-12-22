import argparse
from pathlib import Path
import sys,json,hashlib,bz2,numpy as np,dask
from satpy import Scene,DataQuery
from satpy.readers import ahi_hsd
from satpy.resample.kdtree import BilinearResampler
from pyproj import Transformer
root = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(root / "src/02_tien_xu_ly"))
from nhabe_preprocessing.config import load_config
from nhabe_preprocessing.common_grid import build_common_grid
from nhabe_preprocessing.himawari import hsd_filename
parser = argparse.ArgumentParser(description="Xác định các phân đoạn nguồn được dùng khi nội suy.")
parser.add_argument("output", type=Path, help="Thư mục mới để lưu kết quả")
out = parser.parse_args().output.resolve()
out.mkdir(parents=True, exist_ok=False)
cfg=load_config(root/'configs/pipeline.yaml');grid=build_common_grid(cfg);h=cfg['himawari'];folder=root/'data/raw/himawari/20250801/0000';bands=h['bands'];q=DataQuery(name='B13',calibration='brightness_temperature')
files={b:[folder/hsd_filename('20250801','0000',b,f'{i:02}') for i in range(1,11)] for b in bands}
headers=[]
for b in bands:
 for path in files[b]:
  dec=bz2.BZ2Decompressor();data=dec.decompress(path.read_bytes(),max_length=1000000);offset=0;block2=block7=None
  for n in range(1,8):
   assert data[offset]==n
   length=int.from_bytes(data[offset+1:offset+3],'little')
   if n==2:block2=np.frombuffer(data,dtype=ahi_hsd._DATA_INFO_TYPE,count=1,offset=offset)[0]
   if n==7:block7=np.frombuffer(data,dtype=ahi_hsd._SEGMENT_INFO_TYPE,count=1,offset=offset)[0]
   offset+=length
  first=int(block7['first_line_number_of_image_segment']);nlines=int(block2['number_of_lines']);seq=int(block7['segment_sequence_number']);headers.append({'band':b,'segment':seq,'first_one_based':first,'last_one_based':first+nlines-1,'line_count':nlines,'columns':int(block2['number_of_columns'])})
print('headers',headers[:10],flush=True)
for n in range(1,11):assert len({(x['first_one_based'],x['last_one_based'],x['columns']) for x in headers if x['segment']==n})==1
scene=Scene(reader=h['reader'],filenames=list(map(str,files['B13'])));scene.load([q]);data=scene[q];source=data.attrs['area'];lons,lats=grid.area.get_lonlats();cols,rows=source.get_array_coordinates_from_lonlat(lons,lats)
sx,sy=source.get_area_slices(grid.area);print('target coordinate range',float(rows.min()),float(rows.max()),'slice',sx,sy,flush=True)
reduced,redarea=scene._reduce_data(data,source,grid.area,True,{}, {'resampler':'bilinear'})
rs=BilinearResampler(redarea,grid.area);rs.precompute(radius_of_influence=h['radius_of_influence_m'],epsilon=h['epsilon_m'],reduce_data=h['reduce_data'],neighbours=h['neighbours'])
calc=rs.compute(reduced,fill_value=np.nan).compute();values=np.asarray(calc.values,dtype=np.float32);values[~np.isfinite(values)]=np.nan
prior=root/'output/experiments/segment_comparison_20261110_cycle_20250801_0000/comparison_arrays.npz'
with np.load(prior,allow_pickle=False) as z:ref=z['B13_all10'];valid=np.isfinite(ref); assert np.array_equal(values,ref,equal_nan=True)
print('bilinear output matches previous',int(valid.sum()),flush=True)
inner=rs.resampler;yi,xi,bmask,bs,bt=dask.compute(inner.slices_y,inner.slices_x,inner.mask_slices,inner.bilinear_s,inner.bilinear_t)
yi=np.asarray(yi).reshape(-1,4);xi=np.asarray(xi).reshape(-1,4);bmask=np.asarray(bmask).reshape(-1,4)
# Offset reduced source indices to full disk. Actual valid outputs only.
row_offset=int(sy.start or 0);col_offset=int(sx.start or 0); assert yi.shape[0]==valid.size
chosen=yi[valid.ravel()] + row_offset;chosen_x=xi[valid.ravel()] + col_offset
masked=bmask[valid.ravel()];print('mask corner',int(masked.sum()),'selected corners',chosen.shape,'row range0',int(chosen.min()),int(chosen.max()),'col range0',int(chosen_x.min()),int(chosen_x.max()),flush=True)
row1=chosen+1
counts={str(i):int(((row1>=v['first_one_based'])&(row1<=v['last_one_based'])).sum()) for i in range(1,11) for v in [headers[i-1]]}
print('corner segment counts',counts,flush=True)
assert sum(counts.values())==row1.size
center=source.get_array_coordinates_from_lonlat(106.7283,10.6596)
res={'date':'20250801','cycle':'0000','bands_header_checked':bands,'target_points':int(rows.size),'target_lat_range':list(map(float,[lats.min(),lats.max()])),'target_lon_range':list(map(float,[lons.min(),lons.max()])),'target_full_disk_row0_float_range':list(map(float,[rows.min(),rows.max()])),'target_full_disk_col0_float_range':list(map(float,[cols.min(),cols.max()])),'radar_center_col0_row0':list(map(float,center)),'headers':headers,'source_area_shape':list(source.shape),'reduced_slices_python_zero_based_half_open':{'x':[sx.start,sx.stop],'y':[sy.start,sy.stop]},'selected_corner_full_disk_row1_range':[int(row1.min()),int(row1.max())],'selected_corner_full_disk_col1_range':[int(chosen_x.min()+1),int(chosen_x.max()+1)],'corner_counts_by_segment':counts,'number_of_valid_output_points':int(valid.sum()),'corner_count':int(row1.size),'masked_corners_of_finite_outputs':int(masked.sum()),'bilinear_output_equal_previously_recorded_full_B13':True,'scope':'B13 selected corners for finite outputs, one cycle, current config; geometry/header verified for five bands, no inference for missing output points or other cycles'}
(out/'geometry_results.json').write_text(json.dumps(res,indent=2,ensure_ascii=False)+'\n');np.savez_compressed(out/'mapping.npz',target_row0=rows,target_col0=cols,selected_row1=chosen+1,selected_col1=chosen_x+1,valid_output=valid,corner_mask=masked)
print('RESULT',json.dumps({k:v for k,v in res.items() if k!='headers'},ensure_ascii=False),flush=True)
