"""Summarize the August holdout and January–April masks for the report."""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import FuncFormatter
from collections import defaultdict,Counter
import argparse
parser = argparse.ArgumentParser(description="Rebuild report figures 3.4 and 5.2")
parser.add_argument("--output", type=Path, default=Path("output/experiments/report_figures"))
args = parser.parse_args()
args.output.mkdir(exist_ok=True, parents=True)
root=Path(__file__).resolve().parents[2]
out=root/'output'
def read(p):
 with p.open() as f:return list(csv.DictReader(f))
data=read(out/'2025_01_04/dataset/index.csv')
assert len(data)==33867 and set(r['qc_status'] for r in data)=={'PASS'}
masks={}
for month in range(1,5):
 for sig in 'AB':
  v=np.array([float(r['radar_valid_fraction'])*100 for r in data if int(r['date'][4:6])==month and r['radar_signature']==sig])
  masks[month,sig]=np.percentile(v,[25,50,75])
  print(month,sig,len(v),masks[month,sig],np.sum(v==0))
roi=read(out/'experiments/cappi_roi_sensitivity_august2025/holdout_by_volume.csv')
settings=['min250','base','min1000']
stats=defaultdict(lambda:np.zeros(2))
for row in roi:
 if row['metric']!='0_25_km' or row['candidate'] not in settings:continue
 for day in [int(row['date'][-2:]),0]:
  stats[day,row['signature'],row['candidate']]+=[float(row['sum_absolute_error_dbz']),int(row['shared_valid_gates'])]
assert len(stats)==32*6
r=np.array([[[stats[d,s,c][0]/stats[d,s,c][1] for c in settings] for s in 'AB'] for d in range(32)])
print([stats[0,s,'base'] for s in 'AB'],r[0],r[0].mean(axis=0))
for s in 'AB':
 for d in range(32):assert len(set(stats[d,s,c][1] for c in settings))==1
balanced=r[1:].mean(axis=1)
print('best',Counter(balanced.argmin(axis=1)), np.where(balanced.argmin(axis=1)!=1)[0]+1)
print('delta',np.round(balanced[:,2]-balanced[:,1],3))
NAVY, TEAL, RED = '#173d62','#007672','#b84419'
plt.rcParams.update({'font.size':11,'text.color':NAVY,'axes.labelcolor':NAVY,
                    'xtick.color':NAVY,'ytick.color':NAVY,'pdf.fonttype':42})
def axis(w,h):
 fig,ax=plt.subplots(figsize=(w,h))
 ax.spines[:].set_visible(False)
 ax.tick_params(length=0,pad=6)
 ax.set_axisbelow(True)
 ax.grid(axis='y',color='#dce4ed',linewidth=.8)
 return fig,ax
def fmt(v,n=2):return f'{v:.{n}f}'.replace('.',',').replace('-','−')
fig,ax=axis(8,2.45)
diff=balanced[:,2]-balanced[:,1]
ax.bar(np.arange(1,32),diff,width=.75,color=np.where(diff>0,TEAL,RED))
ax.set_xlim(.3,31.7)
ax.axhline(0,lw=.75,color=NAVY)
ax.set_xticks([1,5,10,15,20,25,30])
ax.set_yticks([-.05,0,.05,.1,.15])
ax.yaxis.set_major_formatter(FuncFormatter(lambda x,_:fmt(x)))
ax.set_ylim(-.071,.17)
ax.set_xlabel('Ngày trong tháng 08/2025')
ax.set_ylabel('Chênh lệch MAE (dBZ)')
fig.savefig(args.output/'roi_daily.pdf',bbox_inches='tight',pad_inches=.06)
plt.close(fig)
fig,ax=axis(8,3.55)
for sig,dx,col,marker in [('A',-.14,TEAL,'o'),('B',.14,'#ba541e','s')]:
 xs=np.arange(1,5)+dx
 q1,med,q3=np.array([masks[i,sig] for i in range(1,5)]).T
 ax.errorbar(xs,med,[med-q1,q3-med],label='Cấu hình '+sig,marker=marker,ms=7,color=col,capsize=6,lw=2,capthick=2,ls='none')
 for x,y in zip(xs,med):
  ax.annotate(fmt(y)+'%',xy=(x,y),xytext=(-8 if sig=='A' else 8,0),textcoords='offset points',ha='right' if sig=='A' else 'left',va='center',color=col,fontsize=11.5,weight='bold')
ax.set_xticks(range(1,5),[f'Tháng 0{i}' for i in range(1,5)])
ax.set_xlim(.4,4.6)
ax.set_ylim(0,12)
ax.set_ylabel('Tỷ lệ ô radar hợp lệ (%)')
ax.legend(loc='upper left',ncol=2,frameon=False)
fig.savefig(args.output/'radar_monthly.pdf',bbox_inches='tight',pad_inches=.06)
plt.close(fig)
