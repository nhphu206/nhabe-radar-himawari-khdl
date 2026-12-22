"""Plot the archived matched-pixel comparisons from compare_forecasts.py."""
from pathlib import Path
from datetime import datetime
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from matplotlib.colors import LinearSegmentedColormap

OUT=Path(__file__).resolve().parents[3]/'output/forecasting/analysis_april_august'
NAVY, TEAL, RED = '#173d62','#007672','#b84419'
plt.rcParams.update({'font.size':10,'text.color':NAVY,'axes.labelcolor':NAVY,
                     'xtick.color':NAVY,'ytick.color':NAVY,'pdf.fonttype':42})


def rows(name):
    with (OUT/(name+'.csv')).open() as f:
        return list(csv.DictReader(f))


def maps(period, filename):
    fig,axes=plt.subplots(2,3,figsize=(8,5.9))
    fig.subplots_adjust(left=.12,right=.99,bottom=.17,top=.935,wspace=.035,hspace=.08)
    cmap=LinearSegmentedColormap.from_list('dbz',['#32317f','#306bba','#36afc1','#40ad72','#f3dc65','#ec702d','#a81342'])
    cmap.set_bad('#eceff2')
    for j,tag in enumerate(['lower','higher']):
        with np.load(OUT/(period+'_'+tag+'.npz')) as data:
            date=datetime.fromisoformat(str(data['utc']))
            for i,key in enumerate(['current','forecast','target']):
                ax=axes[j,i]
                vals=np.where(data['common'],data[key],np.nan)
                im=ax.imshow(vals,origin='upper',extent=(-200,200,-200,200),vmin=-15,vmax=55,
                             cmap=cmap,interpolation='nearest')
                if j==0:
                    ax.set_title(['Giữ nguyên ảnh','Small U-Net','Quan trắc đích'][i],fontsize=12)
                if i==0:
                    ax.set_ylabel(date.strftime('%d/%m')+'   •   '+date.strftime('%H:%M')+' UTC',fontsize=11)
                ax.set_xticks([])
                ax.set_yticks([])
                ax.spines[:].set_visible(False)
    cbar=fig.colorbar(im,cax=fig.add_axes([.225,.095,.66,.024]),orientation='horizontal',ticks=range(-10,51,10),extend='both')
    cbar.set_label('Độ phản hồi radar (dBZ)')
    fig.savefig(OUT/filename,bbox_inches='tight',pad_inches=.06,dpi=250)


def daily():
    data=[r for r in rows('daily_errors') if r['period']=='august']
    x=np.arange(1,32)
    delta=np.array([float(r['rmse_unet'])-float(r['rmse_persistence']) for r in data])
    n=np.array([int(r['n']) for r in data])/1000
    fig,(a,b)=plt.subplots(2,1,figsize=(9,3.7),sharex=True,height_ratios=[1.25,1])
    fig.subplots_adjust(hspace=.52)
    for ax,values,title in [(a,delta,'Chênh lệch RMSE (dBZ) của Small U-Net so với giữ nguyên ảnh'),
                            (b,n,'Số lượt ô hợp lệ chung (nghìn)')]:
        ax.set_axisbelow(True)
        ax.grid(axis='y',color='#dde5ea')
        ax.spines[:].set_visible(False)
        ax.axhline(0,color=NAVY,lw=.8)
        ax.tick_params(length=0,pad=4)
        ax.set_xlim(.4,31.6)
        ax.bar(x,values,color=np.where(delta<0,TEAL,RED),width=.74)
        ax.set_title(title,loc='left',fontsize=11)
    a.set_yticks([-1,0,1,2])
    b.set_yticks([0,300,600])
    b.set_xticks(x)
    b.set_xlabel('Ngày trong tháng 08/2025 (UTC)')
    fig.savefig(OUT/'daily.pdf',bbox_inches='tight',pad_inches=.08)


if __name__=='__main__':
    maps('april', 'april_cases.pdf')
    maps('august', 'cases.pdf')
    daily()
