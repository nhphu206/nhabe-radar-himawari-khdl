"""Audit +10 min forecasts by target reflectivity, without training or changing the split."""
from collections import defaultdict
import json
from pathlib import Path
import numpy as np
import run_temporal_unet as run

ORIGINAL = run.OUTPUT
AUGUST = ORIGINAL.parent / 'august_temporal_unet'
OUT = ORIGINAL.parent / 'analysis_april_august'
BINS = [0, 10, 20, 30]
LABELS = ['<0', '[0,10)', '[10,20)', '[20,30)', '>=30']


def load(path):
    return json.loads(path.read_text())


def write(name, rows):
    run.atomic_write_csv(OUT / (name + '.csv'), rows, tuple(rows[0]))


def radar(row, role):
    with np.load(run.DATA_ROOT / row[role + '_npz_path'], allow_pickle=False) as z:
        x = z['radar_reflectivity_dbz'].astype(float)
        assert x.shape == (256, 256) and np.array_equal(np.isfinite(x), z['radar_data_valid_mask'])
        return x


def describe(name, rows):
    bins = np.zeros(len(LABELS), dtype=int)
    common = np.zeros_like(bins)
    total = 0.
    for row in rows:
        y, x = radar(row,'target'), radar(row,'current')
        valid = np.isfinite(y)
        bins += np.bincount(np.digitize(y[valid], BINS), minlength=len(bins))
        common += np.bincount(np.digitize(y[valid & np.isfinite(x)], BINS), minlength=len(bins))
        total += y[valid].sum()
    n = len(rows) * 65536
    return dict(period=name, sequences=len(rows), valid_targets=int(bins.sum()),
                target_valid_percent=100*bins.sum()/n, common=int(common.sum()),
                common_percent=100*common.sum()/n, mean_target_dbz=total/bins.sum(),
                target_ge20_percent=100*bins[3:].sum()/bins.sum()), [
        dict(period=name, target_dbz=label, targets=int(b), target_percent=100*b/bins.sum(),
             common=int(c), common_percent=100*c/common.sum()) for label,b,c in zip(LABELS,bins,common)]


def measures(sums):
    n,a,b,u,p,bias=sums
    assert n>0
    return dict(n=int(n),mae_unet=a/n,mae_persistence=b/n,rmse_unet=np.sqrt(u/n),
                rmse_persistence=np.sqrt(p/n),bias_unet=bias/n,excess_sse=u-p)


def select_examples(records):
    # Illustrate typical differences in each direction among cases with good map support.
    cutoff=np.median([int(r['shared_valid_pixels']) for r in records])
    selected={}
    for tag, sign in [('lower',-1),('higher',1)]:
        group=[r for r in records if int(r['shared_valid_pixels'])>=cutoff and
               sign*(float(r['rmse_unet_dbz'])-float(r['rmse_persistence_dbz']))>0]
        group.sort(key=lambda r:(float(r['rmse_unet_dbz'])-float(r['rmse_persistence_dbz']),r['pair_id']))
        selected[group[(len(group)-1)//2]['pair_id']]=tag
    return selected


@run.torch.inference_mode()
def evaluate(name, folder, rows, model, stats):
    dataset=run.SequenceDataset(rows,stats,rows[0]['split'])
    baseline=run.read_csv(folder/'test_per_sequence.csv')
    assert [r['pair_id'] for r in baseline]==[r['pair_id'] for r in rows]
    cases=select_examples(baseline)
    daily=defaultdict(lambda:np.zeros(6))
    sums=np.zeros((len(LABELS),6))
    max_diff=0.
    k=0
    for batch in run.batches(dataset):
        predictions=model(batch['inputs']).numpy().astype(float)*dataset.std+dataset.mean
        for pred,ident in zip(predictions[:,0],batch['pair_id']):
            row,old=rows[k],baseline[k]
            assert row['pair_id']==ident and np.isfinite(pred).all()
            k+=1
            x,y=radar(row,'current'),radar(row,'target')
            m=np.isfinite(x)&np.isfinite(y)
            assert m.sum()==int(old['shared_valid_pixels'])>0
            e=pred[m]-y[m]
            b=x[m]-y[m]
            idx=np.digitize(y[m],BINS)
            parts=np.stack([np.bincount(idx,weights=w,minlength=len(LABELS))
                            for w in [None,abs(e),abs(b),e**2,b**2,e]],axis=1)
            sums+=parts
            daily[row['date']]+=parts.sum(0)
            for key,v in measures(parts.sum(0)).items():
                if key.startswith(('mae','rmse')):
                    max_diff=max(max_diff,abs(v-float(old[key+'_dbz'])))
            if ident in cases:
                run.atomic_write_npz(OUT/f'{name}_{cases[ident]}.npz',dict(
                    current=x,target=y,forecast=pred,common=m,pair_id=np.asarray(ident),
                    utc=np.asarray(row['current_time_utc'])))
        if k%200==0: print(name,k,flush=True)
    totals=measures(sums.sum(0))
    ref=load(folder/'test_metrics.json')
    assert k==len(rows)==ref['test_sequences'] and totals['n']==ref['valid_pixels_shared']
    assert max_diff<0.001, max_diff
    for method,key in [('unet','small_unet'),('persistence','persistence')]:
        for metric in ('mae','rmse'):
            assert abs(totals[metric+'_'+method]-ref[key][metric+'_dbz'])<1.e-4
    print(name,totals,'max per-case difference',max_diff,flush=True)
    return ([dict(period=name,target_dbz=l,**measures(s)) for l,s in zip(LABELS,sums)],
            [dict(period=name,date=d,**measures(s)) for d,s in sorted(daily.items())],
            dict(period=name,max_abs_difference_dbz=max_diff,examples=cases,**totals))


def main():
    if not __debug__:
        raise RuntimeError('Enable assertions')
    run.torch.set_num_threads(4)
    run.torch.set_num_interop_threads(1)
    OUT.mkdir(parents=True,exist_ok=True)
    frozen=load(ORIGINAL/'training_summary.json')
    checkpoint=ORIGINAL/'best.pt'
    stats=ORIGINAL/'train_statistics.json'
    assert run.file_sha256(checkpoint)==frozen['checkpoint_sha256']==load(AUGUST/'test_metrics.json')['checkpoint_sha256']
    assert run.file_sha256(stats)==frozen['provenance']['training_statistics_sha256']
    assert list(run.CHANNELS)==frozen['provenance']['tensor_channels']
    model=run.new_model(run.torch.device('cpu'))
    model.load_state_dict(run.load_model_checkpoint(checkpoint)['model_state_dict'])
    model.eval()
    for folder in (ORIGINAL,AUGUST):
        assert run.file_sha256(folder/'sequence_manifest.csv')==load(folder/'data_audit.json')['manifest_sha256']
    jan=run.read_csv(ORIGINAL/'sequence_manifest.csv')
    groups={'train':[r for r in jan if r['split']=='train'],'april':[r for r in jan if r['split']=='test'],
            'august':run.read_csv(AUGUST/'sequence_manifest.csv')}
    summaries,dist,errors,days,checks=[],[],[],[],[]
    for name,rows in groups.items():
        summary,bins=describe(name,rows)
        summaries.append(summary)
        dist+=bins
        print(summary,flush=True)
    write('target_summary',summaries)
    write('target_distribution',dist)
    for name,folder in [('april',ORIGINAL),('august',AUGUST)]:
        bybin,byday,check=evaluate(name,folder,groups[name],model,load(stats)['fields'])
        errors+=bybin
        days+=byday
        checks.append(check)
        assert [r['n'] for r in bybin]==[r['common'] for r in dist if r['period']==name]
    write('error_by_dbz',errors)
    write('daily_errors',days)
    run.atomic_write_json(OUT/'checks.json',dict(checkpoint_sha256=frozen['checkpoint_sha256'],
        stats_sha256=run.file_sha256(stats),device='cpu',checks=checks,status='PASS'))


if __name__=='__main__':
    main()
