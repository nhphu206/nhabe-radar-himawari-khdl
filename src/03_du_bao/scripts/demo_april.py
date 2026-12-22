"""Read the first A/B pair and replay the first April forecast offline."""
from pathlib import Path
import csv
import json
import numpy as np
import run_temporal_unet as run


def main():
    archive = run.ARCHIVE
    index = archive/'daily/20250401/index.csv'
    with index.open() as f:
        samples = list(csv.DictReader(f))[:2]
    print('Ngày 01/04/2025 UTC, hàng 141, cột 138')
    for sample in samples:
        meta = json.loads((run.DATA_ROOT / sample['json_path']).read_text())
        assert sample['leakage_group_id'] == '20250401_0000'
        assert meta['band_order'][1] == 'B13'
        with np.load(run.DATA_ROOT / sample['npz_path']) as a:
            assert a['radar_data_valid_mask'][141,138] and a['himawari_band_valid_mask'][1,141,138]
            print(sample['sample_id'], 'Δt =', round(float(sample['signed_delta_seconds']),2),'s',
                  f"Radar {sample['radar_signature']} = {a['radar_reflectivity_dbz'][141,138]:.2f} dBZ",
                  f"B13 = {a['himawari_bt'][1,141,138]:.2f} K")
    run.torch.set_num_threads(3)
    p = run.OUTPUT
    training = json.loads((p/'training_summary.json').read_text())
    assert run.file_sha256(p/'best.pt') == training['checkpoint_sha256']
    assert run.file_sha256(p/'train_statistics.json') == training['provenance']['training_statistics_sha256']
    stats = json.loads((p/'train_statistics.json').read_text())['fields']
    row = next(r for r in run.read_csv(p/'sequence_manifest.csv') if r['split']=='test')
    data = run.SequenceDataset([row],stats,'test')
    batch = next(iter(run.batches(data)))
    print('Đầu vào', tuple(batch['inputs'].shape), 'Himawari', row['satellite_cycle'])
    print(row['current_time_utc'], 'đến', row['target_time_utc'])
    model = run.new_model(run.torch.device('cpu'))
    model.load_state_dict(run.load_model_checkpoint(p/'best.pt')['model_state_dict'])
    model.eval()
    with run.torch.inference_mode():
        pred = model(batch['inputs'])
    valid = batch['input_radar_mask'] & batch['target_mask']
    print('Số ô hợp lệ chung', int(valid.sum()))
    for label, value in [('Giữ nguyên ảnh',batch['inputs'][:,:1]),('Small U-Net',pred)]:
        error = (value[valid]-batch['target'][valid])*data.std
        print(f'{label}, RMSE = {error.square().mean().sqrt().item():.3f} dBZ')


if __name__ == '__main__':
    main()
