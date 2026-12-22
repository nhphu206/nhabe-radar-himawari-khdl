# Radar Nhà Bè và Himawari-9

Mã nguồn đồ án cơ sở Khoa học dữ liệu. Quy trình ghép radar với ảnh vệ tinh trên lưới AEQD 256 × 256 ô, rộng 400 × 400 km, tâm tại Nhà Bè. Small U-Net dự báo độ phản hồi radar sau 10 phút. Đại lượng dự báo có đơn vị dBZ.

**Có thể chạy phần 1 và 2 ngay sau khi tải mã.** Các phần sau cần tệp radar SIGMET do giảng viên cung cấp. Kho này không phân phối dữ liệu quan trắc, mẫu đã xử lý, trọng số huấn luyện hay báo cáo.

| Phần trong báo cáo | Mã thực hiện |
| --- | --- |
| Khảo sát cấu hình, độ cao CAPPI, bán kính ảnh hưởng và phân đoạn ảnh | [01_khao_sat](src/01_khao_sat/) |
| Ghép thời gian, nội suy, kiểm tra mẫu và tạo chỉ mục | [02_tien_xu_ly](src/02_tien_xu_ly/) |
| Tạo chuỗi, huấn luyện, đánh giá và phân tích sai số | [03_du_bao](src/03_du_bao/) |

## 1. Cài đặt

Dùng Python 3.12 trên macOS hoặc Linux. Trình chạy bốn tháng dùng `fcntl`. Chạy các lệnh từ thư mục gốc của kho, trong cùng một cửa sổ Terminal.

```bash
git clone https://github.com/nhphu206/nhabe-radar-himawari-khdl.git
cd nhabe-radar-himawari-khdl
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt -r src/03_du_bao/requirements-forecasting.txt
P=src/02_tien_xu_ly/scripts
F=src/03_du_bao/scripts
```

Trên Mac dùng Miniforge, nếu PyTorch báo lỗi nạp hai bản `libomp.dylib`, dùng riêng thư mục thư viện của PyTorch trong cửa sổ Terminal đang chạy đồ án. Tránh thêm toàn bộ thư mục `lib` của Conda vì có thể gây xung đột với Git.

```bash
torch_lib="$(python -c 'from importlib.util import find_spec; from pathlib import Path; print(Path(find_spec("torch").origin).parent / "lib")')"
export DYLD_LIBRARY_PATH="$torch_lib${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"
```

## 2. Kiểm tra khi chưa có dữ liệu thật

```bash
python "$P/nhabe_pipeline.py" doctor
python "$P/nhabe_pipeline.py" test
python "$P/nhabe_pipeline.py" sample --output output/sample
python "$F/check_model.py"
```

- `doctor` kiểm tra cấu hình và thư viện. Bộ kiểm thử có 6 bài.
- `sample` ghi và mở lại một cặp NPZ/JSON giả lập. Mảng radar có kích thước 256 × 256, mảng vệ tinh có kích thước 5 × 256 × 256.
- `check_model.py` chạy một lượt suy luận trên CPU bằng đầu vào giả và trọng số khởi tạo. Mạng có 484.033 tham số, nhận tensor `(1, 12, 256, 256)` và trả về `(1, 1, 256, 256)`. Phép thử chỉ kiểm tra cấu trúc và đầu ra hữu hạn.

## 3. Xử lý dữ liệu thật từ tháng 01 đến tháng 04/2025

Đặt radar gốc theo tháng và ngày UTC, giữ nguyên tên từng tệp. Cần quyền sử dụng dữ liệu radar và kết nối tới [kho Himawari của NOAA trên AWS](https://registry.opendata.aws/noaa-himawari/).

```text
data/raw/radar/
├── 2025 Pro-Raw T01/01/NHB*.RAW*
├── 2025 Pro-Raw T02/01/NHB*.RAW*
├── 2025 Pro-Raw T03/01/NHB*.RAW*
└── 2025 Pro-Raw T04/01/NHB*.RAW*
```

Mỗi thư mục tháng chứa các thư mục ngày `01`, `02`, … đến hết tháng. Có thể dùng liên kết thư mục để tránh sao chép dữ liệu lớn. Chạy thử một ngày trước khi xử lý đủ 120 ngày.

```bash
python "$P/run_2025_01_04.py" --start 2025-01-01 --end 2025-01-01 --workers 1
python "$P/run_2025_01_04.py" --workers 2
```

[Trình chạy bốn tháng](src/02_tien_xu_ly/scripts/run_2025_01_04.py) dùng [cấu hình chung](configs/pipeline.yaml) và đặt lại đường dẫn, thời gian theo từng ngày. Chương trình đọc thời điểm quét tại Nhà Bè từ Block 9, ghép trong ngưỡng 180 giây, tải hai phân đoạn S04 và S05 cho mỗi band B08, B13–B16, rồi tạo các mẫu. Sau khi kiểm tra một ngày thành công, chương trình xóa HSD tạm của ngày đó trong `output/2025_01_04/_hsd_staging/`. Không đặt tệp cá nhân ở đó.

| Đường dẫn tương đối trong `output/2025_01_04/` | Nội dung |
| --- | --- |
| `daily/YYYYMMDD/` | Bảng kiểm kê, thời gian, tải ảnh và kiểm tra từng ngày |
| `preprocessed/YYYYMMDD/samples/` | Mảng NPZ, các mặt nạ và siêu dữ liệu JSON |
| `dataset/index.csv` | Chỉ mục mẫu đã ghép |
| `audit/dataset_audit.json` | Tình trạng xử lý cả 120 ngày |

Khi chỉ chạy một phần, trạng thái tổng hợp có thể là `IN_PROGRESS`. Chỉ chuyển sang huấn luyện sau khi đủ 120 ngày và trạng thái là `PASS`. Bộ đầu vào trong báo cáo có 34.470 khối quét và tạo được 33.867 mẫu.

## 4. Dự báo độ phản hồi sau 10 phút

```bash
python "$F/run_temporal_unet.py" prepare
python "$F/run_temporal_unet.py" smoke --device cpu
python "$F/run_temporal_unet.py" run --device auto
python "$F/demo_april.py"
```

[Chương trình chính của Chương 6](src/03_du_bao/scripts/run_temporal_unet.py) gọi [bộ tạo chuỗi](src/03_du_bao/src/nhabe_forecasting/sequences.py) và [Small U-Net](src/03_du_bao/src/nhabe_forecasting/model.py). Mỗi đầu vào gồm ba ảnh radar A tại t, t−10 và t−20 phút, năm band vệ tinh của chu kỳ liền trước và bốn mặt nạ. Đích là radar A sau đúng 600 giây. Tháng 01–02 dùng để huấn luyện, tháng 03 để chọn trọng số, tháng 04 để kiểm thử.

`prepare` tạo danh sách chuỗi và thống kê chuẩn hóa trên tập huấn luyện. `smoke` thử một số lô nhỏ. `run` huấn luyện và kiểm thử. Kết quả nằm trong `output/forecasting/jan_apr_temporal_unet/`, gồm `best.pt`, `training_summary.json`, `test_metrics.json` và `test_per_sequence.csv`. Lệnh cuối minh họa một dự báo tháng 04 bằng trọng số đã chọn.

Các chương trình 10, 12, 15 và 16 cùng một số cấu hình trong thư mục dự báo phục vụ thí nghiệm một thời điểm trước đây. Không chạy nối tiếp các chương trình đó để tái tạo thí nghiệm 12 kênh.

## 5. Đối chiếu bổ sung tháng 08/2025

Phần này độc lập với việc huấn luyện. Cần đủ radar tại `data/raw/radar/2025 Pro-Raw T08/DD/`. Khác với đợt bốn tháng, cần giữ các tệp HSD tháng 08 để kiểm tra thời điểm tạo ảnh. Các lệnh dưới đây dùng nhiều dung lượng và tải dữ liệu qua mạng. Chạy trong bản sao mới nếu đã có kết quả cũ cần giữ.

```bash
(
  set -e
  python "$P/01_inventory_radar.py"
  python "$P/prepare_august_hsd.py" headers
  python "$P/02_build_time_manifest.py"
  python "$P/prepare_august_hsd.py" first-day
  C=output/inventory/august.yaml
  for day in $(seq -w 1 31); do
    python "$P/03_download_himawari.py" "202508$day" --config "$C"
  done
  python "$P/05_preprocess_month.py" --config "$C"
  python "$P/06_build_dataset_index.py" --config "$C"
  python "$P/07_audit_dataset.py" --config "$C"
  python "$P/08_record_provenance.py" --config "$C"
  python "$F/09_build_forecast_pairs.py" --pipeline-config "$C"
)
```

Bước 04 xử lý một ngày, ví dụ `python "$P/04_preprocess_one_day.py" 20250802 --config output/inventory/august.yaml`. Bước 05 thực hiện cùng thao tác cho cả tháng. Tệp cấu hình phát sinh trỏ ảnh ngày 01 vào vùng tải tạm để tránh ghi vào thư mục dữ liệu gốc. Kiểm tra `output/audit/dataset_audit.json` trước khi đánh giá.

```bash
python src/02_tien_xu_ly/demo.py
python src/02_tien_xu_ly/demo_tien_xu_ly.py
python "$F/evaluate_august.py" --use-trained-checkpoint
python "$F/compare_forecasts.py"
python "$F/plot_forecast_comparison.py"
```

Tùy chọn `--use-trained-checkpoint` dùng trọng số của lần huấn luyện tại máy, kiểm tra khớp với hồ sơ tháng 04 và giữ nguyên chuẩn hóa. Nếu bỏ tùy chọn, chương trình yêu cầu đúng trọng số gốc của báo cáo. Thay đổi dữ liệu, môi trường hoặc thiết bị có thể làm kết quả khác đi. Các bảng phân tích và hình dự báo nằm trong `output/forecasting/analysis_april_august/`.

## 6. Khảo sát và dựng hình

Để xem mã khảo sát, chạy `python src/01_khao_sat/khaosat.py --source roi`. Sau khi có kiểm kê và bảng ghép tháng 08, có thể chạy các khảo sát sau từ thư mục gốc.

```bash
S=src/01_khao_sat
python "$S/altitude_20261104_two_volumes/experiment.py"
python "$S/khaosat.py" do-cao-cappi --root . --output output/experiments/cappi_altitudes_august2025 --workers 2
python "$S/khaosat.py" roi --root . --output output/experiments/cappi_roi_sensitivity_august2025 --workers 2
python "$S/plot_report.py"
```

Khảo sát dùng đủ 8.916 khối quét tháng 08. Lệnh cuối cần thêm chỉ mục bốn tháng ở phần 3 để dựng Hình 3.4 và 5.2. Các phép so sánh đủ mười phân đoạn vệ tinh cần riêng bộ ảnh toàn đĩa của chu kỳ khảo sát.
