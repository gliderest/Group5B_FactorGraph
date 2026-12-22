# DSP Challenge — Team Repository Template

This repository stores all source code, data, documents, and evidence of the team’s work.

## Getting started

1. Rename the repository using your team/topic identifier.
2. Fill in [GROUP_INFO.md](GROUP_INFO.md).
3. Read [docs/interface.md](docs/interface.md) and complete your interface specification.
4. Update [configs/project.yaml](configs/project.yaml).
5. Put source code in src/, data in data/, reports in reports/, and slides in slides/.
6. Keep the work log up to date in logs/.

## Cấu trúc dự án & Vai trò từng file

Ký hiệu:
- **`[V2]`**: chạy hoặc được import trực tiếp trong workflow V2 realtime.
- **`[Dùng chung]`**: module thư viện được V2 realtime tự động import (không chạy trực tiếp, **không nên xóa**).
- **`[Chỉ v1 / baseline]`**: chỉ dùng cho bản cũ offline / 2D, bỏ qua khi chỉ chạy V2 realtime.

```text
.
├── GROUP_INFO.md                          # Thông tin nhóm và đề tài
├── AI_USAGE.md                            # Khai báo sử dụng AI
├── README.md                              # Hướng dẫn chạy và sơ đồ file
├── requirements.txt                       # Thư viện Python (numpy, scipy, matplotlib, sympy, pyyaml)
│
├── src/
│   ├── algorithm/
│   │   ├── realtime_factor_graph_v2.py    # [V2 - CLI chính] Sliding-window Factor Graph 3D + mô phỏng vòng kín 2 drone (IMU only vs FG v2)
│   │   ├── imu_preintegration.py          # [Dùng chung] Tiền tích phân mẫu IMU giữa 2 keyframe & bù bias bậc 1 (import bởi V2 và v1)
│   │   ├── advanced_factor_graph.py       # [Dùng chung] Lớp đồ thị 3D AdvancedFactorGraph3D, GpsFactor3D, hàm tính sai số chuẩn hóa GPS (V2 import để dựng cửa sổ trượt)
│   │   └── baseline_factor_graph.py       # [Chỉ baseline] Thuật toán Factor Graph 2D
│   │
│   ├── data_generator/
│   │   ├── advanced_generator.py          # [Dùng chung] Tạo quỹ đạo tham chiếu 3D, tư thế/vận tốc góc và bias random walk (V2 import trực tiếp)
│   │   └── baseline_generator.py          # [Chỉ baseline] Sinh dữ liệu 2D
│   │
│   ├── evaluator/
│   │   ├── realtime_evaluator.py          # [V2 - CLI đánh giá] Chạy benchmark 7 cấu hình V2, tự kiểm tra CSV/stream, xuất biểu đồ và chẩn đoán bias IMU
│   │   ├── reporting.py                   # [Dùng chung] Hàm tính RMSE và xuất báo cáo (realtime_evaluator import rmse)
│   │   ├── advanced_evaluator.py          # [Chỉ v1] Đánh giá kết quả v1 3D (web app import để phục vụ nhánh v1)
│   │   └── baseline_evaluator.py          # [Chỉ baseline] Đánh giá kết quả 2D
│   │
│   ├── common/
│   │   ├── ins3d.py                       # [Dùng chung] Hằng số trọng lực, chỉ số vector trạng thái 15 chiều, lan truyền IMU 3D & dead reckoning (V2 + evaluator)
│   │   ├── rotations.py                   # [Dùng chung] Phép toán SO(3): so3_exp, so3_log, skew, RPY (import bởi V2, imu_preintegration, ins3d, advanced_*)
│   │   ├── dataset_io.py                  # [Dùng chung] Đọc/ghi CSV và JSON (import bởi V2, evaluator, generator)
│   │   ├── trajectory.py                  # [Dùng chung] Sinh trục tọa độ theo biểu thức toán/Fourier (import bởi advanced_generator cho V2)
│   │   └── ins2d.py                       # [Chỉ baseline] Mô hình INS 2D
│   │
│   └── web/
│       ├── app.py                         # [V2 - CLI Web] HTTP server cục bộ (http://127.0.0.1:8000), stream V2 real-time qua /api/run_v2_stream
│       └── index.html                     # [V2 - Web UI] Giao diện tương tác Plotly hiển thị quỹ đạo 2D/3D, tín hiệu IMU/GPS và log trạng thái
│
├── configs/                               # [Chỉ v1] File YAML cấu hình 4 kịch bản 3D (nominal_3d, gps_outage, gps_outliers, full_challenge)
├── data/
│   ├── advanced/                          # [V2 evaluator đọc chẩn đoán] nominal_3d & full_challenge có sẵn để realtime_evaluator kiểm tra bias IMU
│   ├── baseline/                          # [Chỉ baseline] Dữ liệu mẫu 2D
│   └── tests/                             # Dữ liệu kiểm thử
│
├── docs/
│   └── v2_realtime.md                     # Ghi chú chi tiết thuật toán V2 và kết quả kiểm tra IMU
├── reports/                               # Báo cáo kỹ thuật & file LaTeX/PDF
├── slides/                                # Slide thuyết trình & poster
├── logs/                                  # Nhật ký họp và làm việc
└── artifacts/
    ├── v2_demo/                           # Đầu ra mặc định khi chạy CLI realtime_factor_graph_v2 (v2_closed_loop.csv, v2_gps.csv)
    ├── v2_eval/                           # Đầu ra của realtime_evaluator (metrics.json, tracking.png, v2_closed_loop.csv, v2_gps.csv, README.md)
    └── web_run/v2_demo/                   # Đầu ra mỗi lượt chạy V2 từ Web UI
```

### Luồng phụ thuộc chính của V2 Realtime

```text
realtime_evaluator.py / web/app.py
        │
        ▼
realtime_factor_graph_v2.py  ◄──  imu_preintegration.py
        │                    ◄──  advanced_factor_graph.py
        │                    ◄──  advanced_generator.py  ◄──  trajectory.py
        └────────────────────►    common/ (ins3d.py, rotations.py, dataset_io.py)
```

## Challenge data for other teams

Challenge datasets must be uploaded to the shared [Google Drive folder](https://drive.google.com/drive/folders/1ITuDtuFODzus5bAaQVihR5sXhCHIapS5?usp=sharing).

Inside that shared folder, use the following structure:

```text
Projects/
└── Project-1/
    ├── Team-01/
    ├── Team-02/
    ├── Team-03/
    └── ...
```

Each team must:

1. Create one folder named `Team-xx` inside `Projects/Project-1/`.
2. Upload its challenge datasets into that team folder.
3. Keep the folder name consistent with the team ID in `GROUP_INFO.md`.
4. Include a short `README.md` or `manifest` describing each dataset, its configuration, its expected format, and the reason why the simulated cases are realistic.
5. Do not upload passwords, tokens, personal data, or unrelated files.

The repository should contain the generator and documentation for the challenge data; the shared Drive folder stores the data files used to challenge the other teams.

## Important rules

- Do not commit passwords, tokens, personal data, or local environment files.
- Every important simulated dataset must have a description and justification in the documentation.
- Commits do not replace work logs. Logs should record what was tried, what happened, and what decisions were made.
- Every component must include instructions for reproducing its results.
- Ask the instructor before using Git LFS or external storage for large files.

## Trình tự chạy V2 Realtime

> Chỉ chạy phiên bản **V2 realtime** (mô phỏng vòng kín trượt cửa sổ). Các lệnh chạy `baseline` và `v1` được bỏ qua.
>
> V2 realtime tự sinh dữ liệu mô phỏng vòng kín (IMU 100 Hz, GPS 2 Hz, nhiễu và gió) ngay trong lúc chạy, không cần chạy bước tạo dữ liệu riêng.

Tất cả lệnh dưới đây chạy từ thư mục gốc của repository trên Windows PowerShell (dùng `.\.venv\Scripts\python.exe`, hoặc `python` nếu đã kích hoạt `.venv`).

### 1. Cài đặt môi trường

Yêu cầu Python 3.11+. Nếu chưa có môi trường ảo `.venv`, tạo và cài đặt thư viện từ [requirements.txt](requirements.txt):

```powershell
# (Chỉ chạy nếu chưa có .venv)
python -m venv .venv

# Cài đặt thư viện
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 2. Chạy thuật toán V2 Realtime (CLI)

Chạy mô phỏng vòng kín với [realtime_factor_graph_v2.py](src/algorithm/realtime_factor_graph_v2.py):

```powershell
# Cấu hình mặc định (spiral_3d, 25 s, seed 42, cửa sổ 16 keyframe)
.\.venv\Scripts\python.exe -m src.algorithm.realtime_factor_graph_v2

# Chạy đúng cấu hình cửa sổ của Web UI (12 keyframe)
.\.venv\Scripts\python.exe -m src.algorithm.realtime_factor_graph_v2 --window-size 12
```

Các tham số CLI hỗ trợ:

| Tham số | Giá trị | Mặc định |
|---|---|---|
| `--mode` | `preset` \| `random_fourier` \| `custom_equation` | `preset` |
| `--preset` | `spiral_3d` \| `figure8_3d` | `spiral_3d` |
| `--duration` | Thời lượng mô phỏng (giây) | `25.0` |
| `--seed` | Seed ngẫu nhiên | `42` |
| `--window-size` | Số keyframe trong cửa sổ trượt | `16` (Web dùng `12`) |
| `--output-dir` | Thư mục lưu CSV kết quả | `artifacts/v2_demo` |

Ví dụ tùy chỉnh quỹ đạo `figure8_3d` và thư mục xuất:

```powershell
.\.venv\Scripts\python.exe -m src.algorithm.realtime_factor_graph_v2 --mode preset --preset figure8_3d --duration 25 --seed 7 --window-size 12 --output-dir artifacts/v2_demo
```

**Đầu ra:** in metrics JSON ra terminal và lưu `v2_closed_loop.csv`, `v2_gps.csv` vào `--output-dir`.

### 3. Chạy đánh giá V2 Realtime (Evaluator)

Chạy [realtime_evaluator.py](src/evaluator/realtime_evaluator.py) để benchmark 7 lượt chạy (`spiral_3d` / `figure8_3d`, seed `7`/`23`/`42`, cửa sổ `12` và `16`), kiểm tra chéo CSV/stream và chạy chẩn đoán bias IMU (đọc dữ liệu có sẵn trong `data/advanced/nominal_3d` và `data/advanced/full_challenge`):

```powershell
.\.venv\Scripts\python.exe -m src.evaluator.realtime_evaluator
```

**Đầu ra** tại `artifacts/v2_eval/`:
- `metrics.json` — bảng chỉ số RMSE, max error, thời gian giải trung bình/keyframe và kết quả kiểm tra IMU
- `tracking.png` — biểu đồ quỹ đạo XY kèm điểm GPS và sai số bám 3D theo thời gian
- `v2_closed_loop.csv`, `v2_gps.csv` — dữ liệu lượt chuẩn (`spiral_3d`, seed `42`, cửa sổ `12`)

### 4. Chạy giao diện Web tương tác (Real-time Demo)

Khởi chạy server cục bộ [app.py](src/web/app.py):

```powershell
.\.venv\Scripts\python.exe -m src.web.app
```

Mở trình duyệt tại `http://127.0.0.1:8000`, chọn phiên bản **v2** (streaming thời gian thực qua `/api/run_v2_stream`, mặc định cửa sổ 12 keyframe). Kết quả mỗi lượt chạy web được lưu tại `artifacts/web_run/v2_demo/`.

### Tài liệu tham khảo V2

- Ghi chú thuật toán và kiểm tra IMU: [docs/v2_realtime.md](docs/v2_realtime.md)
- Kết quả đánh giá trước/sau: [artifacts/v2_eval/README.md](artifacts/v2_eval/README.md)
- Biểu đồ GPS và sai số bám đường: [artifacts/v2_eval/tracking.png](artifacts/v2_eval/tracking.png)
