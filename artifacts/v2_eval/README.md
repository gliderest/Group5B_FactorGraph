# Eval V2 realtime

Chạy `python -m src.evaluator.realtime_evaluator` từ thư mục gốc. Lệnh ghi lại [metrics.json](metrics.json) cho 7 lượt. [Quỹ đạo](v2_closed_loop.csv), [GPS](v2_gps.csv) và hình dưới dùng spiral_3d, seed 42, cửa sổ 12 như web.

![Quỹ đạo XY, GPS đo tại ăng-ten và sai số bám 3D](tracking.png)

Mỗi lượt 25 s, 2501 mẫu IMU, GPS và keyframe 2 Hz, mất GPS từ 8 đến hết 13 s, xác suất ngoại lai 6%. Cùng seed và cùng chuỗi nhiễu cho hai nhánh. Eval kiểm tra lại RMSE từ CSV, đủ 40 mốc GPS hợp lệ và tọa độ khớp stream đến sai số làm tròn 0,00051 m mỗi trục.

| Preset | Seed | Cửa sổ | RMSE IMU only (m) | RMSE V2 (m) | Max V2 (m) | Trung bình ms/keyframe |
|---|---:|---:|---:|---:|---:|---:|
| spiral_3d | 42 | 12 | 33,249 | 0,810 | 1,341 | 66 |
| spiral_3d | 42 | 16 | 33,249 | 0,812 | 1,331 | 73 |
| spiral_3d | 7 | 12 | 106,983 | 0,770 | 1,234 | 71 |
| spiral_3d | 23 | 12 | 132,451 | 0,753 | 1,916 | 75 |
| figure8_3d | 7 | 12 | 61,792 | 0,778 | 1,236 | 70 |
| figure8_3d | 23 | 12 | 63,307 | 0,759 | 1,937 | 65 |
| figure8_3d | 42 | 12 | 18,706 | 0,823 | 1,361 | 73 |

Thời gian trung bình của cả 7 lượt dưới chu kỳ 500 ms. Số đo phụ thuộc tải máy và chưa bảo đảm mọi keyframe đều kịp hạn. Chỉ thử mô phỏng, chưa có dữ liệu bay thực. Xem [mô hình lệnh điều khiển, giới hạn và kiểm tra IMU](../../docs/v2_realtime.md).

## So với mã gốc 7e4d1a1

Chạy lại stream cũ và mới trên spiral_3d, seed 42, cùng cấu hình ở trên. Chỉ hai hàng này có phép đo bản cũ. Chỉ so sánh nhánh FG. Nhánh đỏ cũ dùng GPS thô + IMU (RMSE 8,662 m). Nhánh mới chỉ tích phân IMU sau khởi tạo (RMSE 33,249 m). Các trường nofg trong CSV và JSON mới tương ứng IMU only.

| Cửa sổ | RMSE cũ → mới (m) | Giảm RMSE | Max cũ → mới (m) |
|---|---:|---:|---:|
| 12 (web) | 8,1954 → 0,8100 | 90,1% | 23,609 → 1,341 |
| 16 (CLI) | 9,0112 → 0,8121 | 91,0% | 23,942 → 1,331 |

Lượt xác minh riêng cửa sổ 12 trên mã cũ đo trung bình 3290 ms/keyframe. Để tái lập bản cũ, chạy trong checkout 7e4d1a1 với w bằng 12 hoặc 16.

```python
from src.algorithm.realtime_factor_graph_v2 import simulate_closed_loop_drone_stream
for w in (12, 16):
    print(w, list(simulate_closed_loop_drone_stream(window_size=w))[-1])
```

Mức cải thiện phản ánh toàn bộ thay đổi, gồm cả việc dùng thêm lệnh gia tốc trong mô hình. Chưa tách riêng tác động từng thay đổi.
