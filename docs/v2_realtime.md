# V2 realtime và kiểm tra IMU

## Đại lượng cần đọc

V2 mô phỏng hai chuyến bay vòng kín. Mỗi nhánh dùng ước lượng riêng để tạo lệnh PD nên vị trí thực của hai drone có thể khác nhau. Đường đen là mục tiêu, đỏ là vị trí thực của drone chỉ dùng IMU sau khởi tạo, xanh lá là vị trí thực của drone dùng FG. RMSE bám đường bằng căn của trung bình bình phương khoảng cách 3D giữa drone và mục tiêu trên mọi mẫu 100 Hz, gồm cả lúc mất GPS. Chỉ số này không đo trực tiếp sai số định vị của bộ ước lượng.

## Thay đổi trong realtime_factor_graph_v2.py

1. Trước đây tâm prior lấy lại từ nghiệm vừa tối ưu ở mỗi lần giải, kể cả khi cửa sổ chưa trượt. Nay giữ tâm đến khi bỏ nút đầu. Mô phỏng khởi tạo đúng vị trí, vận tốc và tư thế nên đặt độ lệch chuẩn ban đầu 0,01 m, 0,01 m/s và 0,001 rad. Khi trượt lấy nghiệm của nút đầu mới làm tâm, dùng 0,35 m, 0,06 m/s và 0,015 rad. Đây là prior xấp xỉ, có thể dùng lại thông tin GPS trong cửa sổ. Chưa thực hiện marginalization bằng Schur complement.
2. Bổ sung ràng buộc vận tốc tùy chọn cho từng cạnh. Tích lũy lệnh gia tốc ENU mà bộ điều khiển đã phát. Phần dư là vận tốc cuối trừ vận tốc đầu trừ tổng lệnh nhân dt. Trong mô phỏng, gia tốc thực bằng lệnh cộng gió trắng độc lập có sigma 0,35 m/s² mỗi trục. Với N mẫu 100 Hz, sigma của phần dư là 0,35 × sqrt(N) / 100 m/s. Không đưa gió thực, bias thật hoặc vị trí thật vào ràng buộc này. Lệnh chứa thành phần bám mục tiêu. Đây là nguồn thông tin bổ sung ngoài IMU và GPS. Khi có trễ cơ cấu chấp hành, gió kéo dài hoặc sai mô hình, cần hiệu chỉnh độ tin cậy hoặc bỏ qua command_dv.
3. Với r là chuẩn sai số vị trí ăng-ten đã chia sigma từng trục, nhân phần dư GPS với 1 / (1 + (r / 4,5)^4). Bản cũ dùng min(1, 4,5/r). Điểm xa nay tác động yếu hơn. Trọng số tính trước mỗi lần giải. Khi dự báo đã trôi quá xa, cách này cũng có thể giảm nhầm ảnh hưởng của GPS tốt.
4. Thay vòng TRF tối đa 120 lần đánh giá bằng tối đa ba bước Gauss–Newton có damping và thử giảm bước. Mỗi phần dư chỉ liên quan một nút hoặc hai nút kề nhau. Gom sai phân theo 15 biến và chẵn/lẻ của nút cần 30 lần nhiễu mỗi vòng. Giải hệ chuẩn thưa và chỉ nhận bước giảm chuẩn phần dư. Nếu thêm cạnh nối xa phải xem lại cách gom. Thời gian trung bình mỗi keyframe gồm tiền tích phân và giải, không gồm vẽ hay truyền web.
5. CLI và stream dùng chung mô phỏng. Trước đây batch dựng GPS quanh đường mục tiêu. Nay cả hai lấy vị trí thực nhánh FG cộng vector từ tâm đến ăng-ten đã xoay sang ENU và nhiễu cùng mẫu. Web vốn có trace GPS. Nay cập nhật cùng lượt với đường bay, tăng kích thước và độ đậm trên XY và 3D. CSV GPS lưu cả ngoại lai và mẫu đầu để vẽ. Mẫu đầu không tạo factor vì đã khởi tạo trạng thái. Trong outage không nội suy GPS.

## Vì sao đường IMU xa

V1 vẽ tích phân độc lập từ imu_dead_reckoning_3d. Đã kiểm tra thứ tự ZYX khi dựng tư thế, phép xoay lực riêng từ thân sang ENU, cộng trọng lực và thời điểm lấy mẫu đầu khoảng. Không phát hiện đảo trục. Trạng thái khởi tạo có bias bằng 0 và đường này không nhận hiệu chỉnh GPS. Bias gia tốc tích phân hai lần thành sai số vị trí. Bias gyro còn làm sai hướng chiếu trọng lực.

Kiểm tra riêng bằng check_imu trong evaluator, giữ nguyên dữ liệu và chỉ trừ bias từng mẫu từ cột 10 đến 15 của ground_truth.csv (đếm từ 0). Số đo sau khi trừ vẫn còn nhiễu và sai số tích phân.

| Dữ liệu | Thời lượng | RMSE thô (m) | RMSE trừ bias thật (m) | Lệch cuối thô (m) | Lệch cuối trừ bias (m) |
|---|---:|---:|---:|---:|---:|
| nominal_3d | 40 s | 208,96 | 11,10 | 454,39 | 27,27 |
| full_challenge | 45 s | 1052,72 | 36,40 | 2766,07 | 25,14 |

Bias thật chỉ phục vụ chẩn đoán. Web giữ đường IMU thô, có thể nhấp tên đường để ẩn khi xem GPS và FG. Ở V2 nhánh đỏ dùng IMU only. Đã bỏ phép gán vị trí bằng GPS sau mỗi bước tích phân. Bộ điều khiển dùng trạng thái IMU chưa bù bias để điều khiển drone theo mục tiêu. Cả đường đỏ và xanh lá vẽ vị trí thực của hai drone trong mô phỏng để đánh giá bám đường. V1 vẽ trực tiếp vị trí ước lượng IMU.

Giữ tên trường nofg trong API và CSV để tương thích. File cũ có thể vẫn chứa GPS thô + IMU. Khi kiểm tra API mới trong 3 giây cùng seed, 61 điểm đường đỏ giống hệt nhau giữa trường hợp 7 điểm GPS đều ngoại lai và trường hợp mất toàn bộ GPS.

Xem [bảng eval](../artifacts/v2_eval/README.md).
