# Hợp nhất INS/GPS bằng Factor Graph V2 · Nhóm 5B

- [Bản in PDF](Poster_A3.pdf) gồm một trang A3 dọc, 297 × 420 mm. Chọn khổ A3 và in ở tỷ lệ 100% để giữ nguyên kích thước. Nền màu chạy đến mép giấy.
- [Ảnh PNG](Poster_A3.png) có kích thước 3508 × 4961 px, 300 dpi.
- [Bản thiết kế SVG](Poster_A3.svg) chứa các nhóm chữ, hình minh họa và đường vẽ có thể chỉnh sửa. Ảnh drone và phông Montserrat đã được nhúng. Nếu trình biên tập bỏ qua phông nhúng, chọn Montserrat trên máy trước khi xuất.
- Hình riêng để chèn vào slide gồm [sơ đồ khối từ tiền xử lý đến Factor Graph V2](So_do_khoi_V2.png), [UAV và hệ trục thân](UAV_he_truc.png) và [sơ đồ tạo dữ liệu vòng kín](Data_Generator.png).

## Đọc sơ đồ khối V2

Sơ đồ dùng [cấu hình mặc định của bản web](../../src/web/app.py) trong lượt bay minh họa. Bộ điều khiển PD tính lệnh gia tốc dựa trên trạng thái ước lượng và quỹ đạo mục tiêu. Mô phỏng tạo dữ liệu IMU và GPS có nhiễu trong khi bay.

| Đầu vào | Tiền xử lý | Ràng buộc đưa vào đồ thị |
|---|---|---|
| IMU 100 Hz | [Tiền tích phân](../../src/algorithm/imu_preintegration.py) 50 mẫu trong 0,5 giây để tính biến thiên tư thế, vận tốc và vị trí. | Dự đoán trạng thái ở mốc mới và liên kết hai mốc liên tiếp. V2 ước lượng cả độ lệch của gia tốc kế và con quay. |
| GPS 2 Hz | So sánh vị trí ăng-ten dự đoán với vị trí đo. Chia sai số từng trục cho độ lệch chuẩn tương ứng rồi lấy độ lớn 3D. | Nhân phần dư với trọng số giảm dần theo sai số. Khi mất GPS từ giây 8 đến hết giây 13, V2 vẫn tạo mốc mới và bỏ qua ràng buộc GPS tại các mốc đó. |
| Lệnh gia tốc từ bộ điều khiển PD | Tích lũy lệnh gia tốc nhân với bước thời gian 0,01 giây. | So sánh thay đổi vận tốc giữa hai mốc với giá trị tích lũy. Tác động của gió được tính vào độ bất định của ràng buộc. |

[Bộ giải V2](../../src/algorithm/realtime_factor_graph_v2.py) neo mốc đầu, giữ tối đa 12 mốc và thực hiện tối đa ba bước Gauss–Newton mỗi lần cập nhật. Vị trí và vận tốc mới nhất được phản hồi về bộ điều khiển. Tư thế và độ lệch IMU tiếp tục được dùng để dự đoán chuyển động.

## Hệ tọa độ trên poster

| Hệ trục | Chiều dương X | Chiều dương Y | Chiều dương Z | Đại lượng |
|---|---|---|---|---|
| Gắn với thân UAV, chỉ số b | Hướng mũi | Bên trái UAV | Hướng lên khỏi lưng UAV | Lực riêng và tốc độ góc do IMU đo |
| Hệ cố định ENU, chỉ số w | Đông | Bắc | Lên | Vị trí, vận tốc và tọa độ ăng-ten GPS |

Trên ảnh, UAV hướng mũi về phía người xem nên trục Y của thân chỉ sang phải trang giấy. Hãy hình dung mình ngồi trên UAV và nhìn về phía mũi để xác định bên trái. Ba mũi tên trên thân quay theo UAV. Ba trục ENU trên biểu đồ giữ nguyên hướng.

Quy ước này suy ra từ [hàm tính tư thế](../../src/data_generator/advanced_generator.py) và [phép quay từ hệ thân sang hệ thế giới](../../src/common/rotations.py). Khi UAV nằm ngang và hướng Đông, hai bộ trục trùng hướng. Khi UAV nằm ngang và quay sang Bắc, trục X của thân hướng Bắc và trục Y hướng Tây. Ma trận `R_wb` chuyển các vectơ từ hệ thân sang ENU. Xem [mô hình INS 3D](../../src/common/ins3d.py).

## Data Generator trong mô phỏng V2

Sơ đồ minh họa nhánh Factor Graph của [mô phỏng vòng kín V2](../../src/algorithm/realtime_factor_graph_v2.py). Bộ điều khiển PD dùng quỹ đạo mục tiêu và trạng thái ước lượng để tính lệnh gia tốc. Mô hình cộng nhiễu gió để cập nhật chuyển động của UAV. Tư thế và tốc độ góc lấy từ quỹ đạo tham chiếu.

- IMU đo lực riêng và tốc độ góc ở 100 Hz. Mô hình cộng nhiễu và độ lệch thay đổi theo thời gian.
- GPS đo vị trí ăng-ten ở 2 Hz. Mô hình tính cả độ lệch của ăng-ten so với tâm UAV, nhiễu và điểm ngoại lai. Trong lượt minh họa, GPS gián đoạn từ giây 8 đến hết giây 13.
- Factor Graph nhận thêm lệnh gia tốc và trả trạng thái ước lượng cho bộ điều khiển. V2 sinh phép đo trong lúc mô phỏng.

## Các công thức trên poster

### 1. Gia tốc kế

$$
\tilde f_b = R_{wb}^{\mathsf T}(a_w-g_w)+b_a+n_a
$$

Gia tốc kế đo lực riêng trong hệ thân. Trong [mô phỏng V2](../../src/algorithm/realtime_factor_graph_v2.py), $a_w$ gồm gia tốc điều khiển và tác động của gió. Mô phỏng trừ gia tốc trọng trường $g_w=(0,0,-9{,}81)$ m/s² rồi dùng $R_{wb}^{\mathsf T}$ để chuyển từ ENU về hệ thân. $b_a$ là độ lệch cảm biến, $n_a$ là nhiễu đo.

### 2. Vị trí GPS

$$
p_{\mathrm{GPS}}=p_w+R_{wb}\,\ell_b+n_{\mathrm{GPS}}
$$

$p_w$ là vị trí tâm UAV trong ENU. Vectơ $\ell_b=(0{,}25,\,-0{,}10,\,0{,}15)$ m nối tâm UAV với ăng-ten trong hệ thân. Phép quay $R_{wb}$ chuyển vectơ này sang ENU. $n_{\mathrm{GPS}}$ gồm nhiễu và sai lệch do điểm ngoại lai. Trong hai công thức đo, bộ mô phỏng lấy $R_{wb}$ từ tư thế tham chiếu.

### 3. Trọng số GPS

$$
w(d)=\frac{1}{1+(d/4{,}5)^4}
$$

Với cấu hình trên poster, $d$ là độ lớn sai số GPS sau khi chuẩn hóa từng trục. Giá trị 4,5 là mức mà hệ số nhân phần dư giảm còn 50%. Tại $d=9$, hệ số còn khoảng 5,9%. Điểm GPS lệch xa vẫn có thể ảnh hưởng đến nghiệm với trọng số nhỏ.

### 4. Hàm mục tiêu Factor Graph

$$
X^\star=\underset{X}{\operatorname{argmin}}\left(
\lVert r_0\rVert^2+
\lVert r_{\mathrm{IMU}}\rVert^2+
\lVert W r_{\mathrm{GPS}}\rVert^2+
\lVert r_{\mathrm{cmd}}\rVert^2
\right)
$$

$X$ gồm các trạng thái trong cửa sổ trượt, tối đa 12 mốc ở lượt minh họa. Mỗi trạng thái chứa vị trí, vận tốc, tư thế và hai vectơ độ lệch cảm biến. Mỗi nhóm $r$ ghép các phần dư tương ứng, sau khi chuẩn hóa theo độ lệch chuẩn.

| Ký hiệu | Ý nghĩa trong mã nguồn |
|---|---|
| $r_0$ | Ràng buộc trạng thái đầu cửa sổ với giá trị neo. |
| $r_{\mathrm{IMU}}$ | So sánh hai trạng thái kề nhau với chuyển động suy ra từ tiền tích phân IMU. |
| $r_{\mathrm{GPS}}$ | So sánh vị trí ăng-ten dự đoán với các phép đo GPS hiện có. |
| $r_{\mathrm{cmd}}$ | So sánh biến thiên vận tốc với tích phân lệnh gia tốc giữa hai mốc. |

$W$ nhân từng phần dư GPS **trước khi bình phương**. Với độ lệch GPS chuẩn hóa có độ lớn $d$, trọng số là $1/[1+(d/4{,}5)^4]$. V2 tính trọng số trước mỗi lần giải và dùng tối đa ba bước Gauss–Newton có hệ số giảm chấn để tìm nghiệm gần đúng. Xem [các phần dư của đồ thị 3D](../../src/algorithm/advanced_factor_graph.py) và [cửa sổ trượt V2](../../src/algorithm/realtime_factor_graph_v2.py).

### 5. Sai số bám quỹ đạo 3D

$$
\mathrm{RMSE}=\sqrt{\frac{1}{N}\sum_{k=1}^{N}\lVert p_k-p_k^{\mathrm{ref}}\rVert^2}
$$

$p_k$ là vị trí thực của UAV trong mô phỏng, $p_k^{\mathrm{ref}}$ là vị trí mục tiêu cùng thời điểm. [Bộ đánh giá](../../src/evaluator/realtime_evaluator.py) tính trên $N=2501$ mốc của cả chuyến bay, kể cả lúc mất GPS.

## Đọc kết quả

Đồ thị chính minh họa hai chuyến bay mô phỏng vòng kín cùng mục tiêu, gió và nhiễu cảm biến. Một bộ điều khiển chỉ dựa vào IMU sau khởi tạo. Bộ còn lại dùng Factor Graph V2 với dữ liệu IMU, GPS khi có tín hiệu và lệnh gia tốc. Kết quả phản ánh cả cấu hình V2, gồm cả thông tin từ lệnh điều khiển.

**RMSE bám 3D** được tính bằng căn bậc hai của trung bình bình phương khoảng cách giữa vị trí thực của drone mô phỏng và vị trí mục tiêu tại cùng thời điểm. Sai số định vị của bộ ước lượng là một đại lượng khác.

| Phạm vi | Kết quả |
|---|---|
| Quỹ đạo xoắn ốc, 25 giây, 2.501 mẫu | RMSE khi chỉ dùng IMU là 33,249 m. Với V2 là 0,810 m. Mức giảm là 97,6% trong lượt này. |
| Từ giây 8 đến hết giây 13, 501 mẫu | Không có mẫu GPS. Độ lệch lớn nhất của V2 là 0,82284 m, làm tròn thành 0,82 m trên poster. |
| Đúng giây 13 | Độ lệch của nhánh chỉ dùng IMU là 22,30 m. |
| Bảy lượt, gồm quỹ đạo xoắn ốc và hình số 8 | RMSE bám 3D của V2 nằm trong khoảng 0,753–0,823 m. |

## Nguồn và cách dựng

Tên đề tài và thành viên lấy từ [thông tin nhóm](../../GROUP_INFO.md) và [bài trình bày](../Group5B_FactorGraph.pdf). Tên thành viên giữ cách viết trong hồ sơ nhóm.

1. Dùng [dữ liệu quỹ đạo](../../artifacts/v2_eval/v2_closed_loop.csv) của lượt `spiral_3d`, seed 42, cửa sổ 12 mốc. Đối chiếu khoảng mất tín hiệu với [dữ liệu GPS](../../artifacts/v2_eval/v2_gps.csv). Dùng ba nhóm tọa độ `ref`, `nofg` và `fgv2` để tính khoảng cách Euclid ở mỗi mẫu 100 Hz. Đối chiếu RMSE với [kết quả bảy lượt](../../artifacts/v2_eval/metrics.json).
2. Vẽ đường bay bằng phép chiếu trực giao với góc phương vị 45° và góc nâng 44°. Lưới ngang đặt tại z = −20 m. Khi vẽ, lấy một điểm mỗi 0,05 giây. Các phép tính dùng đủ 2.501 mẫu.
3. Sơ đồ Factor Graph minh họa bốn mốc liên tiếp từ 7 đến 8,5 giây trong cửa sổ trượt. Mỗi hình tròn biểu diễn một trạng thái. Các hình vuông biểu diễn ràng buộc. Xem [mô tả V2](../../docs/v2_realtime.md) và [mã bộ đánh giá](../../src/evaluator/realtime_evaluator.py).
4. Bản SVG là nguồn dàn trang. Nhóm `So-do-khoi-V2` chứa sơ đồ khối. Năm công thức dùng đường vector từ Matplotlib MathText để giữ nguyên ký hiệu khi in. Mỗi nhóm công thức có mã TeX trong thẻ `desc`. Các nhóm có tên `Ham-muc-tieu`, `Gia-toc-ke`, `Vi-tri-GPS`, `Trong-so-GPS` và `RMSE-bam-3D`.
5. Bản PDF được xuất từ SVG với khổ A3 dọc, lề 0, bật in nền và tắt đầu trang, chân trang của trình duyệt. Bản PNG được kết xuất từ PDF bằng PyMuPDF ở 300 dpi.

## Hình minh họa

[Ảnh drone nền trong suốt](drone.png) được tạo bằng công cụ ImageGen tích hợp trong Codex. Hình dùng để minh họa. Các quỹ đạo, đồ thị và số liệu đều được dựng riêng từ kết quả mô phỏng của nhóm.

Lời nhắc gốc cho ImageGen

> A single isolated photographic-quality 3D product render of one compact civilian research quadcopter drone in flight. This is a cutout illustration for a premium academic aviation poster. Wide landscape 3:2 canvas, transparent background. Dramatic, dynamic three-quarter front perspective with the nose and camera pointing to the viewer's left, slightly toward camera. Seen from just above the spinning propellers looking down at about 18 degrees. All four arms fully extended in X configuration, exactly four motor hubs and four two-blade black propellers. Entire quadcopter visible, no cropping, all four propeller tips with clear margin. Crisp sharp blades with just a subtle hint of spinning. A sleek sculpted pearly white matte ceramic shell over a graphite chassis, exposed machined silver motor details, elegant dark graphite camera gimbal beneath the nose with a glossy round lens, fine vents and precise miniature engineering details. Slim cyan navigation lights and tiny safety-orange markings on arm tips. Cool white studio key with strong turquoise rim lighting along the lower edges and reflective metal accenting its silhouette for placement on a dark navy blue background. Realistic ray-traced high-end product design, contrast and dimensionality. No writing or logos, no graphic elements, no arrows, no typography, no floor or shadows in space around the drone, no surrounding objects or scenery, transparent alpha only.
