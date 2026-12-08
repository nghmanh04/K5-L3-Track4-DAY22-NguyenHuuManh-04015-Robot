# Báo cáo Day 22 · Nhánh Robot · Nhận thức 3D

Họ tên: Nguyễn Hữu Mạnh · MSSV: 04015 · Lớp: K5 L3 · Ngày: 08/12/2026

Số liệu lấy từ `src/robot/results.json`, bốn bảng CSV trong `src/robot/results/` và `ground_choice.json`, do mã TODO 1–9 của bài sinh ra. Môi trường: Windows, Python 3.12.6, NumPy 2.5.5, SciPy 1.18.1, MuJoCo 4.1.0, OpenCV 5.1.0. Ảnh mô phỏng và TUM được chấm ở 320 × 240 pixel. Các tỷ lệ trong bảng dùng thang 0–1, trừ cột có ký hiệu %.

Lệnh chạy từ thư mục gốc bằng `src/robot/.venv/Scripts/python.exe`:

```text
-X utf8 -m pytest -q src/robot/tests/test_todos.py
-X utf8 src/robot/run_all.py all
-X utf8 src/robot/run_all.py ground --seeds 5 6 7 8 9 --threshold 0.1 --eps 0.4 --out src/robot/results/ground_choice.json
-X utf8 src/robot/verify.py --rerun
```

## 1. Depth và median scaling

Nguồn: `depth.predictors.noisy.rows`, ảnh seed 0, chấm 69.870 pixel GT hợp lệ.

| predictor `noisy` | AbsRel | RMSE (m) | δ1 | scale |
|---|---|---|---|---|
| none | 0.2000 | 1.1610 | 0.4993 | 1.0000 |
| median | 0.0419 | 0.2994 | 1.0000 | 1.2671 |

Sai số 3D ở `noisy.xyz_after_lsq`: `xyz_median_m = 0.1503 m`, `xyz_p95_m = 0.6909 m`. Như vậy 95% điểm được chấm sai không quá khoảng 0.691 m sau căn LSQ trong không gian depth; 5% điểm còn lại có thể sai lớn hơn. Đây là số sau LSQ, không phải số XYZ sau median. Phép back-project rồi project có sai số lớn nhất bằng 0.0000 m trên ảnh này.

Predictor giả lập nhân depth thật với 0.8 và thêm nhiễu 5%, nên chưa căn thì sai lệch thang đo chi phối. Median scaling nhân `median(gt)/median(pred)`, đưa hai bản đồ về cùng thang để đánh giá hình dạng và nhiễu còn lại. Pred được kẹp về miền hợp lệ sau khi nhân. Scale đo được 1.2671 gần với nghịch đảo 0.8 là 1.25 nhưng còn chịu ảnh hưởng của nhiễu và phân bố depth.

Khi chạy thật không có GT dày để tính median hoặc LSQ, nên kết quả đã căn bằng GT là đánh giá có hỗ trợ GT. Độ chính xác metric trực tiếp của predictor trong thí nghiệm này phải xem hàng `none`; muốn dùng kết quả đã căn cần nguồn khoảng cách độc lập, chẳng hạn LiDAR thưa và hiệu chuẩn đúng.

## 2. Mô hình tương đối và điểm thưa

Nguồn: `depth.predictors.relative.rows`, seed 0.

| predictor `relative` | AbsRel | δ1 |
|---|---|---|
| none | 0.7454 | 0.0000 |
| median | 0.1222 | 0.9434 |
| lsq_depth | 0.0786 | 0.9241 |
| lsq_disparity | 0.0397 | 1.0000 |

Đầu ra relative được sinh theo dạng `a/z + b`. Median chỉ sửa một hệ số, không loại được độ dời `b`. Khớp affine trên depth cũng sai mô hình vì `1/(a/z+b)` không tuyến tính theo `z`. Khớp `s·pred+t ≈ 1/gt` rồi nghịch đảo khôi phục đúng quan hệ sinh dữ liệu. Seed 0 cho `s=0.3297`, `t=-0.0635`, gần các hệ số lý tưởng 1/3 và -0.2/3. AbsRel giảm từ 0.1222 sau median xuống 0.0397. δ1 là phép đếm theo ngưỡng nên không bắt buộc xếp hạng giống AbsRel; vì thế LSQ depth có AbsRel tốt hơn median nhưng δ1 thấp hơn.

Mô hình metric đã xuất mét cần được báo hàng `none`. Nếu chỉ lệch scale, có thể căn median bằng nguồn metric độc lập; nếu có cả độ dời trên depth, dùng LSQ depth. Không mặc định coi đầu ra metric là disparity.

**2b.** Nguồn: các hàng `relative` trong `sparse_align.table`; trung bình trên seed 0–4, căn disparity bằng các điểm được giữ, chấm trên toàn bộ GT hợp lệ. Tỷ lệ anchor tính trên toàn ảnh, vì thế `gt_dense` chỉ chiếm 90.98% do pixel thiếu GT.

| căn bằng | % pixel | AbsRel | xyz_p95 (m) |
|---|---|---|---|
| gt_dense | 90.9766 | 0.0397 | 0.6929 |
| sparse, mỗi 6 hàng | 7.5391 | 0.0397 | 0.6933 |
| sparse, mỗi 12 hàng | 3.7630 | 0.0398 | 0.6946 |
| sparse, mỗi 24 hàng | 1.8750 | 0.0399 | 0.6944 |

Chọn 1.8750% là mật độ thấp nhất đã thử có thể chấp nhận cho riêng nhiệm vụ căn scale/shift giả lập: AbsRel tăng khoảng 0.0001 và p95 tăng khoảng 0.0016 m so với GT dày. Không suy ra mật độ thấp hơn cũng đủ, hoặc sai số gần 0.7 m đã phù hợp cho tránh va chạm.

Trong mô phỏng, nhiễu độc lập từng pixel và toàn ảnh tuân theo cùng quan hệ affine, nên số ít anchor vẫn ước lượng được hai tham số. LiDAR thật có mật độ theo khoảng cách, che khuất, nhiễu tương quan, phản xạ kém và lệch thời gian/ngoại tham số với camera. Các điểm tập trung trên một mặt phẳng hoặc một khoảng depth hẹp cũng làm phép fit kém tin cậy. Cần đo lại trên dữ liệu thật. Phần sparse này là thí nghiệm trên seed tuning, không được trình bày như kết quả held-out.

## 3. Ngưỡng mặt đường

Nguồn: `sweep.csv` / `sweep.table`, trung bình seed 0–4 với `eps=0.4`. Các tỷ lệ mất điểm và ground recall không đổi theo eps vì được tính trước DBSCAN.

| threshold (m) | ground_recall | object_points_lost | low_obstacle_points_lost |
|---|---|---|---|
| 0.1 | 0.9665 | 0.0270 | 0.2286 |
| 0.15 | 0.9883 | 0.0505 | 0.4390 |
| 0.2 | 0.9957 | 0.0759 | 0.5866 |
| 0.3 | 0.9999 | 0.1291 | 0.9798 |

Tăng threshold nới dải inlier quanh mặt phẳng RANSAC, thu hồi thêm điểm đường nhám/cong nhưng đồng thời xóa chân vật và vật thấp. Từ 0.1 lên 0.3 m, ground recall chỉ tăng khoảng 3.34 điểm phần trăm, còn tỷ lệ mất điểm vật thấp tăng khoảng 75.11 điểm phần trăm. Trong mã runner, `object_points_lost` là tỷ lệ trên toàn bộ điểm không phải ground, gồm cả cột, tường và vật thấp, không chỉ xe/người.

Với robot cần tránh vật thấp, chọn threshold 0.1 m trong lưới đã thử: đây là ngưỡng duy nhất có low lost trung bình dưới 25% trên tập tuning. Chấp nhận còn điểm đường sót lại và nhiều FP để giữ nhiều thông tin vật thấp hơn. Mất 22.86% điểm vẫn đáng kể; chỉ số này không trực tiếp đo tỷ lệ phát hiện vật thấp nên chưa đủ để chứng minh an toàn di chuyển.

## 4. DBSCAN và box

Nguồn: `ground_default_heldout.summary` và `ground_choice.json`. Trên seed 5–9, mặc định tạo trung bình 38.2 box/khung so với 9.2 box nhãn, TP=37, FP=154, FN=9 trên 5 khung. Cấu hình tự chọn tạo 35.2 box/khung, TP=29, FP=147, FN=17.

Chỉ xe và người có box nhãn; cột, tường, vật thấp và điểm đường còn sót vẫn có thể tạo cụm, nên dự đoán trên chúng bị tính FP. Một vật bị chia thành nhiều cụm cũng tạo nhiều box; ghép Hungarian một-một chỉ cho phép tối đa một dự đoán khớp một nhãn. Ngoài ra box AABB yaw=0 bao quanh xe xoay hoặc chỉ thấy mặt chữ L thường không khít box nhãn xoay. Mean IoU của các cặp khớp ở mặc định là 0.4851 với ngưỡng ghép BEV IoU 0.3; đây không phải IoU trung bình trên tất cả dự đoán.

DBSCAN gộp hai vật khi có chuỗi điểm core nối chúng trong bán kính eps, kể cả khi tâm hai vật cách xa eps. Eps quá nhỏ, che khuất hoặc mất điểm làm một vật bị tách hay thành noise. Tác động không đơn điệu: trên tuning với threshold 0.1, eps 0.4 tạo 34.0 box/khung nhưng eps 0.6 tạo 82.2 vì thêm nhiều điểm đường sót đủ kết nối thành các cụm riêng.

LiDAR có độ phân giải góc gần cố định nên khoảng cách giữa điểm tăng theo khoảng cách tới cảm biến. Có thể tăng eps theo tầm xa hoặc gom theo các dải khoảng cách; cần giới hạn để không gộp các vật gần nhau. Đây là hướng cải tiến, bài nộp giữ DBSCAN và lưới eps bắt buộc.

## 5. Stereo và ảnh thật

Nguồn: `stereo`. Quét 12 cấu hình × 5 seed tuning = 60 dòng. Chọn p95 XYZ nhỏ nhất trong các cấu hình có coverage ≥ 0.8 trên seed 0–4: `numDisparities=32`, `blockSize=7`, coverage tuning 0.8922, p95 tuning 0.6845 m. Không dùng seed 5–9 để chọn.

| SGBM | numDisparities | blockSize | độ phủ | AbsRel | xyz_p95 (m) |
|---|---|---|---|---|---|
| seed 5–9, có kết cấu | 32 | 7 | 0.8935 | 0.0428 | 0.6708 |
| seed 5–9, không kết cấu | 32 | 7 | 0.7721 | 0.2884 | 4.7306 |

Với focal 207.8461 px và baseline 0.12 m, `z_min ≈ f·B/32 = 0.7794 m`. SGBM dùng `P1=8·7²=392`, `P2=32·7²=1568`, uniqueness=10. Cấu hình 16 disparity có coverage cao hơn nhưng không bao phủ đủ disparity của vật gần; tăng lên 48 làm mất thêm vùng ảnh trái mà không cải thiện p95 tuning so với 32/7.

Ảnh màu phẳng có nhiều block giống nhau, khiến correspondence không xác định hoặc sai; các điều kiện kiểm tra cũng loại thêm pixel. Vì `z=fB/d`, sai disparity nhỏ khi d nhỏ có thể thành sai số depth lớn. Độ phủ và sai số phải báo cùng nhau: p95 chỉ được tính tại pixel có dự đoán hữu hạn, không chứng minh các vùng thiếu depth là đi được.

Nguồn TUM: `tum.table`, trung bình 8 khung `freiburg1_xyz`, 48 dòng trong `tum.csv`. Pixel được lấy làm anchor bị loại khỏi tập chấm; các tỷ lệ 1/5/10% lấy trên GT hợp lệ.

| TUM | 1 % | 5 % | 10 % |
|---|---|---|---|
| nearest: RMSE / xyz_p95 (m) | 0.1455 / 0.1416 | 0.0917 / 0.0537 | 0.0718 / 0.0329 |
| linear: RMSE / xyz_p95 (m) | 0.1268 / 0.2621 | 0.0811 / 0.1179 | 0.0639 / 0.0718 |

Ở 10%, AbsRel nearest=0.0088, linear=0.0102. Linear khớp tốt các bề mặt trơn nhưng bắc cầu qua ranh giới tiền/hậu cảnh, tạo dải điểm có độ sâu trung gian. Nearest giữ bước nhảy rõ hơn nhưng đôi khi chép depth sai phía qua mép, tạo số ít lỗi lớn. Vì RMSE nhạy với bình phương của các lỗi lớn còn p95 là phân vị, hai chỉ số có thể xếp hạng ngược nhau; RMSE ở đây còn đo depth, p95 đo khoảng cách 3D theo tia.

Để tránh vật, ưu tiên kiểm soát p95 XYZ theo mét và độ phủ, nên nearest phù hợp hơn trong thí nghiệm này. Vẫn phải kiểm tra lỗi ở mép, vùng thiếu và 5% đuôi ngoài p95, không chỉ tin một con số trung bình. Các giá trị trong bảng là trung bình chỉ số từng khung, không phải phân vị của toàn bộ điểm gộp.

## 6. Đề xuất và rủi ro

Chọn tham số chỉ bằng 60 dòng sweep seed 0–4. Tiêu chí tự chọn: giữ các cấu hình có `low_obstacle_points_lost ≤ 0.25` trung bình trên tuning, rồi tối đa F1 trong nhóm đó. Cả ba cấu hình threshold 0.1 đạt điều kiện; eps 0.4 có F1=0.2308, hơn eps 0.6 (0.1203) và 0.8 (0.1385). Vì vậy chốt `threshold=0.1 m`, `eps=0.4 m`, `min_points=5`. Mốc 25% là lựa chọn đánh đổi cho bài lab, chưa phải yêu cầu an toàn đã được kiểm chứng.

Số dưới đây đều đo trên seed giữ lại 5–9 sau khi chốt cấu hình:

| Thiết lập | threshold | eps | P | R | F1 | low lost |
|---|---|---|---|---|---|---|
| mặc định, seed 5–9 | 0.15 | 0.6 | 0.1937 | 0.8043 | 0.3122 | 0.4547 |
| F1 tuning cao nhất, báo seed 5–9 | 0.3 | 0.8 | 0.4933 | 0.8043 | 0.6116 | 0.9237 |
| tự chọn trên seed 0–4, báo seed 5–9 | 0.1 | 0.4 | 0.1648 | 0.6304 | 0.2613 | 0.2734 |

Hai hàng đầu lấy từ `results.json`; hàng tự chọn lấy từ `results/ground_choice.json`, sinh bằng đúng lệnh đã ghi đầu báo cáo. Cấu hình tự chọn có mean IoU=0.4995, ground recall=0.9685, object points lost=0.0412. P/R/F1 được tính từ tổng TP/FP/FN theo `run_all.summarize`; các tỷ lệ mất điểm là trung bình trên khung.

Chọn giữ nhiều điểm vật thấp thay vì chỉ tối ưu F1 box xe/người, vì vật thấp không có box nhãn nên bị xóa cũng không tạo FN trong metric detection này. So với mặc định, low lost giảm từ 45.47% còn 27.34%, nhưng recall xe/người cũng giảm từ 80.43% còn 63.04%; cần thừa nhận đánh đổi đó. Low lost held-out vượt điều kiện tuning 25%, nên không thể bảo đảm mức mất điểm ấy trên cảnh mới. Giữ nguyên cấu hình đã chọn, không chọn lại theo seed 5–9.

Khi chuyển sang dữ liệu thật, mặt đường cong, dốc cục bộ và vật phản xạ kém có thể phá giả định một mặt phẳng chung, làm mất vật thấp hoặc tăng điểm đường sót. Cần kiểm chứng trên dữ liệu độc lập với nhãn vật thấp, dùng bản đồ chiếm dụng từ điểm còn lại, và kết hợp cảnh báo vùng thiếu depth. Stereo cần texture và hiệu chuẩn baseline; mô hình relative cần anchor metric. Mật độ 1.875% chỉ được xác nhận cho căn scale giả lập; với TUM 10% nearest mới cho p95 khoảng 0.0329 m trên mẫu nhỏ này. Không thể suy ra cùng mật độ đủ cho mọi môi trường.

## Bonus (nếu làm)

Không thực hiện bonus. Bài hoàn thành phần bắt buộc với predictor giả lập, stereo và mẫu TUM có sẵn.

## Dùng AI

Dùng Codex hỗ trợ đọc tài liệu (bỏ qua các file `RULES.md` theo yêu cầu), triển khai TODO 1–9, chạy test/thí nghiệm, tổng hợp số đo, soạn báo cáo và chuẩn bị Git commit/push. Số liệu được sinh bằng mã nộp; không sửa tay file kết quả, test, checker, seed hoặc lưới quét.
