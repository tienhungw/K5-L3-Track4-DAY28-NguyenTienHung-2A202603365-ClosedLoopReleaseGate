# Phần mở rộng (Stretch) · Lab Day 28 (Buổi 13)

- **MSHV:** 2A202603365 · **Họ và tên:** Nguyễn Tiến Hưng · **Lớp:** L3
- Tái lập: `python stretch/cluster_bootstrap.py` (≈ 5 s) và `python stretch/cem_hunter.py` (≈ 50 s). Kết quả đầy đủ: [`stretch/st1_result.json`](../stretch/st1_result.json), [`stretch/st2_result.json`](../stretch/st2_result.json).

## ST1 · Bootstrap theo cụm cảnh so với Wilson và bootstrap theo lượt

**Thiết lập.** 60 kịch bản ghép cặp trên dữ liệu MSHV, được gom thành 15 cụm cảnh (`cluster_id`, 4 lượt/cụm). Với mỗi cấu hình của CP4, tôi chạy lại vòng kín rồi tính ba loại khoảng 95 %: Wilson (giả định độc lập), bootstrap theo lượt (lấy lại từng lượt, 2000 lần) và bootstrap theo cụm cảnh (`scene_cluster_bootstrap_ci` của CP4, 2000 lần). Tôi đo thêm hệ số tương quan nội cụm ICC (ANOVA một chiều) và *design effect* `DEFF = 1 + (m − 1)·ICC`.

| Cấu hình | p̂ | Wilson 95 % | Bootstrap theo lượt | Bootstrap theo cụm | ICC | DEFF |
|---|---|---|---|---|---|---|
| `v1` (det-v1 + SafeRule) | 0,850 | [0,739; 0,919] | [0,750; 0,933] | [0,750; 0,933] | +0,02 | 1,05 |
| `v2_monolith` (det-v2 + PercMLP) | 0,467 | [0,346; 0,591] | [0,350; 0,583] | **[0,317; 0,617]** | +0,13 | 1,38 |
| `v2_staged_patch` | 0,983 | [0,911; 0,997] | [0,950; 1,000] | [0,950; 1,000] | 0,00 | 1,00 |

**Đọc kết quả.**
- Trên dữ liệu thật của tôi, tương quan nội cụm **yếu** (ICC ≤ 0,13), vì bộ sinh dữ liệu gán lát cắt và tham số cho từng kịch bản độc lập. Vì vậy khoảng theo cụm chỉ rộng hơn rõ ở `v2_monolith` (rộng 0,30 so với 0,23 theo lượt, đúng với DEFF 1,38 ≈ (0,30/0,23)² ≈ 1,7 trong giới hạn sai số bootstrap). Với `v1` và bản vá, hai loại bootstrap gần như trùng nhau. Tôi báo cáo đúng như vậy thay vì khẳng định "bootstrap theo cụm luôn rộng hơn".
- Với `v2_staged_patch` (59/60), cả hai bootstrap đều cho cận dưới 0,95, **cao hơn** Wilson 0,911. Đây là điểm yếu đã biết của bootstrap phân vị khi p̂ ≈ 1 (chỉ 1 lượt trượt nên phân phối bootstrap rất "nghèo"). Vì vậy cổng `R4` dùng Wilson là lựa chọn đúng.

**Thí nghiệm có kiểm soát (Monte Carlo 300 lần, 15 cụm × 4 lượt, p thật = 0,8, ICC biết trước).** Tôi đo **tỷ lệ phủ thật** của từng khoảng (danh nghĩa 95 %):

| ICC thật | Phủ Wilson | Phủ bootstrap theo lượt | Phủ bootstrap theo cụm | Độ rộng TB (W / lượt / cụm) |
|---|---|---|---|---|
| 0,0 | 0,97 | 0,96 | 0,92 | 0,197 / 0,195 / 0,188 |
| 0,3 | **0,88** | **0,85** | 0,92 | 0,196 / 0,195 / **0,261** |
| 0,6 | **0,77** | **0,75** | 0,89 | 0,191 / 0,188 / **0,306** |

Khi các lượt trong cùng cảnh tương quan, Wilson và bootstrap theo lượt giữ nguyên độ rộng (~0,19) nên **tự tin quá mức**: ở ICC = 0,6, khoảng "95 %" chỉ phủ đúng 75–77 %. Bootstrap theo cụm tự nới rộng (0,26 → 0,31) và giữ phủ quanh 89–92 %. Mức này hơi dưới 95 % vì chỉ có 15 cụm, đúng hạn chế đã biết của bootstrap với ít cụm. Kết luận cho phiếu phát hành: khi log đánh giá được cắt thành nhiều cửa sổ từ cùng một đoạn phố, phải đánh giá theo **đơn vị cụm cảnh**. Nếu không, cổng Wilson ≥ 0,80 có thể "đạt" chỉ vì đếm trùng các lượt tương quan.

## ST2 · Săn biên va chạm của `PercMLP_plus` bằng Cross-Entropy Method (CEM)

**Thiết lập.** Không gian `(v_init, gap_cut, extra_delay_s)`, `t_cut = 2,0 s`, `v_lead = 0,05 m/s`, xe phía sau `reactive`. Thất bại được định nghĩa là va chạm **hoặc** `min_ttc < 0,4 s` (dùng `min_ttc` của CP3). Mục tiêu cực tiểu là `J = 0` nếu va chạm, ngược lại `J = min_ttc`. Ngân sách **120 lượt `run_episode`/phương pháp**. CEM gồm 6 vòng × 20 mẫu, giữ 25 % mẫu tốt nhất làm elite, làm mịn 0,7, có sàn độ lệch chuẩn. Đối chứng là Monte Carlo đều với 120 mẫu. Kết quả lấy trung bình trên **20 seed**.

| Hộp tìm kiếm | Phương pháp | Số thất bại tìm được (TB / 120) | Lượt tới thất bại đầu tiên (TB) | Seed tìm ra lỗi | Tỷ lệ CEM / MC |
|---|---|---|---|---|---|
| gap 0,6–3,5 m, trễ 0–0,2 s | MC | 21,9 | 7,5 | 20/20 | |
| | CEM | **92,7** | **3,1** | 20/20 | **4,2×** |
| gap 0,6–3,5 m, trễ 0–0,8 s | MC | 50,1 | 2,4 | 20/20 | |
| | CEM | **101,6** | 2,0 | 20/20 | 2,0× |
| gap 1,4–3,5 m, trễ 0–0,2 s (miền lưới CP3) | MC | 0,0 | – | 0/20 | |
| | CEM | 0,0 | – | 0/20 | – (min TTC TB 0,48 s so với 0,55 s của MC) |
| gap 1,4–3,5 m, trễ 0–0,8 s | MC | 27,1 | 4,7 | 20/20 | |
| | CEM | **94,3** | 3,0 | 20/20 | **3,5×** |

**Đọc kết quả (trung thực).**
- CEM tìm được nhiều ca thất bại hơn Monte Carlo **2,0–4,2 lần** với cùng ngân sách, nhưng **chưa đạt mục tiêu "nhanh gấp 5 lần"** của đề. Lý do: trong các hộp có chứa lỗi, lỗi không thực sự hiếm (MC đều đã tìm ra lỗi trong vòng 2–8 lượt đầu), nên khoảng cách giữa hai phương pháp bị giới hạn. Lợi thế của CEM nằm ở chỗ **dồn mẫu vào vùng lỗi**: cho ra một tập ca thất bại dày đặc để phân tích biên, thay vì 1–2 ca rời rạc.
- Trên miền vận hành của lưới CP3 (`gap ≥ 1,4 m`) với trễ ≤ 0,2 s, **cả hai phương pháp đều không tìm thấy thất bại nào** trong 2 × 20 × 120 = 4800 lượt. CEM chỉ đẩy được TTC nhỏ nhất xuống 0,48 s (vẫn > 0,4 s). Điều này khớp với đường cong `latency_stress_curve` phẳng ở CP5: trong dải 0–200 ms, **trễ không phải trục gây lỗi** trên hành lang này.
- Mở rộng dải trễ lên 0,8 s thì lỗi xuất hiện, và CEM hội tụ về **trễ lớn** (trễ trung bình tại điểm tệ nhất 0,75 s, so với 0,68 s của MC), `v_init` cao và `gap_cut` nhỏ. Quét một chiều tại `v_init = 2,0 m/s`, `gap_cut = 1,0 m`: `min_ttc` = 0,39 s (trễ 0) → 0,18 s (+0,1 s) → va chạm (≥ +0,2 s). Ở ca biên của miền CP3 (`2,0 m/s`, `1,4 m`): 0,47 s (+0,2 s) → 0,31 s (+0,3 s) → va chạm (+0,4 s).
- Ý nghĩa cho phát hành: cổng `R6` ở 200 ms đạt một cách tầm thường. Biên lỗi thật của `PercMLP_plus` nằm ở **trễ cộng thêm ≈ 0,25–0,4 s** kết hợp với cắt ngang sát. Đây là mốc cần đưa vào cổng nếu trễ hệ thống thực tế có thể tăng (ví dụ khi chạy `det-v2` chưa lượng tử hoá trên phần cứng yếu).
