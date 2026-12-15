# Phản tư và khai báo sử dụng AI · Lab Day 28 (Buổi 13)

- **MSHV:** 2A202603365 · **Họ và tên:** Nguyễn Tiến Hưng · **Lớp:** L3

## 1. Khai báo sử dụng công cụ AI

- Công cụ đã dùng (ghi `Không sử dụng` nếu tự làm hoàn toàn): **Claude Code (Anthropic, mô hình Claude Opus)**, chạy trong VS Code.
- Mục đích sử dụng: đọc hiểu đề, mã khung và trình mô phỏng `lib/sim.py`; gợi ý cài đặt các hàm trong `starter/` (CP1–CP5, sửa 4 lỗi `B1`–`B4`); hỗ trợ thiết kế và quét tham số bộ điều khiển `safe_policy_action`; viết mã phần mở rộng `stretch/` (ST1, ST2); soạn nháp báo cáo từ các số đo trong `results/`. Mọi số liệu trong báo cáo được lấy từ đầu ra của `python run.py all`, `python evaluate.py` và các script trong `stretch/`, không từ suy đoán của AI. Tôi đã đọc lại toàn bộ mã và chịu trách nhiệm giải thích từng hàm, từng quyết định trên Phiếu phát hành khi vấn đáp.

## 2. Kiểm chứng độc lập

- Nêu ít nhất một kết quả hoặc quy tắc cổng bạn đã tự kiểm chứng bằng số đo / kiểm thử đơn vị (nếu AI từng gợi ý sai, nêu rõ chỗ sai và cách phát hiện):
  1. **Kiểm thử đơn vị và máy chấm công khai:** `python run.py test` đạt 26/26 test; `python evaluate.py` đạt 70,0/70 trên P1, P2 (gồm 4 lỗi `B1`–`B4` và nút thắt đúng ở cả hai bộ: P1 `perception`, P2 `planner`).
  2. **Tự tính tay `spearman_goodness_corr`:** với ví dụ của máy chấm (`EgoMLP` hạng vòng hở 1 / vòng kín 3, `PercMLP` 2/2, `SafeRule` 3/1, `ConstVel` 4/4): Σd² = 4 + 0 + 4 + 0 = 8 ⇒ ρ = 1 − 6·8/(4·15) = 0,20, khớp đầu ra hàm. Trên dữ liệu của tôi ρ = −0,20.
  3. **Tự tính `wilson_interval`:** 51/60 với z = 1,96: p̂ = 0,85; denom = 1,0640; center = 0,8290; half = 0,0901 ⇒ [0,739; 0,919], khớp `cp4_diagnosis.json`. Quy tắc 3/N: 1 − 0,05^(1/30) = 0,0950; để đạt < 1 % cần N ≥ ln 0,05 / ln 0,99 ≈ 298,1, tức 299 lượt.
  4. **Bác bỏ một khẳng định sai trong bản nháp báo cáo:** bản nháp (do AI soạn) ghi rằng lá chắn `shield_ttc_s = 0,8 s` "còn để lọt va chạm". Tôi chạy lại cả lưới trên 24 kịch bản tuning và thấy **mọi** cặp đều 0 va chạm; 0,8 s chỉ thua vì near-miss (điểm 0,81 so với 1,00). Tương tự, câu "thất bại xuất hiện khi trễ > 0,3–0,4 s" được kiểm tra lại bằng quét trễ tại ca 2,0 m/s / 1,4 m: TTC rơi dưới 0,4 s từ +250 ms, va chạm từ +400 ms. Cả hai câu đã được sửa theo số đo.
  5. **Kiểm tra cặp bất đồng:** cặp duy nhất `v1` đạt mà `v2_staged_patch` trượt là kịch bản số 2. Tôi đối chiếu và thấy đó đúng là ca `day_occluded` duy nhất mà bản vá vẫn bỏ sót (`v2_patched_missed[2] = True`), khớp với kết luận ở mục 6 của báo cáo.
  6. **Dự đoán sai của chính tôi:** tôi đoán DAgger làm L2 vòng hở xấu đi, nhưng đo được ADE `PercMLP_plus` 0,635 m < `PercMLP` 0,915 m. Tôi giải thích lại bằng cách đọc công thức planner và bộ sinh log (`PercMLP` tăng tốc khi khoảng hở 2,5–4,6 m, còn người lái thì giảm tốc nhẹ) thay vì sửa dự đoán cho khớp.
  7. **Chống quá khớp cho thử thách mở:** tham số `safe_policy_action` được quét trên bộ kịch bản khắc nghiệt tự sinh và đánh giá trên seed khác (7, 99) với seed dùng khi thiết kế (123), không dùng dữ liệu MSHV. Kết quả 0 % va chạm ở cả 7 nhóm. Tôi cũng xác nhận đối chứng `PercMLP` thô va chạm 12,5–100 %, để chắc rằng bộ kịch bản thực sự khó.
