# ONCO-ADAPT V5.2 — BÁO CÁO NGHIỆM THU KHOA HỌC & QUYẾT ĐỊNH CHO TÁC GIẢ

**Tác giả duy nhất:** Trần An Khang (`khangtase201860@fpt.edu.vn`, ORCID `0009-0004-7530-1104`)  
**Nhánh làm việc:** `fix/recover-guard-v5-2-scientific-integrity` | **Commit đóng băng trước khi tải AMBL:** `2d884d0a72`  
**Tạp chí mục tiêu:** *Biomedical Signal Processing and Control* (Elsevier, Subscription `$0` APC)  
**Kết luận chính thức:** **`SCOPE_RESTRICTED_GO_OWNER_REVIEW`** | **Điểm bằng chứng bảo thủ nội bộ:** **`8.0 / 10`** *(Originality thuật toán `6.5/10`, Lý thuyết toán `4.5/10`, Kỹ thuật xử lý tín hiệu `8.5/10`, Độ đầy đủ & chặt chẽ bằng chứng `8.5/10`)*  
**Trạng thái nộp bài bên ngoài:** **`NOT_SUBMITTED`**

## 1. Những lỗ hổng V5.1 đã xử lý triệt để (`V52-A01`–`V52-A16`)
1. **Rút bỏ hoàn toàn các tuyên bố hở sườn:** Đã gỡ chữ *"Mondrian"* khỏi tiêu đề (vì `A3` vs `A2` là `VALID_NEGATIVE`), rút tuyên bố *"355 never-viewed patients"* (crosswalk chứng minh `278/291` DUKE & `64/64` NACT từng xuất hiện ở V1–V3 pCR với `0` rò rỉ train và `355/355` mask STV mới hoàn toàn), sửa tuyên bố *"37 strictly dimensionless"* thành 33 không thứ nguyên + 4 biến vật lý mm/deg, sửa mốc thời gian V5.1, và thay toàn bộ McNemar mức dòng (`p=0`) bằng 10.000 lượt bootstrap cụm bệnh nhân & hoán vị có sàn `p_min = 1/10001`.
2. **Kiểm chứng công bằng `A0–A14`:** Chứng minh `A2` (unstratified single-draw, gọn hơn, ít hại hơn) + `F3` thắng `A6` (`B7 + cùng conformal guard`) `+0.0192` trên `cal`, thắng `B13` trên tất cả các tập, và giảm hại bệnh nhân `2–3.5×` & hại clean `4–9×` so với `B7`.
3. **Đo độ trễ GPU độc lập thực tế trên RTX 2050 (`V52-A13`):** `p50 = 1521.1 ms`, `p95 = 1960.4 ms`, `VRAM = 986.3 MB` (`0` lần retrain backbone).
4. **Kiểm chứng độc lập thực sự mới 100% (G6):** **`BreastDCEDL_AMBL` (`N=63` u ác tính, Sheba Medical Center, Israel, `CC BY 4.0`, `100% FRESH_PATIENT`, commit khóa trước khi tải `2d884d0`):** Clean `A2−B0 = +0.0309 [+0.0052, +0.0652]` · Stress `A2−B0 = +0.0690 [+0.0436, +0.0961]` · vs `B13 = +0.0366` · vs `B7 = -0.0149` · Row harm `0.79%`, Patient-any harm `A2=4.8%` (`A4=0.0%` vs `B7=9.5%`), Giảm ca hỏng `<0.50`: `11.2%` · Scratch recomp diff `0.0e+00` -> **`CONFIRMED_FRESH_PARTIAL_7OF9`**

## 2. Việc cần tác giả xác nhận trước khi tải lên Editorial Manager
1. Mở kiểm tra bản full-text của `L01` (`10.1016/j.bspc.2026.111588`, qua tài khoản thư viện trường) và `L04` (`10.1016/j.ejrai.2026.100132`, mở trực tiếp trên trình duyệt — tạp chí Open Access).
2. Xác nhận đã thu hồi token `mamamia_dl` trên Synapse.
3. Rà soát bản thảo [pk_stop_v5_2_bspc.pdf](file:///c:/Users/ASUS/Desktop/ONCO-ADAPT/manuscript/v5_2_bspc/pk_stop_v5_2_bspc.pdf) và phụ lục trước khi tự nộp.
