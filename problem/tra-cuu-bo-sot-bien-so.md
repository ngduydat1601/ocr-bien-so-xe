# Tra cứu biển số bỏ sót biển ở video cũ

Ngày sửa: 15/12/2026 — file sửa: `luu_csdl.py`, hàm `tim_kiem_bien_so_trong_video`.

## Vấn đề

Câu SQL lấy **2000 dòng mới nhất** (`ORDER BY id DESC LIMIT 2000`) theo bộ lọc thời gian / tên video, **rồi mới** lọc biển số bằng vòng lặp Python.
Khi cơ sở dữ liệu có hơn 2000 lượt video/stream khớp bộ lọc, biển nằm ở các dòng cũ hơn không bao giờ được tìm thấy, dù đúng biển và đúng khoảng thời gian.

Mỗi video 30 phút sinh khoảng 170 lượt (đo 15/12/2026), nên chỉ sau khoảng 12 video là bắt đầu bỏ sót.
Ảnh hưởng trực tiếp yêu cầu chính thức "tìm biển theo khoảng thời gian".

## Cách sửa

- Đăng ký hàm so khớp `muc_khop(plate_normalized)` trên kết nối SQLite (`create_function`). Hàm dùng lại đúng logic cũ: làm sạch biển, khớp chính xác / chứa chuỗi / gần đúng lệch 1 ký tự (`_khoang_cach_levenshtein_toi_da_1`, chỉ khi chuỗi tìm từ 5 ký tự và bật "tìm gần đúng").
- Điều kiện `muc_khop(plate_normalized) IS NOT NULL` nằm trong `WHERE`, cột `muc_do_khop` lấy luôn từ hàm này.
- Bỏ `LIMIT 2000` và vòng lọc Python; `LIMIT gioi_han` (mặc định 200) áp dụng **sau** khi đã lọc biển.
- Không đổi: tham số hàm, các cột trả về, thứ tự mới nhất trước, lọc ngày giờ / giây video / tên video, ô biển để trống vẫn ra 200 dòng mới nhất. Nơi gọi duy nhất (`nguon/tra_cuu_va_stream.py`, tab tra cứu) không phải sửa.

Đánh đổi: mỗi lần tìm, SQLite gọi hàm Python cho từng dòng khớp bộ lọc thời gian / video. Tìm "chứa chuỗi" vốn không dùng được index nên cách cũ cũng không nhanh hơn. Trên CSDL thật hiện tại (1947 dòng) một lần tìm mất khoảng 4 ms.

## Kiểm tra

Script tạo CSDL tạm (không đụng CSDL thật) gồm 2500 lượt video, biển cần tìm `29A-123.45` nằm ở dòng cũ nhất, cộng 1 dòng ảnh đơn cùng biển (không được trả về).

| Trường hợp | Trước khi sửa | Sau khi sửa |
|---|---|---|
| Tìm `29A12345` (khớp chính xác dòng cũ nhất) | Không ra | Đạt |
| Tìm `29a-123.45` (có dấu, chữ thường) | Không ra | Đạt |
| Tìm `A1234` (chứa chuỗi) | Không ra | Đạt |
| Tìm `29A12346` (gần đúng lệch 1 ký tự) | Không ra | Đạt |
| Tắt tìm gần đúng thì `29A12346` không ra | Đạt | Đạt |
| Lọc tên video `cam_1` loại dòng của `cam_cu.mp4` | Đạt | Đạt |
| Lọc giây video 100–200 loại dòng ở giây 10–15 | Đạt | Đạt |
| Để trống: đúng 200 dòng mới nhất | Đạt | Đạt |
| Tìm `51B`: 200 dòng, bắt đầu từ dòng mới nhất | Đạt | Đạt |

Chạy lại kiểm tra: lưu đoạn dưới thành file `.py` ở ngoài repo rồi chạy bằng `.venv\Scripts\python.exe`.

```python
import sys, tempfile
from pathlib import Path

sys.path.insert(0, r"D:\VDTC\ocr-bien-so-xe")
import luu_csdl

luu_csdl.DUONG_DAN_CSDL = Path(tempfile.mkdtemp()) / "kiem_tra.sqlite3"  # không đụng CSDL thật
with luu_csdl.closing(luu_csdl._ket_noi_csdl()) as kn, kn:
    dong = [("29A-123.45", "cam_cu.mp4", 10.0)] + [(f"51B-{i:03d}.{i % 100:02d}", f"cam_{i % 7}.mp4", float(i)) for i in range(1, 2500)]
    kn.executemany(
        "INSERT INTO lich_su_bien_so (plate_normalized, source_type, video_name, first_seen_sec, last_seen_sec, captured_at) "
        "VALUES (?, 'video', ?, ?, ?, '2026-12-15 08:00:00')",
        [(b, v, s, s + 5) for b, v, s in dong],
    )
    kn.execute("INSERT INTO lich_su_bien_so (plate_normalized, source_type) VALUES ('29A-123.45', 'image')")

tim = luu_csdl.tim_kiem_bien_so_trong_video
ket_qua = {
    "khớp chính xác dòng cũ nhất": [d["muc_do_khop"] for d in tim("29A12345")] == ["Chính xác"],
    "nhập có dấu gạch/chấm vẫn khớp": [d["muc_do_khop"] for d in tim("29a-123.45")] == ["Chính xác"],
    "chứa chuỗi": [d["muc_do_khop"] for d in tim("A1234")] == ["Chứa chuỗi"],
    "gần đúng lệch 1 ký tự": [d["muc_do_khop"] for d in tim("29A12346")] == ["Gần đúng (lệch 1 ký tự)"],
    "tắt gần đúng thì không ra": tim("29A12346", cho_phep_gan_dung=False) == [],
    "lọc tên video vẫn áp dụng": tim("29A12345", ten_video_loc="cam_1") == [],
    "lọc giây video vẫn áp dụng": tim("29A12345", tu_giay_video=100, den_giay_video=200) == [],
    "để trống: 200 dòng mới nhất": [d["id"] for d in tim("")] == list(range(2500, 2300, -1)),
    "giới hạn sau khi lọc": len(tim("51B")) == 200 and tim("51B")[0]["id"] == 2500,
}
for ten, dat in ket_qua.items():
    print(("ĐẠT " if dat else "LỖI ") + ten)
print("TẤT CẢ ĐẠT" if all(ket_qua.values()) else "CÓ LỖI")
```
