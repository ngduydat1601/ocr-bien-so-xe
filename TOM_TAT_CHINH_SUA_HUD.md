# Tóm tắt các chỉnh sửa Video HUD và quét lô

Nhánh `dtm`, commit `741857a` và `f0190b1` (10/12/2026). Bản đầy đủ có số đo: `CHINH_SUA_VIDEO_HUD.md`.

| Chỉnh sửa | Chế độ | Kết quả |
|---|---|---|
| Chặn gộp nhầm hai xe khi ghép vết | Quét lô | Video 10 phút: 55 → 56/60 |
| Phát hiện video đứng hình | HUD | Video 10 phút: 53 → 56/60 |
| Bắt bước nhảy hình đến trễ sau đứng hình | HUD | Video 30 phút: 161 → 162/185 |
| Quét lại mọi xe sau đứng hình | HUD | Lưới an toàn, không đổi số |
| Tách hồ sơ khi ByteTrack chuyển ID sang xe khác | HUD | Dành cho stream, xe nối đuôi |
| Nhận biết ánh sáng ngày / đêm / hồng ngoại | HUD | Chỉ ghi nhận, không đổi kết quả đọc biển |

Mọi ngưỡng nằm trong `nguon/cau_hinh.py` (dòng 66–95). Mọi thời gian tính bằng giây qua `giay_moi_buoc = buoc_frame / fps`, nên không phụ thuộc tốc độ khung hình.

---

## Chặn gộp nhầm hai xe khi ghép vết (quét lô)

**Vấn đề.** `_gop_vao_vet` có nhánh gộp chỉ theo vị trí (tâm gần, chữ không cần giống). Xe sau dừng đúng chỗ xe trước vừa rời bị gộp vào vết đã chốt của xe trước, nên mất biển.

**Cơ chế.** Ở nhánh chỉ theo vị trí, không gộp khi đủ cả ba điều kiện: vết đã mạnh (chuỗi chính đọc từ 3 lần), lần đọc mới tự tin (từ 0.90), và chuỗi mới lệch từ 3 ký tự trở lên (khoảng cách Levenshtein). Khi đó lần đọc mới tạo vết mới.

```python
# nguon/xu_ly_video_hud.py:1181, trong _gop_vao_vet
elif kc_buoc <= 12 and kc_tam <= 0.18:
    if ocr_conf >= GOP_VET_CONF_TACH:
        chuoi_manh = _chuoi_manh_cua_vet(hs)
        if chuoi_manh and _so_ky_tu_lech(sach_moi, chuoi_manh) >= GOP_VET_LECH_KHAC_XE:
            self.so_lan_chan_gop += 1
            continue
    diem = 1.0 - kc_tam - 0.02 * kc_buoc
```

Hàm này thuộc phần quét lô của người khác; người phụ trách quét lô cần biết thay đổi này.

---

## Phát hiện video đứng hình (HUD)

**Vấn đề.** Đầu thu đứng hình 6–8 giây rồi nhảy cóc. ByteTrack giữ ID của xe cũ suốt đoạn đứng hình, rồi gán luôn ID đó cho xe mới xuất hiện ở gần chỗ cũ: một ID chứa hai xe, xe sau bị mất.

**Cơ chế.**
- Mỗi bước, thu frame về ảnh xám 160×80, so với bước trước. Sai khác trung bình dưới 0.10 là frame lặp.
- Chuỗi lặp kéo dài từ 1 giây: bỏ qua AI, HUD vẽ lại danh sách xe cũ.
- Chuỗi lặp đó kết thúc bằng bước nhảy (sai khác từ 2.0): xóa các track của ByteTrack nhưng **giữ bộ đếm ID**. Không dùng `reset()` vì nó đánh số lại từ 1, trùng hồ sơ cũ.

```python
# nguon/xu_ly_video_hud.py:202
def _chu_ky_khung(khung_bgr):
    nho = cv2.resize(khung_bgr, (160, 80), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(nho, cv2.COLOR_BGR2GRAY).astype(np.float32)

# nguon/xu_ly_video_hud.py:208
def _xoa_vet_tracker(mo_hinh_xe):
    for tracker in getattr(getattr(mo_hinh_xe, "predictor", None), "trackers", None) or []:
        tracker.tracked_stracks = []
        tracker.lost_stracks = []
        tracker.removed_stracks = []

# nguon/xu_ly_video_hud.py:334, phần lõi của _kiem_tra_dung_hinh
sai_khac = float(np.abs(chu_ky - truoc).mean())
if sai_khac < NGUONG_FRAME_LAP:
    self._so_buoc_lap += 1
    return self._so_buoc_lap * giay_moi_buoc >= GIAY_DUNG_HINH_TOI_THIEU   # True => bỏ qua AI
```

`web_don_gian.py:888` truyền `giay_moi_buoc` vào HUD.

---

## Bắt bước nhảy hình đến trễ sau đứng hình (HUD)

**Vấn đề.** Có đoạn đứng hình kết thúc bằng 1–2 frame chỉ đổi nhẹ rồi mới nhảy thật. Nếu chỉ xét frame đầu tiên sau chuỗi lặp thì không xóa track.

**Cơ chế.** Sau đoạn đứng hình, theo dõi thêm 3 bước **có thay đổi** (frame lặp xen giữa không tính). Bước đầu dùng ngưỡng 2.0; bước hai và ba dùng ngưỡng 8.0 để không nhầm với xe vừa lăn bánh. Cửa sổ tự đóng sau 1 giây.

```python
# nguon/xu_ly_video_hud.py, trong _kiem_tra_dung_hinh
if self._buoc_sau_dung:
    nguong = NGUONG_NHAY_SAU_DUNG if self._buoc_sau_dung == 1 else NGUONG_NHAY_TRE_SAU_DUNG
    if sai_khac >= nguong:
        _xoa_vet_tracker(mo_hinh_xe)
        self._buoc_sau_dung = 0
```

---

## Quét lại mọi xe sau đứng hình (HUD)

**Vấn đề.** Cảnh có thể đổi trong lúc đứng hình mà không có bước nhảy đủ lớn. Xe mới mang ID của xe đã chốt, và chu kỳ nghỉ (xe đã chốt chỉ quét lại sau 2 hoặc 6 bước) làm nó gần như không được đọc.

**Cơ chế.** Trong 1 giây sau mỗi đoạn đứng hình, bỏ chu kỳ nghỉ: quét biển mọi ID ở từng bước.

```python
# nguon/xu_ly_video_hud.py:508
dang_quet_lai_sau_dung = self.buoc_hien_tai <= self._quet_lai_den_buoc
if (tong_diem_chot >= 2.7 and not dang_quet_lai_sau_dung and not dang_cho_tach
        and (self.buoc_hien_tai - hs["lan_quet_cuoi"]) < chu_ky_nghi):
    continue
```

---

## Tách hồ sơ khi ByteTrack chuyển ID sang xe khác (HUD)

**Vấn đề.** Trên stream, xe nối đuôi mà không có đoạn đứng hình thì việc xóa track không chạy. Xe sau có thể bị gán vào ID của xe trước.

**Cơ chế.**
- `anh_xa_id` đổi ID ByteTrack sang khóa hồ sơ; hồ sơ tách ra có khóa từ 1 000 000 để không trùng ID ByteTrack.
- Lần đầu đọc được một chuỗi lạ (hồ sơ đã mạnh, đọc mới tự tin, lệch từ 3 ký tự, cùng ba ngưỡng với phần chặn gộp nhầm ở quét lô): chưa cộng phiếu, giữ trong phiếu chờ `cho_tach`.
- Đọc lại chuỗi lạ đó trong 6 bước: tạo hồ sơ mới nhãn `#ID.2`, chuyển phiếu sang, trỏ ID vào hồ sơ mới. Hồ sơ cũ giữ biển đã chốt.
- Đọc lại chuỗi cũ xen giữa (biển xe bên cạnh, số sơn trên thùng) hoặc quá 6 bước: bỏ phiếu chờ.

```python
# nguon/xu_ly_video_hud.py:463
ma_id = self.anh_xa_id.get(ma_track, ma_track)

# nguon/xu_ly_video_hud.py:753
la_chuoi_la = (bool(chuoi_manh) and float(ocr_conf) >= GOP_VET_CONF_TACH
               and _so_ky_tu_lech(sach_moi, chuoi_manh) >= GOP_VET_LECH_KHAC_XE)
if la_chuoi_la:
    if cho is not None and _tuong_dong_bien_so(sach_moi, cho["sach"]):
        del hs["cho_tach"]                          # lần đọc thứ hai => tách
        hs_moi = self._tach_ho_so(hs)
        for p in (*cho["phieu"], phieu):
            self._bo_phieu(hs_moi, p, nguong_diem_chot)
    else:                                           # lần đầu => giữ phiếu chờ
        hs["cho_tach"] = {"sach": sach_moi, "buoc": self.buoc_hien_tai, "phieu": [phieu]}
    continue
```

Kèm theo: tách `_tao_ho_so` và `_bo_phieu` để hồ sơ thường và hồ sơ tách dùng chung. Trên 3 video có đáp án, phần này chưa kích hoạt lần nào vì xóa track đã chạy trước.

---

## Nhận biết ánh sáng ngày / đêm / hồng ngoại (HUD)

**Vấn đề.** HUD chưa biết cảnh đang ban ngày, đêm có màu hay đêm hồng ngoại. Ảnh hồng ngoại làm bộ tìm xe không thấy thân xe nên HUD không tìm được biển.

**Cơ chế** (file mới `nguon/trang_thai_anh_sang.py`, lớp `BoNhanBietAnhSang`):
- Đêm hồng ngoại: khung đơn sắc (`la_anh_don_sac`), kiểm tra 1 lần mỗi giây.
- Đêm có màu: trung vị độ sáng vùng giữa của ảnh xám 160×80 dưới 58, trung vị trượt 10 giây. Dùng lại ảnh xám của bước phát hiện đứng hình.
- Bỏ qua khung đen hoặc xám đều (độ lệch chuẩn dưới 2), vì khung đen bị coi là đơn sắc.
- Chống bật tắt: 5 giây đầu theo sát; sau đó ngày ↔ đêm có màu phải giữ 60 giây, vào/ra hồng ngoại chỉ cần 2 giây.
- Không đo trên frame đứng hình. Khi ở hồng ngoại, HUD vẽ nhãn đỏ "ĐÊM HỒNG NGOẠI: dùng chế độ quét lô, không bật Video góc rộng".

```python
# nguon/trang_thai_anh_sang.py:90, phần quyết định trong _do_mot_lan
if self._la_don_sac:
    self._quan_sat = DEM_IR
elif do_sang < ANH_SANG_NGUONG_DEM_MAU:
    self._quan_sat = DEM_MAU
else:
    self._quan_sat = NGAY

# nguon/trang_thai_anh_sang.py:50, chống bật tắt trong cap_nhat
giu = (ANH_SANG_GIAY_GIU_DOI_HONG_NGOAI if DEM_IR in (quan_sat, self.trang_thai)
       else ANH_SANG_GIAY_GIU_DOI_SANG_TOI)
if self._giay_ung_vien >= giu:
    self._dat_trang_thai(quan_sat)

# nguon/xu_ly_video_hud.py:429, nối vào HUD sau bước phát hiện đứng hình
trang_thai_anh_sang = self.anh_sang.cap_nhat(self._chu_ky_truoc, khung_hien, giay_buoc)
```

Ngưỡng 58 là tạm: ảnh ban ngày và ảnh đêm camera hành trình chồng lấn nhau quanh 57–68. Hiện chính thời gian giữ 60 giây mới tách được hai loại. Cần khoảng 10 phút video trạm ban đêm để chọn lại ngưỡng. Chi phí khoảng 0.2 ms mỗi bước.

---

## Kiểm chứng lại

Script trong `du_lieu/ket_qua_kiem_tra/moc_hud/script/`:
- `moc_ht0.py`: chạy HUD trên toàn video và ghi biển chốt ra JSON;
- `so_sanh_moc.py`: so hai file JSON đó;
- `thu_anh_sang.py`: các bài thử của bộ nhận biết ánh sáng.
