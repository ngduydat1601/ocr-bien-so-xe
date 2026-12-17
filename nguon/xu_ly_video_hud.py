"""Luồng xử lý Video 2 tầng (Theo dõi phương tiện ByteTrack + Bắt biển từ crop gốc 4K + Vẽ bảng HUD)."""

from collections import deque
from datetime import datetime
from pathlib import Path
import queue
import threading
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

from nguon.cau_hinh import (
    GIAY_CUA_SO_SAU_DUNG,
    GIAY_DUNG_HINH_TOI_THIEU,
    GIAY_QUET_LAI_SAU_DUNG,
    GOP_VET_CONF_TACH,
    GOP_VET_LECH_KHAC_XE,
    GOP_VET_SO_LAN_MANH,
    LOP_PHUONG_TIEN_COCO,
    NGUONG_FRAME_LAP,
    NGUONG_NHAY_SAU_DUNG,
    NGUONG_NHAY_TRE_SAU_DUNG,
    PHIEN_BAN_MO_HINH,
    SO_BUOC_CHO_TACH_HO_SO,
    SO_BUOC_THEO_DOI_SAU_DUNG,
    TY_LE_PADDING_CROP,
)
from nguon.mo_hinh_ai import doc_ky_tu_bang_svtr26, doc_lo_ky_tu_svtr26
from nguon.tien_xu_ly import (
    cai_thien_anh_crop_ocr,
    chuan_hoa_bien_so_vn,
    danh_gia_trang_thai_bien_so,
    dinh_dang_nhan_mau_bien,
    hieu_chinh_mau_theo_dinh_dang,
    khu_loa_bien_so,
    la_anh_don_sac,
    nhan_dien_mau_bien_so,
)
from nguon.trang_thai_anh_sang import DEM_IR, BoNhanBietAnhSang

# Bảng màu chuẩn theo phong cách HUD Vàng - Đen thời gian thực
MAU_VANG_BGR = (25, 208, 255)
MAU_VANG_RGB = (255, 208, 25)
MAU_DIEM_TAM_BGR = (130, 120, 255)
MAU_NEN_HUD_BGR = (22, 24, 30)
MAU_VIEN_HUD_BGR = (48, 125, 165)


def _tai_bo_font() -> tuple[ImageFont.FreeTypeFont | ImageFont.ImageFont, ...]:
    """Tải phông chữ đậm hỗ trợ đầy đủ dấu Tiếng Việt trên Windows."""
    cac_ung_vien = [
        Path("C:/Windows/Fonts/arialbd.ttf"),
        Path("C:/Windows/Fonts/segoeuib.ttf"),
        Path("C:/Windows/Fonts/tahomabd.ttf"),
    ]
    for p in cac_ung_vien:
        if p.exists():
            return (
                ImageFont.truetype(str(p), 15),  # Nhãn trên đầu xe & banner biển số HUD
                ImageFont.truetype(str(p), 14),  # Tiêu đề chính bảng HUD
                ImageFont.truetype(str(p), 12),  # Chữ phụ thẻ xe HUD
            )
    mac_dinh = ImageFont.load_default()
    return mac_dinh, mac_dinh, mac_dinh


FONT_NHAN_XE, FONT_TIEU_DE_HUD, FONT_THE_HUD = _tai_bo_font()


def _cham_diem_quang_hoc_crop(crop_bgr: np.ndarray, ocr_conf: float) -> tuple[float, bool]:
    """Chấm điểm chất lượng hiển thị thực tế: ưu tiên nét căng, tương phản tốt, không bị cháy nắng."""
    h, w = crop_bgr.shape[:2]
    yh1, yh2 = int(h * 0.12), max(int(h * 0.12) + 1, int(h * 0.88))
    xw1, xw2 = int(w * 0.10), max(int(w * 0.10) + 1, int(w * 0.90))
    loi = crop_bgr[yh1:yh2, xw1:xw2]
    xam = cv2.cvtColor(loi if loi.size > 0 else crop_bgr, cv2.COLOR_BGR2GRAY)

    ty_le_chay = float(np.mean(xam >= 238))
    he_so_chong_loa = max(0.22, 1.0 - 0.85 * ty_le_chay)
    he_so_tuong_phan = min(1.30, max(0.35, float(np.std(xam)) / 46.0))
    do_net_lap = float(cv2.Laplacian(xam, cv2.CV_64F).var())
    he_so_sac_net = min(1.30, max(0.30, float(np.log1p(do_net_lap)) / 5.5))
    he_so_co = min(1.35, (h * w) / 4000.0)

    diem = float(ocr_conf) * he_so_chong_loa * he_so_tuong_phan * he_so_sac_net * he_so_co
    dang_bi_choi = ty_le_chay >= 0.28 or float(np.mean(xam)) >= 182.0
    return diem, dang_bi_choi


def _dinh_dang_khoang_giay(buoc_dau: int, buoc_cuoi: int, buoc_frame: int, fps: float) -> str:
    """Quy đổi khoảng bước xử lý sang mốc thời gian MM:SS -> MM:SS trong video."""
    fps_an_toan = max(1.0, float(fps or 30.0))
    bf = max(1, int(buoc_frame or 1))
    s_dau = max(0.0, (buoc_dau * bf) / fps_an_toan)
    s_cuoi = max(s_dau, (buoc_cuoi * bf) / fps_an_toan)
    p1, g1 = int(s_dau // 60), int(s_dau % 60)
    p2, g2 = int(s_cuoi // 60), int(s_cuoi % 60)
    return f"{p1:02d}:{g1:02d}" if (p1 == p2 and g1 == g2) else f"{p1:02d}:{g1:02d} → {p2:02d}:{g2:02d}"


def _la_bien_chu_phu(raw_text: str) -> bool:
    """Nhận diện biển phụ / sticker chữ gắn trên đầu xe (VD: TAPLAI -> TAP481/TAP441, TAXI, HOPDONG, HYUNDAI)."""
    sach = "".join(ch for ch in (raw_text or "").upper() if ch.isalnum())
    if len(sach) < 4:
        return False
    so_chu_so = sum(1 for ch in sach if ch.isdigit())
    if so_chu_so <= 1:
        return True
    # Biển số VN không bao giờ bắt đầu bằng >= 3 chữ cái liên tiếp (dân sự: 2 số đầu; quân đội: đúng 2 chữ đầu + số)
    if sach[:3].isalpha():
        return True
    return False


def _diem_uu_tien_ung_vien_loi(raw_text: str, trang_thai: str, ocr_conf: float) -> float:
    """Xếp hạng độ ưu tiên giống biển số thật (VALID > UNCERTAIN > có cụm số > chữ hiệu phụ như TẬP LÁI) mà không vứt bỏ sớm."""
    if trang_thai == "VALID":
        bac = 3.0
    elif trang_thai == "UNCERTAIN":
        bac = 2.0
    elif not _la_bien_chu_phu(raw_text):
        bac = 1.0
    else:
        bac = 0.0
    return bac + float(ocr_conf)


def _cap_nhat_bau_chon_va_chot(
    hs: dict,
    text_chuan: str,
    ocr_conf: float,
    tam_norm: tuple[float, float],
    buoc: int,
    nguong_diem_chot: float,
) -> str:
    """Cập nhật điểm bầu chọn có chống thiên lệch đứng yên (Anti-Stationary) + ưu tiên chuỗi đỉnh >= 97%."""
    kc_buoc = buoc - hs.get("buoc_bau_chon_cuoi", -99)
    tam_cu = hs.get("tam_bau_chon_cuoi")
    dang_dung_yen = (
        tam_cu is not None
        and 0 <= kc_buoc <= 4
        and float(np.hypot(tam_norm[0] - tam_cu[0], tam_norm[1] - tam_cu[1])) < 0.015
    )
    hs["buoc_bau_chon_cuoi"] = buoc
    hs["tam_bau_chon_cuoi"] = tam_norm

    he_so_di_chuyen = 0.25 if dang_dung_yen else 1.0
    diem_cong = (float(ocr_conf) ** 3) * he_so_di_chuyen
    hs["diem_bau_chon"][text_chuan] = hs["diem_bau_chon"].get(text_chuan, 0.0) + diem_cong

    so_lan_map = hs.setdefault("so_lan_theo_bien", {})
    so_lan_map[text_chuan] = so_lan_map.get(text_chuan, 0) + 1
    ocr_max_map = hs.setdefault("ocr_max_theo_bien", {})
    ocr_max_map[text_chuan] = max(ocr_max_map.get(text_chuan, 0.0), float(ocr_conf))

    nhom_dinh = [
        b for b, d in hs["diem_bau_chon"].items()
        if ocr_max_map.get(b, 0.0) >= 0.97 and so_lan_map.get(b, 0) >= 3 and d >= nguong_diem_chot
    ]
    ung_vien_tot = max(nhom_dinh, key=hs["diem_bau_chon"].get) if nhom_dinh else max(
        hs["diem_bau_chon"], key=hs["diem_bau_chon"].get
    )
    if hs["diem_bau_chon"][ung_vien_tot] >= nguong_diem_chot and ung_vien_tot in hs["anh_theo_bien"]:
        hs["bien_chot"] = ung_vien_tot
        hs["ocr_tot_nhat"] = hs["anh_theo_bien"][ung_vien_tot][1]
    return ung_vien_tot


def _chu_ky_khung(khung_bgr: np.ndarray) -> np.ndarray:
    """Ảnh xám thu nhỏ 160x80 dùng để so 2 frame liên tiếp (phát hiện video đứng hình)."""
    nho = cv2.resize(khung_bgr, (160, 80), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(nho, cv2.COLOR_BGR2GRAY).astype(np.float32)


def _xoa_vet_tracker(mo_hinh_xe: YOLO, bo_theo_doi=None) -> bool:
    """Xóa mọi track đang theo dõi của ByteTrack nhưng GIỮ bộ đếm ID
    (tracker.reset() đánh số lại từ 1 sẽ trùng với hồ sơ #ID cũ)."""
    if bo_theo_doi is not None:
        bo_theo_doi.tracked_stracks = []
        bo_theo_doi.lost_stracks = []
        bo_theo_doi.removed_stracks = []
        return True
    du_doan = getattr(mo_hinh_xe, "predictor", None)
    ds_tracker = getattr(du_doan, "trackers", None) or []
    for tracker in ds_tracker:
        tracker.tracked_stracks = []
        tracker.lost_stracks = []
        tracker.removed_stracks = []
    return bool(ds_tracker)


def tao_bo_theo_doi_bytetrack():
    """Khởi tạo một instance BYTETracker độc lập (chạy trên CPU cho luồng Batch Video)."""
    from ultralytics.trackers.byte_tracker import BYTETracker
    from ultralytics.utils import IterableSimpleNamespace, YAML
    from ultralytics.utils.checks import check_yaml

    cau_hinh_bt = IterableSimpleNamespace(**YAML.load(check_yaml("bytetrack.yaml")))
    return BYTETracker(cau_hinh_bt)


class BoTheoDoiVideoHUD:
    """Quản lý trạng thái theo dõi phương tiện (#ID), bầu chọn biển số ổn định và dựng giao diện HUD."""

    def __init__(self, chieu_rong_hien: int = 1280, chieu_rong_hud: int = 300, so_the_hud: int = 4):
        self.chieu_rong_hien = chieu_rong_hien
        self.chieu_rong_hud = chieu_rong_hud
        self.so_the_hud = so_the_hud
        self.quy_dao: dict[int, deque[tuple[int, int]]] = {}
        self.ho_so_xe: dict[int, dict] = {}
        self.buoc_hien_tai = 0
        self.anh_sang = BoNhanBietAnhSang()  # chỉ ghi nhận trạng thái ánh sáng, chưa nối vào nhánh nhận diện nào
        self._dat_lai_dung_hinh()
        self._dat_lai_tach_ho_so()

    _KHOA_TACH_DAU = 1_000_000  # khóa của hồ sơ tách bắt đầu từ đây để không trùng ID ByteTrack

    def _dat_lai_tach_ho_so(self) -> None:
        # Tách hồ sơ: ID ByteTrack -> khóa hồ sơ nội bộ. Mặc định khóa = ID ByteTrack; hồ sơ tách ra có khóa từ _KHOA_TACH_DAU
        self.anh_xa_id: dict[int, int] = {}
        self._dem_khoa_tach = 0
        self._so_lan_tach_theo_track: dict[int, int] = {}
        self.so_lan_tach_ho_so = 0
        self.so_lan_huy_cho_tach = 0

    def _tao_ho_so(self, khoa: int, ma_track: int, ten_loai: str, nhan: str) -> dict:
        return {
            "id": khoa,
            "id_track": ma_track,
            "nhan": nhan,  # nhãn hiển thị: "#19", hồ sơ tách từ #19: "#19.2"
            "loai_xe": ten_loai,
            "diem_loai_xe": {},
            "diem_bau_chon": {},
            "anh_theo_bien": {},
            "anh_dau_theo_bien": {},
            "bien_chot": "",
            "ocr_tot_nhat": 0.0,
            "lan_quet_cuoi": -99,
            "buoc_dau": self.buoc_hien_tai,
            "buoc_thay_cuoi": 0,
            "so_buoc_thay": 0,
            "dt_hien_max": 0,
            "tam_dau_norm": (0.0, 0.0),
            "tam_cuoi_norm": (0.0, 0.0),
            "anh_canh_loi_bytes": b"",
            "anh_lan_dau_bytes": b"",
            "anh_lan_cuoi_bytes": b"",
            "_khung_cuoi_np": None,
            "_khung_loi_np": None,
            "thoi_gian_thuc_dau": None,
            "thoi_gian_thuc_cuoi": None,
            "frame_dau": None,
            "frame_cuoi": None,
            "da_luu_stream": False,
            "hop_xe_anh_loi": (0, 0, 0, 0),
            "hop_bien_anh_loi": None,
            "crop_bien_loi": None,
            "so_lan_quet_bien": 0,
            "det_bien_max": 0.0,
            "ly_do_loc_bien": {},
            "ocr_tho_tot_nhat": ("", 0.0, ""),
            "diem_tho_max": -1.0,
        }

    def _tach_ho_so(self, hs_cu: dict) -> dict:
        """ID ByteTrack của hs_cu đã chuyển sang xe khác => tạo hồ sơ mới, trỏ ID ByteTrack vào hồ sơ mới.
        Hồ sơ cũ giữ nguyên (biển đã chốt của xe trước vẫn còn)."""
        ma_track = hs_cu["id_track"]
        self._dem_khoa_tach += 1
        khoa_moi = self._KHOA_TACH_DAU + self._dem_khoa_tach
        lan = self._so_lan_tach_theo_track.get(ma_track, 1) + 1
        self._so_lan_tach_theo_track[ma_track] = lan
        hs_moi = self._tao_ho_so(khoa_moi, ma_track, hs_cu["loai_xe"], f"#{ma_track}.{lan}")
        # Đặc trưng thân xe lấy từ lần thấy gần nhất (xe mới đang ở đúng khung bao đó)
        hs_moi["diem_loai_xe"] = {hs_cu["loai_xe"]: 1.0}
        hs_moi["buoc_thay_cuoi"] = self.buoc_hien_tai
        hs_moi["so_buoc_thay"] = 1
        hs_moi["tam_dau_norm"] = hs_moi["tam_cuoi_norm"] = hs_cu["tam_cuoi_norm"]
        hs_moi["lan_quet_cuoi"] = self.buoc_hien_tai
        self.ho_so_xe[khoa_moi] = hs_moi
        self.anh_xa_id[ma_track] = khoa_moi
        self.so_lan_tach_ho_so += 1
        return hs_moi

    @staticmethod
    def _bo_phieu(hs: dict, phieu: dict, nguong_diem_chot: float) -> None:
        """Cộng 1 lần đọc VALID vào hồ sơ: giữ ảnh đẹp nhất theo từng chuỗi rồi cập nhật bầu chọn / chốt."""
        text = phieu["text"]
        cu = hs["anh_theo_bien"].get(text)
        if cu is None or phieu["diem_qh"] >= cu[0]:
            bytes_khung = phieu["lay_bytes"]()
            if cu is None and bytes_khung:
                hs.setdefault("anh_dau_theo_bien", {}).setdefault(text, bytes_khung)
            hs["anh_theo_bien"][text] = (
                phieu["diem_qh"],
                phieu["conf"],
                phieu["anh"],
                phieu["con_choi"],
                bytes_khung,
                phieu["du_lieu_db"],
            )
        _cap_nhat_bau_chon_va_chot(hs, text, phieu["conf"], phieu["tam"], phieu["buoc"], nguong_diem_chot)
        if hs["bien_chot"]:
            hs["anh_canh_loi_bytes"] = b""
            hs["_khung_loi_np"] = None
            hs["crop_bien_loi"] = None

    def _dat_lai_dung_hinh(self) -> None:
        self._chu_ky_truoc: np.ndarray | None = None
        self._so_buoc_lap = 0
        self._buoc_sau_dung = 0  # > 0: đang ở bước có thay đổi thứ mấy ngay sau một đoạn đứng hình (cửa sổ theo dõi sau đứng hình)
        self._so_buoc_tu_khi_mo = 0  # số bước (kể cả frame lặp) kể từ khi mở cửa sổ theo dõi sau đứng hình
        self._ds_xe_frame_cuoi: list[dict] = []
        self.so_lan_xoa_tracker = 0
        self.so_lan_xoa_tracker_tre = 0  # số lần xóa ở bước 2..N (chỉ cửa sổ theo dõi sau đứng hình mới bắt được)
        self.so_buoc_bo_qua_dung_hinh = 0
        self._quet_lai_den_buoc = -1  # quét lại sau đứng hình: đến hết bước này thì bỏ chu kỳ nghỉ (quét biển mọi ID)

    def dat_lai(self, mo_hinh_xe: YOLO | None = None) -> None:
        """Xóa lịch sử quỹ đạo & bộ đếm #ID khi chuyển sang video mới."""
        self.quy_dao.clear()
        self.ho_so_xe.clear()
        self.buoc_hien_tai = 0
        self._bo_tracker_batch = None
        self.anh_sang.dat_lai()
        self._dat_lai_dung_hinh()
        self._dat_lai_tach_ho_so()
        if mo_hinh_xe is not None and getattr(mo_hinh_xe, "predictor", None) is not None:
            mo_hinh_xe.predictor = None

    def _kiem_tra_dung_hinh(
        self, khung_goc_bgr: np.ndarray, mo_hinh_xe: YOLO, giay_moi_buoc: float, bo_theo_doi=None
    ) -> bool:
        """Theo dõi video đứng hình (frame lặp >= GIAY_DUNG_HINH_TOI_THIEU giây).
        - Trả về True nếu frame này nằm trong đoạn đứng hình => bỏ qua AI (không có thông tin mới).
        - Khi hình chạy lại bằng một bước nhảy cóc: xóa track ByteTrack để xe xuất hiện sau đó nhận #ID mới,
          tránh xe sau bị gán vào #ID (đã chốt biển) của xe trước.
        - Bước nhảy có thể đến trễ (sau 1-2 frame chuyển tiếp đổi nhẹ) => theo dõi thêm
          SO_BUOC_THEO_DOI_SAU_DUNG bước có thay đổi; bước 1 dùng NGUONG_NHAY_SAU_DUNG, các bước sau dùng
          NGUONG_NHAY_TRE_SAU_DUNG (cao hơn, để xe vừa lăn bánh sau cảnh tĩnh không làm xóa track)."""
        chu_ky = _chu_ky_khung(khung_goc_bgr)
        truoc, self._chu_ky_truoc = self._chu_ky_truoc, chu_ky
        if truoc is None or truoc.shape != chu_ky.shape:
            self._so_buoc_lap = 0
            self._buoc_sau_dung = 0
            return False

        sai_khac = float(np.abs(chu_ky - truoc).mean())
        if self._buoc_sau_dung:
            # Giới hạn thời gian thực của cửa sổ: cảnh có nhiều đoạn lặp ngắn xen kẽ không được giữ cửa sổ mở mãi
            self._so_buoc_tu_khi_mo += 1
            if self._so_buoc_tu_khi_mo * giay_moi_buoc > GIAY_CUA_SO_SAU_DUNG:
                self._buoc_sau_dung = 0
        if sai_khac < NGUONG_FRAME_LAP:
            self._so_buoc_lap += 1
            return self._so_buoc_lap * giay_moi_buoc >= GIAY_DUNG_HINH_TOI_THIEU

        # Cửa sổ theo dõi chỉ đếm bước CÓ thay đổi: frame lặp xen giữa (vd. chuyển tiếp -> lặp 2 frame -> nhảy cóc,
        # đo được ở video 30 phút 24:56) không mang tin "hình đã chạy lại" nên không làm cửa sổ hết hạn.
        if self._so_buoc_lap * giay_moi_buoc >= GIAY_DUNG_HINH_TOI_THIEU:
            self._buoc_sau_dung = 1
            self._so_buoc_tu_khi_mo = 0
            # Quét lại sau đứng hình: cảnh có thể đã đổi trong lúc đứng hình dù không có bước nhảy đủ lớn => quét lại mọi ID một lúc
            self._quet_lai_den_buoc = self.buoc_hien_tai + int(np.ceil(GIAY_QUET_LAI_SAU_DUNG / max(1e-3, giay_moi_buoc)))
        elif self._buoc_sau_dung:
            self._buoc_sau_dung += 1
            if self._buoc_sau_dung > SO_BUOC_THEO_DOI_SAU_DUNG:
                self._buoc_sau_dung = 0

        if self._buoc_sau_dung:
            nguong = NGUONG_NHAY_SAU_DUNG if self._buoc_sau_dung == 1 else NGUONG_NHAY_TRE_SAU_DUNG
            if sai_khac >= nguong:
                if _xoa_vet_tracker(mo_hinh_xe, bo_theo_doi=bo_theo_doi):
                    self.so_lan_xoa_tracker += 1
                    if self._buoc_sau_dung > 1:
                        self.so_lan_xoa_tracker_tre += 1
                self._buoc_sau_dung = 0
        self._so_buoc_lap = 0
        return False

    def xu_ly_khung_video(
        self,
        khung_goc_bgr: np.ndarray,
        mo_hinh_xe: YOLO,
        mo_hinh_bien: YOLO,
        bo_svtr_onnx: tuple,
        thiet_bi: str,
        ds_ma_lop_xe: list[int],
        nguong_conf_xe: float = 0.35,
        nguong_conf_bien: float = 0.25,
        bat_chuan_hoa: bool = True,
        model_version: str = PHIEN_BAN_MO_HINH,
        ve_hud: bool = True,
        giay_moi_buoc: float | None = None,
        chi_so_frame: int | None = None,
        bo_theo_doi=None,
        imgsz_xe: int = 640,
    ) -> dict:
        """Chạy theo dõi xe + đọc biển thích nghi mọi độ phân giải (144p → 4K) + tùy chọn bỏ vẽ HUD khi quét nhanh.
        giay_moi_buoc = buoc_frame / fps (để đo độ dài đoạn video đứng hình); None => coi 1 bước ~ 0.133 s (15 FPS, nhảy 2)."""
        self.buoc_hien_tai += 1
        h_goc, w_goc = khung_goc_bgr.shape[:2]
        ty_le_hien = self.chieu_rong_hien / float(max(1, w_goc))
        h_hien = int(h_goc * ty_le_hien)
        noi_suy_khung = cv2.INTER_CUBIC if w_goc < self.chieu_rong_hien else cv2.INTER_LINEAR
        khung_hien_cache: list[np.ndarray | None] = [None]

        def _lay_khung_hien() -> np.ndarray:
            """Chỉ tạo khung 1280px khi thật sự cần vẽ HUD hoặc lưu ảnh bằng chứng."""
            if khung_hien_cache[0] is None:
                khung_hien_cache[0] = (
                    cv2.resize(khung_goc_bgr, (self.chieu_rong_hien, h_hien), interpolation=noi_suy_khung)
                    if w_goc != self.chieu_rong_hien
                    else khung_goc_bgr.copy()
                )
            return khung_hien_cache[0]

        # Đồng bộ chuẩn khung hình 1280px cho ByteTrack ở cả chế độ hiển thị HUD lẫn chạy ngầm
        khung_track = _lay_khung_hien()
        ty_le_track = ty_le_hien

        ty_le_nguoc_track = 1.0 / ty_le_track
        ty_le_sang_hien = ty_le_hien / ty_le_track
        dung_fp16 = thiet_bi != "cpu"

        # 0. Video đứng hình: bỏ qua AI trên frame lặp, giữ nguyên HUD; khi hình nhảy cóc lại thì xóa track cũ
        giay_buoc = giay_moi_buoc or (2.0 / 15.0)
        if self._kiem_tra_dung_hinh(khung_goc_bgr, mo_hinh_xe, giay_buoc, bo_theo_doi=bo_theo_doi):
            self.so_buoc_bo_qua_dung_hinh += 1
            ds_xe_cu = [x for x in self._ds_xe_frame_cuoi if x["id"] in self.ho_so_xe]
            return {
                "anh_ve": self._ve_giao_dien_hud(_lay_khung_hien(), ds_xe_cu) if ve_hud else None,
                "xe_ms": 0.0,
                "bien_ocr_ms": 0.0,
                "tong_ms": 0.0,
                "so_xe_khung_hinh": len(ds_xe_cu),
                "tong_xe_da_chot_bien": len({v["bien_chot"] for v in self.ho_so_xe.values() if v["bien_chot"]}),
                "dung_hinh": True,
                "trang_thai_anh_sang": self.anh_sang.trang_thai,
            }

        # Trạng thái ánh sáng (chỉ ghi nhận): dùng lại ảnh xám 160x80 vừa tạo ở bước phát hiện đứng hình
        trang_thai_anh_sang = self.anh_sang.cap_nhat(self._chu_ky_truoc, khung_track, giay_buoc)

        # 1. Phát hiện & theo dõi phương tiện (khi chạy ngầm đưa thẳng <= 640px vào track, không qua bước 1280px)
        conf_xe_thuc = min(float(nguong_conf_xe), 0.22) if h_goc <= 360 else float(nguong_conf_xe)
        t0 = time.perf_counter()
        tham_so_xe = dict(
            imgsz=int(imgsz_xe),
            conf=conf_xe_thuc,
            iou=0.5,
            classes=ds_ma_lop_xe,
            half=dung_fp16,
            device=thiet_bi,
            verbose=False,
        )
        if bo_theo_doi is None:
            hop_xe = mo_hinh_xe.track(
                source=khung_track,
                persist=True,
                tracker="bytetrack.yaml",
                **tham_so_xe,
            )[0].boxes
            ds_hop_xe = (
                list(zip(
                    hop_xe.xyxy.cpu().numpy(),
                    hop_xe.conf.cpu().numpy(),
                    hop_xe.cls.cpu().numpy().astype(int),
                    hop_xe.id.cpu().numpy().astype(int),
                ))
                if hop_xe is not None and hop_xe.id is not None and len(hop_xe) > 0
                else []
            )
        else:
            hop_xe = mo_hinh_xe.predict(source=khung_track, **tham_so_xe)[0].boxes
            if hop_xe is not None and len(hop_xe) > 0:
                bo_theo_doi.update(hop_xe.cpu().numpy(), khung_track)
                ds_hop_xe = [
                    (vet.xyxy, vet.score, int(vet.cls), vet.track_id)
                    for vet in bo_theo_doi.tracked_stracks
                    if vet.frame_id == bo_theo_doi.frame_id
                ]
            else:
                ds_hop_xe = []
        t_xe_ms = (time.perf_counter() - t0) * 1000.0

        bytes_khung_frame_cache: list[bytes | None] = [None]

        def _lay_bytes_frame_nay() -> bytes:
            if bytes_khung_frame_cache[0] is None:
                ok_jpg, buf_jpg = cv2.imencode(".jpg", _lay_khung_hien(), [int(cv2.IMWRITE_JPEG_QUALITY), 85])
                bytes_khung_frame_cache[0] = buf_jpg.tobytes() if ok_jpg else b""
            return bytes_khung_frame_cache[0]

        ds_xe_frame: list[dict] = []
        if ds_hop_xe:
            thoi_diem_hien_tai = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            khung_sach_np = _lay_khung_hien()

            for box, conf_xe, ma_lop, ma_id in ds_hop_xe:
                xt1, yt1, xt2, yt2 = [float(v) for v in box]
                xh1, yh1, xh2, yh2 = (
                    xt1 * ty_le_sang_hien,
                    yt1 * ty_le_sang_hien,
                    xt2 * ty_le_sang_hien,
                    yt2 * ty_le_sang_hien,
                )
                if (xh2 - xh1) < 18 or (yh2 - yh1) < 18:
                    continue
                x1, y1 = int(xt1 * ty_le_nguoc_track), int(yt1 * ty_le_nguoc_track)
                x2, y2 = int(xt2 * ty_le_nguoc_track), int(yt2 * ty_le_nguoc_track)
                ten_loai = LOP_PHUONG_TIEN_COCO.get(int(ma_lop), "Xe")
                ma_track = int(ma_id)
                ma_id = self.anh_xa_id.get(ma_track, ma_track)  # khóa hồ sơ (khác ID ByteTrack nếu hồ sơ đã được tách)
                hs = self.ho_so_xe.get(ma_id)
                if hs is None:
                    hs = self.ho_so_xe[ma_id] = self._tao_ho_so(ma_id, ma_track, ten_loai, f"#{ma_track}")
                hs["diem_loai_xe"][ten_loai] = hs["diem_loai_xe"].get(ten_loai, 0.0) + float(conf_xe)
                hs["loai_xe"] = max(hs["diem_loai_xe"], key=hs["diem_loai_xe"].get)
                hs["buoc_thay_cuoi"] = self.buoc_hien_tai
                hs["so_buoc_thay"] += 1
                if chi_so_frame is not None:
                    if hs.get("frame_dau") is None:
                        hs["frame_dau"] = int(chi_so_frame)
                    hs["frame_cuoi"] = int(chi_so_frame)
                if not hs["anh_lan_dau_bytes"]:
                    bytes_dau = _lay_bytes_frame_nay()
                    if bytes_dau:
                        hs["anh_lan_dau_bytes"] = bytes_dau
                        hs["thoi_gian_thuc_dau"] = thoi_diem_hien_tai
                hs["_khung_cuoi_np"] = khung_sach_np
                hs["anh_lan_cuoi_bytes"] = b""
                hs["thoi_gian_thuc_cuoi"] = thoi_diem_hien_tai
                box_hien = (int(xh1), int(yh1), int(xh2), int(yh2))
                tam_norm_xe = (((xh1 + xh2) * 0.5) / max(1.0, float(self.chieu_rong_hien)), ((yh1 + yh2) * 0.5) / max(1.0, float(h_hien)))
                if hs["so_buoc_thay"] == 1:
                    hs["tam_dau_norm"] = tam_norm_xe
                hs["tam_cuoi_norm"] = tam_norm_xe
                dt_hien = max(1, (box_hien[2] - box_hien[0]) * (box_hien[3] - box_hien[1]))
                chua_co_anh_loi = not hs["anh_canh_loi_bytes"] and hs.get("_khung_loi_np") is None
                if not hs["bien_chot"] and (chua_co_anh_loi or dt_hien > hs["dt_hien_max"] * 1.15):
                    hs["dt_hien_max"] = max(hs["dt_hien_max"], dt_hien)
                    hs["_khung_loi_np"] = khung_sach_np
                    hs["anh_canh_loi_bytes"] = b""
                    hs["hop_xe_anh_loi"] = box_hien
                else:
                    hs["dt_hien_max"] = max(hs["dt_hien_max"], dt_hien)
                self.quy_dao.setdefault(int(ma_id), deque(maxlen=36)).append(((box_hien[0] + box_hien[2]) // 2, box_hien[3]))
                ds_xe_frame.append({
                    "id": int(ma_id),
                    "loai_xe": hs["loai_xe"],
                    "conf_xe": float(conf_xe),
                    "box_hien": box_hien,
                    "box_goc": (max(0, x1), max(0, y1), min(w_goc, x2), min(h_goc, y2)),
                })

        self._ds_xe_frame_cuoi = ds_xe_frame

        # 2. Lọc các xe cần quét biển số ở bước hiện tại (bỏ qua xe đã chốt ổn định đang trong chu kỳ nghỉ)
        ds_xe_can_quet: list[dict] = []
        for xe in ds_xe_frame:
            hs = self.ho_so_xe[xe["id"]]
            tong_diem_chot = hs["diem_bau_chon"].get(hs["bien_chot"], 0.0)
            anh_hien_tai_con_choi = (
                hs["anh_theo_bien"].get(hs["bien_chot"])[3]
                if hs["bien_chot"] in hs["anh_theo_bien"]
                else True
            )
            chu_ky_nghi = 2 if anh_hien_tai_con_choi else 6
            dang_quet_lai_sau_dung = self.buoc_hien_tai <= self._quet_lai_den_buoc  # quét lại sau đứng hình
            # Đang chờ xác nhận xe khác để tách hồ sơ (phiếu chờ còn hạn) => quét ngay
            dang_cho_tach = self.buoc_hien_tai - hs.get("cho_tach", {}).get("buoc", -10**9) <= SO_BUOC_CHO_TACH_HO_SO
            if (
                tong_diem_chot >= 2.7
                and not dang_quet_lai_sau_dung
                and not dang_cho_tach
                and (self.buoc_hien_tai - hs["lan_quet_cuoi"]) < chu_ky_nghi
            ):
                continue
            hs["lan_quet_cuoi"] = self.buoc_hien_tai
            ds_xe_can_quet.append(xe)

        # 3. Chạy YOLO tìm biển số 1 lần trên toàn khung hình rồi ghép vào từng xe + Batch SVTR26 đọc chữ
        t1 = time.perf_counter()
        t_ocr_ms = 0.0
        if ds_xe_can_quet:
            la_res_thap = h_goc <= 480
            conf_bien_predict = min(float(nguong_conf_bien), 0.18) if h_goc <= 360 else float(nguong_conf_bien)
            kq_toan_khung = mo_hinh_bien.predict(
                source=khung_goc_bgr,
                imgsz=640,
                conf=conf_bien_predict,
                iou=0.5,
                half=dung_fp16,
                device=thiet_bi,
                verbose=False,
            )[0]
            t_bien_ms = (time.perf_counter() - t1) * 1000.0

            he_so_res = min(1.0, h_goc / 1080.0)
            le_ria = max(1, int(6 * he_so_res))
            rong_bien_min = max(9, int(34 * he_so_res))
            cao_bien_min = max(4, int(14 * he_so_res))
            nguong_dc_min = conf_bien_predict if la_res_thap else max(float(nguong_conf_bien), 0.30)

            ds_crop_bien: list[np.ndarray] = []
            ds_lien_ket_id: list[tuple[int, np.ndarray, float, list[int]]] = []

            if kq_toan_khung.boxes is not None and len(kq_toan_khung.boxes) > 0:
                boxes_toan_khung = kq_toan_khung.boxes.xyxy.cpu().numpy()
                confs_toan_khung = kq_toan_khung.boxes.conf.cpu().numpy()
            else:
                boxes_toan_khung = np.empty((0, 4), dtype=np.float32)
                confs_toan_khung = np.empty((0,), dtype=np.float32)

            for xe in ds_xe_can_quet:
                hs_xe = self.ho_so_xe[xe["id"]]
                hs_xe["so_lan_quet_bien"] += 1
                if len(boxes_toan_khung) == 0:
                    continue
                xg1, yg1, xg2, yg2 = xe["box_goc"]
                dt_xe_nay = max(1, (xg2 - xg1) * (yg2 - yg1))

                cac_hop_trong_xe = [
                    (bb, dc)
                    for bb, dc in zip(boxes_toan_khung, confs_toan_khung)
                    if xg1 <= ((bb[0] + bb[2]) * 0.5) <= xg2 and yg1 <= ((bb[1] + bb[3]) * 0.5) <= yg2
                ]
                if not cac_hop_trong_xe:
                    continue

                rong_xe_goc = max(1.0, float(xg2 - xg1))
                ung_vien_hop = sorted(
                    cac_hop_trong_xe,
                    key=lambda cap_b: float(cap_b[1]) * (1.0 - 0.30 * abs((((cap_b[0][0] + cap_b[0][2]) * 0.5 - xg1) / rong_xe_goc) - 0.5)),
                    reverse=True,
                )
                so_hop_xe_nay = 0
                for bb, dc in ung_vien_hop:
                    dc_f = float(dc)
                    hs_xe["det_bien_max"] = max(hs_xe["det_bien_max"], dc_f)
                    gx1, gy1, gx2, gy2 = [int(v) for v in bb]

                    det_thap = dc_f < nguong_dc_min
                    if dc_f < conf_bien_predict:
                        if not hs_xe["bien_chot"] and hs_xe["crop_bien_loi"] is None:
                            cb_thu = khung_goc_bgr[max(0, gy1) : min(h_goc, gy2), max(0, gx1) : min(w_goc, gx2)].copy()
                            if cb_thu.size > 0:
                                hs_xe["crop_bien_loi"] = cb_thu
                        hs_xe["ly_do_loc_bien"]["Độ tin cậy Det biển thấp"] = hs_xe["ly_do_loc_bien"].get("Độ tin cậy Det biển thấp", 0) + 1
                        continue
                    cham_ria = (gx1 <= le_ria or gy1 <= le_ria or gx2 >= w_goc - le_ria or gy2 >= h_goc - le_ria)
                    if (gx2 - gx1) < rong_bien_min or (gy2 - gy1) < cao_bien_min:
                        hs_xe["ly_do_loc_bien"]["Kích thước biển quá nhỏ (xe ở xa)"] = hs_xe["ly_do_loc_bien"].get("Kích thước biển quá nhỏ (xe ở xa)", 0) + 1
                        continue

                    tam_bx_goc = (gx1 + gx2) * 0.5
                    tam_by_goc = (gy1 + gy2) * 0.5
                    if xe["loai_xe"] != "Xe máy":
                        le_ngang = (xg2 - xg1) * 0.08
                        if tam_bx_goc < xg1 + le_ngang or tam_bx_goc > xg2 - le_ngang:
                            hs_xe["ly_do_loc_bien"]["Vị trí biển lệch rìa ngang thân xe"] = hs_xe["ly_do_loc_bien"].get("Vị trí biển lệch rìa ngang thân xe", 0) + 1
                            continue

                    bi_xe_nho_che = False
                    for xe_khac in ds_xe_frame:
                        if xe_khac["id"] == xe["id"]:
                            continue
                        kx1, ky1, kx2, ky2 = xe_khac["box_goc"]
                        dt_khac = max(1, (kx2 - kx1) * (ky2 - ky1))
                        if dt_khac < dt_xe_nay * 0.85 and kx1 <= tam_bx_goc <= kx2 and ky1 <= tam_by_goc <= ky2:
                            bi_xe_nho_che = True
                            break
                    if bi_xe_nho_che:
                        hs_xe["ly_do_loc_bien"]["Bị xe khác che khuất trước biển"] = hs_xe["ly_do_loc_bien"].get("Bị xe khác che khuất trước biển", 0) + 1
                        continue

                    px = max(1, int((gx2 - gx1) * TY_LE_PADDING_CROP))
                    py = max(1, int((gy2 - gy1) * TY_LE_PADDING_CROP))
                    crop_bien = khung_goc_bgr[max(0, gy1 - py) : min(h_goc, gy2 + py), max(0, gx1 - px) : min(w_goc, gx2 + px)].copy()
                    if crop_bien.size == 0:
                        continue
                    if crop_bien.shape[1] < 64:
                        he_phong_b = 64.0 / float(max(1, crop_bien.shape[1]))
                        crop_bien = cv2.resize(
                            crop_bien,
                            (64, max(16, int(crop_bien.shape[0] * he_phong_b))),
                            interpolation=cv2.INTER_CUBIC,
                        )
                    bbox_hien = [
                        int(gx1 * ty_le_hien),
                        int(gy1 * ty_le_hien),
                        int(gx2 * ty_le_hien),
                        int(gy2 * ty_le_hien),
                    ]
                    tam_norm_b = (tam_bx_goc / max(1.0, float(w_goc)), tam_by_goc / max(1.0, float(h_goc)))
                    ds_crop_bien.append(crop_bien)
                    ds_lien_ket_id.append((xe["id"], crop_bien, float(dc), bbox_hien, tam_norm_b, cham_ria, det_thap))
                    so_hop_xe_nay += 1
                    if so_hop_xe_nay >= 2:
                        break

            if ds_crop_bien:
                t2 = time.perf_counter()
                kq_ocr_lo = doc_lo_ky_tu_svtr26(ds_crop_bien, bo_svtr_onnx[0], bo_svtr_onnx[1])
                t_ocr_ms = (time.perf_counter() - t2) * 1000.0
                det_moi_xe_ms = t_bien_ms / max(1, len(ds_xe_can_quet))
                ocr_moi_bien_ms = t_ocr_ms / max(1, len(ds_crop_bien))
                bytes_khung_sach: bytes | None = None
                nguong_ocr_min = 0.62 if la_res_thap else 0.72
                nguong_diem_chot = 1.05 if la_res_thap else 1.20
                da_bau_chon_frame: set[int] = set()
                don_sac_khung = la_anh_don_sac(khung_track)

                for (ma_id, crop_bien, det_conf_b, bbox_hien, tam_norm_b, cham_ria, det_thap), (raw_text, ocr_conf) in zip(ds_lien_ket_id, kq_ocr_lo):
                    bbox_goc_b = (
                        int(bbox_hien[0] / ty_le_hien),
                        int(bbox_hien[1] / ty_le_hien),
                        int(bbox_hien[2] / ty_le_hien),
                        int(bbox_hien[3] / ty_le_hien),
                    )
                    mau_bien = nhan_dien_mau_bien_so(
                        crop_bien,
                        anh_don_sac=don_sac_khung,
                        anh_toan_canh=khung_goc_bgr,
                        hop_bien=bbox_goc_b,
                    )
                    text_chuan = chuan_hoa_bien_so_vn(raw_text, mau_bien) if bat_chuan_hoa else raw_text
                    trang_thai = danh_gia_trang_thai_bien_so(text_chuan, ocr_conf, nguong_hop_le=0.55 if la_res_thap else 0.60, mau_bien=mau_bien)
                    anh_luu_hud = crop_bien

                    # Nếu biển bị tối hoặc chói nắng làm lần đọc đầu kém tự tin hoặc sai chuẩn -> cải thiện và đọc lại
                    if trang_thai != "VALID" or ocr_conf < 0.82:
                        crop_khu_loa, da_khu_loa = cai_thien_anh_crop_ocr(crop_bien)
                        if da_khu_loa:
                            raw_kl, conf_kl = doc_ky_tu_bang_svtr26(crop_khu_loa, bo_svtr_onnx[0], bo_svtr_onnx[1])
                            text_kl = chuan_hoa_bien_so_vn(raw_kl, mau_bien) if bat_chuan_hoa else raw_kl
                            tt_kl = danh_gia_trang_thai_bien_so(text_kl, conf_kl, nguong_hop_le=0.55 if la_res_thap else 0.60, mau_bien=mau_bien)
                            if tt_kl == "VALID" and (trang_thai != "VALID" or conf_kl > ocr_conf):
                                raw_text, text_chuan, ocr_conf, trang_thai = raw_kl, text_kl, conf_kl, tt_kl
                                anh_luu_hud = crop_khu_loa

                    hs = self.ho_so_xe[ma_id]
                    if cham_ria and (trang_thai != "VALID" or float(ocr_conf) < 0.85):
                        hs["ly_do_loc_bien"]["Biển chạm sát mép khung hình"] = hs["ly_do_loc_bien"].get("Biển chạm sát mép khung hình", 0) + 1
                        continue
                    if det_thap and (trang_thai != "VALID" or float(ocr_conf) < 0.85):
                        hs["ly_do_loc_bien"]["Độ tin cậy Det biển thấp"] = hs["ly_do_loc_bien"].get("Độ tin cậy Det biển thấp", 0) + 1
                        continue

                    if not hs["bien_chot"]:
                        diem_ut = _diem_uu_tien_ung_vien_loi(raw_text, trang_thai, float(ocr_conf))
                        if diem_ut >= hs["diem_tho_max"]:
                            hs["diem_tho_max"] = diem_ut
                            hs["ocr_tho_tot_nhat"] = (text_chuan or raw_text, float(ocr_conf), trang_thai)
                            hs["crop_bien_loi"] = anh_luu_hud
                            hs["_khung_loi_np"] = _lay_khung_hien()
                            hs["anh_canh_loi_bytes"] = b""
                            hs["hop_bien_anh_loi"] = bbox_hien
                            xe_hien_id = next((x for x in ds_xe_frame if x["id"] == ma_id), None)
                            if xe_hien_id is not None:
                                hs["hop_xe_anh_loi"] = xe_hien_id["box_hien"]

                    if ocr_conf < nguong_ocr_min or trang_thai != "VALID" or ma_id in da_bau_chon_frame:
                        continue

                    # Chấm điểm trên ảnh gốc để ưu tiên giữ frame tự nhiên không chói; nén JPEG khung toàn cảnh để chạy video 30 phút cực nhẹ RAM
                    diem_quang_hoc, con_choi = _cham_diem_quang_hoc_crop(crop_bien, ocr_conf)

                    phieu = {
                        "text": text_chuan,
                        "conf": float(ocr_conf),
                        "tam": tam_norm_b,
                        "buoc": self.buoc_hien_tai,
                        "diem_qh": diem_quang_hoc,
                        "con_choi": con_choi,
                        "anh": anh_luu_hud,
                        "lay_bytes": _lay_bytes_frame_nay,
                        "du_lieu_db": {
                            "plate_raw": raw_text,
                            "plate_normalized": text_chuan,
                            "plate_color": dinh_dang_nhan_mau_bien(hieu_chinh_mau_theo_dinh_dang(mau_bien, text_chuan)),
                            "format_status": trang_thai,
                            "det_confidence": round(det_conf_b, 4),
                            "ocr_confidence": round(float(ocr_conf), 4),
                            "det_latency_ms": round(t_xe_ms + det_moi_xe_ms, 2),
                            "ocr_latency_ms": round(ocr_moi_bien_ms, 2),
                            "total_latency_ms": round(t_xe_ms + det_moi_xe_ms + ocr_moi_bien_ms, 2),
                            "model_version": model_version,
                            "plate_bbox": bbox_hien,
                        },
                    }

                    # Tách hồ sơ: ID đã mạnh mà đọc ra chuỗi khác hẳn => có thể ByteTrack đã chuyển ID sang xe sau.
                    # Lần 1: giữ phiếu chờ (không cộng điểm) và quét lại ngay. Lần 2 trong SO_BUOC_CHO_TACH_HO_SO bước: tách hồ sơ.
                    # Chuỗi mạnh cũ được đọc lại xen giữa => hủy chờ (biển xe bên cạnh, biển phụ, số sơn trên thùng xe).
                    sach_moi = _chuoi_chu_so_sach(text_chuan)
                    chuoi_manh = _chuoi_manh_cua_vet(hs)
                    cho = hs.get("cho_tach")
                    if cho is not None:
                        if chuoi_manh and _tuong_dong_bien_so(sach_moi, chuoi_manh):
                            del hs["cho_tach"]
                            self.so_lan_huy_cho_tach += 1
                            cho = None
                        elif self.buoc_hien_tai - cho["buoc"] > SO_BUOC_CHO_TACH_HO_SO:
                            del hs["cho_tach"]
                            cho = None
                    la_chuoi_la = (
                        bool(chuoi_manh)
                        and float(ocr_conf) >= GOP_VET_CONF_TACH
                        and _so_ky_tu_lech(sach_moi, chuoi_manh) >= GOP_VET_LECH_KHAC_XE
                    )
                    if la_chuoi_la:
                        if cho is not None and _tuong_dong_bien_so(sach_moi, cho["sach"]):
                            del hs["cho_tach"]
                            hs_moi = self._tach_ho_so(hs)
                            for p in (*cho["phieu"], phieu):
                                self._bo_phieu(hs_moi, p, nguong_diem_chot)
                            da_bau_chon_frame.add(ma_id)
                        else:
                            bytes_luc_doc = _lay_bytes_khung()  # khung hiện tại sẽ đổi ở bước sau => chốt ảnh ngay
                            phieu["lay_bytes"] = lambda b=bytes_luc_doc: b
                            hs["cho_tach"] = {"sach": sach_moi, "buoc": self.buoc_hien_tai, "phieu": [phieu]}
                        continue

                    da_bau_chon_frame.add(ma_id)
                    self._bo_phieu(hs, phieu, nguong_diem_chot)
        else:
            t_bien_ms = 0.0

        # 4. Kết xuất giao diện HUD (copy khung để không vẽ đè lên bản sạch lưu bằng chứng)
        anh_hien = self._ve_giao_dien_hud(_lay_khung_hien().copy(), ds_xe_frame) if ve_hud else None
        tong_ms = t_xe_ms + t_bien_ms + t_ocr_ms
        so_xe_co_bien = len({v["bien_chot"] for v in self.ho_so_xe.values() if v["bien_chot"]})

        return {
            "anh_ve": anh_hien,
            "xe_ms": round(t_xe_ms, 1),
            "bien_ocr_ms": round(t_bien_ms + t_ocr_ms, 1),
            "tong_ms": round(tong_ms, 1),
            "so_xe_khung_hinh": len(ds_xe_frame),
            "tong_xe_da_chot_bien": so_xe_co_bien,
            "dung_hinh": False,
            "trang_thai_anh_sang": trang_thai_anh_sang,
        }

    def xu_ly_lo_khung_hud(
        self,
        ds_khung_bgr: list[np.ndarray],
        mo_hinh_xe: YOLO,
        mo_hinh_bien: YOLO,
        bo_svtr_onnx: tuple,
        thiet_bi: str,
        ds_ma_lop_xe: list[int],
        nguong_conf_xe: float = 0.35,
        nguong_conf_bien: float = 0.25,
        bat_chuan_hoa: bool = True,
        model_version: str = PHIEN_BAN_MO_HINH,
        giay_moi_buoc: float | None = None,
        chi_so_frame_cuoi: int | None = None,
        buoc_frame: int = 1,
        bo_theo_doi=None,
        imgsz_xe: int = 640,
    ) -> dict:
        """Hướng 1 (chạy ngầm Video): Gom lô Batch GPU cho YOLO xe & YOLO biển, chạy ByteTrack tuần tự trên CPU."""
        so_khung = len(ds_khung_bgr)
        if so_khung == 0:
            return {"so_buoc": 0, "xe_ms": 0.0, "bien_ocr_ms": 0.0, "tong_ms": 0.0, "tong_xe_da_chot_bien": 0}

        tracker = bo_theo_doi if bo_theo_doi is not None else self._bo_tracker_batch
        if tracker is None:
            tracker = self._bo_tracker_batch = tao_bo_theo_doi_bytetrack()

        dung_fp16 = thiet_bi != "cpu"
        giay_buoc = giay_moi_buoc or (2.0 / 15.0)
        bf_an_toan = max(1, int(buoc_frame or 1))

        # A. Chuẩn bị khung 1280px cho cả lô để chạy Batch GPU YOLO phương tiện
        ds_meta_lo: list[dict] = []
        for idx_k, khung_goc_bgr in enumerate(ds_khung_bgr):
            h_goc, w_goc = khung_goc_bgr.shape[:2]
            ty_le_hien = self.chieu_rong_hien / float(max(1, w_goc))
            h_hien = int(h_goc * ty_le_hien)
            noi_suy_khung = cv2.INTER_CUBIC if w_goc < self.chieu_rong_hien else cv2.INTER_LINEAR
            khung_track = (
                cv2.resize(khung_goc_bgr, (self.chieu_rong_hien, h_hien), interpolation=noi_suy_khung)
                if w_goc != self.chieu_rong_hien
                else khung_goc_bgr.copy()
            )
            chi_so_f = (
                chi_so_frame_cuoi - (so_khung - 1 - idx_k) * bf_an_toan
                if chi_so_frame_cuoi is not None
                else None
            )
            ds_meta_lo.append({
                "khung_goc": khung_goc_bgr,
                "khung_track": khung_track,
                "h_goc": h_goc,
                "w_goc": w_goc,
                "ty_le_hien": ty_le_hien,
                "h_hien": h_hien,
                "chi_so_frame": chi_so_f,
                "bytes_cache": [None],
            })

        # B. Batch GPU 1 lần cho YOLO phát hiện phương tiện
        h_dau = ds_meta_lo[0]["h_goc"]
        conf_xe_thuc = min(float(nguong_conf_xe), 0.22) if h_dau <= 360 else float(nguong_conf_xe)
        t0 = time.perf_counter()
        ds_kq_xe = mo_hinh_xe.predict(
            source=[m["khung_track"] for m in ds_meta_lo],
            imgsz=int(imgsz_xe),
            conf=conf_xe_thuc,
            iou=0.5,
            classes=ds_ma_lop_xe,
            half=dung_fp16,
            batch=so_khung,
            device=thiet_bi,
            verbose=False,
        )
        t_xe_ms = (time.perf_counter() - t0) * 1000.0

        # C. Chạy ByteTrack tuần tự trên CPU theo đúng thứ tự frame & lọc xe cần quét biển
        thoi_diem_hien_tai = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        ds_can_bien_lo: list[tuple[dict, list[dict], list[dict]]] = []

        def _lay_bytes_cho_meta(meta: dict) -> bytes:
            if meta["bytes_cache"][0] is None:
                ok_jpg, buf_jpg = cv2.imencode(".jpg", meta["khung_track"], [int(cv2.IMWRITE_JPEG_QUALITY), 85])
                meta["bytes_cache"][0] = buf_jpg.tobytes() if ok_jpg else b""
            return meta["bytes_cache"][0]

        for m, kq_xe in zip(ds_meta_lo, ds_kq_xe):
            self.buoc_hien_tai += 1
            buoc_nay = self.buoc_hien_tai
            m["buoc"] = buoc_nay
            khung_goc_bgr = m["khung_goc"]
            khung_track = m["khung_track"]
            h_goc, w_goc = m["h_goc"], m["w_goc"]
            ty_le_hien, h_hien = m["ty_le_hien"], m["h_hien"]
            ty_le_nguoc_track = 1.0 / ty_le_hien
            chi_so_frame = m["chi_so_frame"]

            if self._kiem_tra_dung_hinh(khung_goc_bgr, mo_hinh_xe, giay_buoc, bo_theo_doi=tracker):
                self.so_buoc_bo_qua_dung_hinh += 1
                continue

            self.anh_sang.cap_nhat(self._chu_ky_truoc, khung_track, giay_buoc)
            hop_xe = kq_xe.boxes
            if hop_xe is not None and len(hop_xe) > 0:
                tracker.update(hop_xe.cpu().numpy(), khung_track)
                ds_hop_xe = [
                    (vet.xyxy, vet.score, int(vet.cls), vet.track_id)
                    for vet in tracker.tracked_stracks
                    if vet.frame_id == tracker.frame_id
                ]
            else:
                ds_hop_xe = []

            ds_xe_frame: list[dict] = []
            for box, conf_xe, ma_lop, ma_id in ds_hop_xe:
                xh1, yh1, xh2, yh2 = [float(v) for v in box]
                if (xh2 - xh1) < 18 or (yh2 - yh1) < 18:
                    continue
                x1, y1 = int(xh1 * ty_le_nguoc_track), int(yh1 * ty_le_nguoc_track)
                x2, y2 = int(xh2 * ty_le_nguoc_track), int(yh2 * ty_le_nguoc_track)
                ten_loai = LOP_PHUONG_TIEN_COCO.get(int(ma_lop), "Xe")
                ma_track = int(ma_id)
                ma_id_hs = self.anh_xa_id.get(ma_track, ma_track)
                hs = self.ho_so_xe.get(ma_id_hs)
                if hs is None:
                    hs = self.ho_so_xe[ma_id_hs] = self._tao_ho_so(ma_id_hs, ma_track, ten_loai, f"#{ma_track}")
                    hs["buoc_dau"] = buoc_nay
                hs["diem_loai_xe"][ten_loai] = hs["diem_loai_xe"].get(ten_loai, 0.0) + float(conf_xe)
                hs["loai_xe"] = max(hs["diem_loai_xe"], key=hs["diem_loai_xe"].get)
                hs["buoc_thay_cuoi"] = buoc_nay
                hs["so_buoc_thay"] += 1
                if chi_so_frame is not None:
                    if hs.get("frame_dau") is None:
                        hs["frame_dau"] = int(chi_so_frame)
                    hs["frame_cuoi"] = int(chi_so_frame)
                if not hs["anh_lan_dau_bytes"]:
                    bytes_dau = _lay_bytes_cho_meta(m)
                    if bytes_dau:
                        hs["anh_lan_dau_bytes"] = bytes_dau
                        hs["thoi_gian_thuc_dau"] = thoi_diem_hien_tai
                hs["_khung_cuoi_np"] = khung_track
                hs["anh_lan_cuoi_bytes"] = b""
                hs["thoi_gian_thuc_cuoi"] = thoi_diem_hien_tai
                box_hien = (int(xh1), int(yh1), int(xh2), int(yh2))
                tam_norm_xe = (((xh1 + xh2) * 0.5) / max(1.0, float(self.chieu_rong_hien)), ((yh1 + yh2) * 0.5) / max(1.0, float(h_hien)))
                if hs["so_buoc_thay"] == 1:
                    hs["tam_dau_norm"] = tam_norm_xe
                hs["tam_cuoi_norm"] = tam_norm_xe
                dt_hien = max(1, (box_hien[2] - box_hien[0]) * (box_hien[3] - box_hien[1]))
                chua_co_anh_loi = not hs["anh_canh_loi_bytes"] and hs.get("_khung_loi_np") is None
                if not hs["bien_chot"] and (chua_co_anh_loi or dt_hien > hs["dt_hien_max"] * 1.15):
                    hs["dt_hien_max"] = max(hs["dt_hien_max"], dt_hien)
                    hs["_khung_loi_np"] = khung_track
                    hs["anh_canh_loi_bytes"] = b""
                    hs["hop_xe_anh_loi"] = box_hien
                else:
                    hs["dt_hien_max"] = max(hs["dt_hien_max"], dt_hien)
                self.quy_dao.setdefault(int(ma_id_hs), deque(maxlen=36)).append(((box_hien[0] + box_hien[2]) // 2, box_hien[3]))
                ds_xe_frame.append({
                    "id": int(ma_id_hs),
                    "loai_xe": hs["loai_xe"],
                    "conf_xe": float(conf_xe),
                    "box_hien": box_hien,
                    "box_goc": (max(0, x1), max(0, y1), min(w_goc, x2), min(h_goc, y2)),
                })

            self._ds_xe_frame_cuoi = ds_xe_frame
            ds_xe_can_quet: list[dict] = []
            for xe in ds_xe_frame:
                hs = self.ho_so_xe[xe["id"]]
                tong_diem_chot = hs["diem_bau_chon"].get(hs["bien_chot"], 0.0)
                anh_hien_tai_con_choi = (
                    hs["anh_theo_bien"].get(hs["bien_chot"])[3]
                    if hs["bien_chot"] in hs["anh_theo_bien"]
                    else True
                )
                chu_ky_nghi = 2 if anh_hien_tai_con_choi else 6
                dang_quet_lai_sau_dung = buoc_nay <= self._quet_lai_den_buoc
                dang_cho_tach = buoc_nay - hs.get("cho_tach", {}).get("buoc", -10**9) <= SO_BUOC_CHO_TACH_HO_SO
                if (
                    tong_diem_chot >= 2.7
                    and not dang_quet_lai_sau_dung
                    and not dang_cho_tach
                    and (buoc_nay - hs["lan_quet_cuoi"]) < chu_ky_nghi
                ):
                    continue
                hs["lan_quet_cuoi"] = buoc_nay
                ds_xe_can_quet.append(xe)

            if ds_xe_can_quet:
                ds_can_bien_lo.append((m, ds_xe_frame, ds_xe_can_quet))

        # D. Batch GPU 1 lần cho YOLO phát hiện biển số trên các frame có xe cần quét
        t1 = time.perf_counter()
        t_bien_ms = 0.0
        t_ocr_ms = 0.0
        if ds_can_bien_lo:
            la_res_thap = h_dau <= 480
            conf_bien_predict = min(float(nguong_conf_bien), 0.18) if h_dau <= 360 else float(nguong_conf_bien)
            ds_kq_bien = mo_hinh_bien.predict(
                source=[muc[0]["khung_goc"] for muc in ds_can_bien_lo],
                imgsz=640,
                conf=conf_bien_predict,
                iou=0.5,
                half=dung_fp16,
                batch=len(ds_can_bien_lo),
                device=thiet_bi,
                verbose=False,
            )
            t_bien_ms = (time.perf_counter() - t1) * 1000.0

            ds_crop_bien_lo: list[np.ndarray] = []
            ds_lien_ket_lo: list[tuple[dict, list[dict], int, np.ndarray, float, list[int], tuple[float, float], bool, bool]] = []

            for (m, ds_xe_frame, ds_xe_can_quet), kq_toan_khung in zip(ds_can_bien_lo, ds_kq_bien):
                khung_goc_bgr = m["khung_goc"]
                h_goc, w_goc, ty_le_hien = m["h_goc"], m["w_goc"], m["ty_le_hien"]
                he_so_res = min(1.0, h_goc / 1080.0)
                le_ria = max(1, int(6 * he_so_res))
                rong_bien_min = max(9, int(34 * he_so_res))
                cao_bien_min = max(4, int(14 * he_so_res))
                nguong_dc_min = conf_bien_predict if (h_goc <= 480) else max(float(nguong_conf_bien), 0.30)

                if kq_toan_khung.boxes is not None and len(kq_toan_khung.boxes) > 0:
                    boxes_tk = kq_toan_khung.boxes.xyxy.cpu().numpy()
                    confs_tk = kq_toan_khung.boxes.conf.cpu().numpy()
                else:
                    boxes_tk = np.empty((0, 4), dtype=np.float32)
                    confs_tk = np.empty((0,), dtype=np.float32)

                for xe in ds_xe_can_quet:
                    hs_xe = self.ho_so_xe[xe["id"]]
                    hs_xe["so_lan_quet_bien"] += 1
                    if len(boxes_tk) == 0:
                        continue
                    xg1, yg1, xg2, yg2 = xe["box_goc"]
                    dt_xe_nay = max(1, (xg2 - xg1) * (yg2 - yg1))
                    cac_hop = [
                        (bb, dc)
                        for bb, dc in zip(boxes_tk, confs_tk)
                        if xg1 <= ((bb[0] + bb[2]) * 0.5) <= xg2 and yg1 <= ((bb[1] + bb[3]) * 0.5) <= yg2
                    ]
                    if not cac_hop:
                        continue
                    rong_xe_goc = max(1.0, float(xg2 - xg1))
                    ung_vien = sorted(
                        cac_hop,
                        key=lambda cap_b: float(cap_b[1]) * (1.0 - 0.30 * abs((((cap_b[0][0] + cap_b[0][2]) * 0.5 - xg1) / rong_xe_goc) - 0.5)),
                        reverse=True,
                    )
                    so_hop_xe_nay = 0
                    for bb, dc in ung_vien:
                        dc_f = float(dc)
                        hs_xe["det_bien_max"] = max(hs_xe["det_bien_max"], dc_f)
                        gx1, gy1, gx2, gy2 = [int(v) for v in bb]
                        det_thap = dc_f < nguong_dc_min
                        if dc_f < conf_bien_predict:
                            if not hs_xe["bien_chot"] and hs_xe["crop_bien_loi"] is None:
                                cb_thu = khung_goc_bgr[max(0, gy1) : min(h_goc, gy2), max(0, gx1) : min(w_goc, gx2)].copy()
                                if cb_thu.size > 0:
                                    hs_xe["crop_bien_loi"] = cb_thu
                            hs_xe["ly_do_loc_bien"]["Độ tin cậy Det biển thấp"] = hs_xe["ly_do_loc_bien"].get("Độ tin cậy Det biển thấp", 0) + 1
                            continue
                        cham_ria = (gx1 <= le_ria or gy1 <= le_ria or gx2 >= w_goc - le_ria or gy2 >= h_goc - le_ria)
                        if (gx2 - gx1) < rong_bien_min or (gy2 - gy1) < cao_bien_min:
                            hs_xe["ly_do_loc_bien"]["Kích thước biển quá nhỏ (xe ở xa)"] = hs_xe["ly_do_loc_bien"].get("Kích thước biển quá nhỏ (xe ở xa)", 0) + 1
                            continue
                        tam_bx_goc = (gx1 + gx2) * 0.5
                        tam_by_goc = (gy1 + gy2) * 0.5
                        if xe["loai_xe"] != "Xe máy":
                            le_ngang = (xg2 - xg1) * 0.08
                            if tam_bx_goc < xg1 + le_ngang or tam_bx_goc > xg2 - le_ngang:
                                hs_xe["ly_do_loc_bien"]["Vị trí biển lệch rìa ngang thân xe"] = hs_xe["ly_do_loc_bien"].get("Vị trí biển lệch rìa ngang thân xe", 0) + 1
                                continue
                        bi_che = False
                        for xe_khac in ds_xe_frame:
                            if xe_khac["id"] == xe["id"]:
                                continue
                            kx1, ky1, kx2, ky2 = xe_khac["box_goc"]
                            if max(1, (kx2 - kx1) * (ky2 - ky1)) < dt_xe_nay * 0.85 and kx1 <= tam_bx_goc <= kx2 and ky1 <= tam_by_goc <= ky2:
                                bi_che = True
                                break
                        if bi_che:
                            hs_xe["ly_do_loc_bien"]["Bị xe khác che khuất trước biển"] = hs_xe["ly_do_loc_bien"].get("Bị xe khác che khuất trước biển", 0) + 1
                            continue
                        px = max(1, int((gx2 - gx1) * TY_LE_PADDING_CROP))
                        py = max(1, int((gy2 - gy1) * TY_LE_PADDING_CROP))
                        crop_bien = khung_goc_bgr[max(0, gy1 - py) : min(h_goc, gy2 + py), max(0, gx1 - px) : min(w_goc, gx2 + px)].copy()
                        if crop_bien.size == 0:
                            continue
                        if crop_bien.shape[1] < 64:
                            he_phong_b = 64.0 / float(max(1, crop_bien.shape[1]))
                            crop_bien = cv2.resize(crop_bien, (64, max(16, int(crop_bien.shape[0] * he_phong_b))), interpolation=cv2.INTER_CUBIC)
                        bbox_hien = [int(gx1 * ty_le_hien), int(gy1 * ty_le_hien), int(gx2 * ty_le_hien), int(gy2 * ty_le_hien)]
                        tam_norm_b = (float(tam_bx_goc) / max(1.0, float(w_goc)), float(tam_by_goc) / max(1.0, float(h_goc)))
                        ds_crop_bien_lo.append(crop_bien)
                        ds_lien_ket_lo.append((m, ds_xe_frame, xe["id"], crop_bien, dc_f, bbox_hien, tam_norm_b, cham_ria, det_thap))
                        so_hop_xe_nay += 1
                        if so_hop_xe_nay >= 2:
                            break

            # E. Batch OCR + hậu xử lý tuần tự theo đúng thứ tự frame
            if ds_crop_bien_lo:
                t2 = time.perf_counter()
                kq_ocr_lo = doc_lo_ky_tu_svtr26(ds_crop_bien_lo, bo_svtr_onnx[0], bo_svtr_onnx[1])
                t_ocr_ms = (time.perf_counter() - t2) * 1000.0
                det_moi_bien_ms = t_bien_ms / max(1, len(ds_crop_bien_lo))
                ocr_moi_bien_ms = t_ocr_ms / max(1, len(ds_crop_bien_lo))
                da_bau_chon_theo_buoc: dict[int, set[int]] = {}

                for (m, ds_xe_frame, ma_id, crop_bien, det_conf_b, bbox_hien, tam_norm_b, cham_ria, det_thap), (raw_text, ocr_conf) in zip(ds_lien_ket_lo, kq_ocr_lo):
                    buoc_nay = m["buoc"]
                    h_goc, ty_le_hien = m["h_goc"], m["ty_le_hien"]
                    la_res_f = h_goc <= 480
                    nguong_ocr_min = 0.62 if la_res_f else 0.72
                    nguong_diem_chot = 1.05 if la_res_f else 1.20
                    don_sac_khung = la_anh_don_sac(m["khung_track"])

                    bbox_goc_b = (
                        int(bbox_hien[0] / ty_le_hien),
                        int(bbox_hien[1] / ty_le_hien),
                        int(bbox_hien[2] / ty_le_hien),
                        int(bbox_hien[3] / ty_le_hien),
                    )
                    mau_bien = nhan_dien_mau_bien_so(
                        crop_bien,
                        anh_don_sac=don_sac_khung,
                        anh_toan_canh=m["khung_goc"],
                        hop_bien=bbox_goc_b,
                    )
                    text_chuan = chuan_hoa_bien_so_vn(raw_text, mau_bien) if bat_chuan_hoa else raw_text
                    trang_thai = danh_gia_trang_thai_bien_so(text_chuan, ocr_conf, nguong_hop_le=0.55 if la_res_f else 0.60, mau_bien=mau_bien)
                    anh_luu_hud = crop_bien

                    if trang_thai != "VALID" or ocr_conf < 0.82:
                        crop_khu_loa, da_khu_loa = cai_thien_anh_crop_ocr(crop_bien)
                        if da_khu_loa:
                            raw_kl, conf_kl = doc_ky_tu_bang_svtr26(crop_khu_loa, bo_svtr_onnx[0], bo_svtr_onnx[1])
                            text_kl = chuan_hoa_bien_so_vn(raw_kl, mau_bien) if bat_chuan_hoa else raw_kl
                            tt_kl = danh_gia_trang_thai_bien_so(text_kl, conf_kl, nguong_hop_le=0.55 if la_res_f else 0.60, mau_bien=mau_bien)
                            if tt_kl == "VALID" and (trang_thai != "VALID" or conf_kl > ocr_conf):
                                raw_text, text_chuan, ocr_conf, trang_thai = raw_kl, text_kl, conf_kl, tt_kl
                                anh_luu_hud = crop_khu_loa

                    hs = self.ho_so_xe[ma_id]
                    if cham_ria and (trang_thai != "VALID" or float(ocr_conf) < 0.85):
                        hs["ly_do_loc_bien"]["Biển chạm sát mép khung hình"] = hs["ly_do_loc_bien"].get("Biển chạm sát mép khung hình", 0) + 1
                        continue
                    if det_thap and (trang_thai != "VALID" or float(ocr_conf) < 0.85):
                        hs["ly_do_loc_bien"]["Độ tin cậy Det biển thấp"] = hs["ly_do_loc_bien"].get("Độ tin cậy Det biển thấp", 0) + 1
                        continue

                    if not hs["bien_chot"]:
                        diem_ut = _diem_uu_tien_ung_vien_loi(raw_text, trang_thai, float(ocr_conf))
                        if diem_ut >= hs["diem_tho_max"]:
                            hs["diem_tho_max"] = diem_ut
                            hs["ocr_tho_tot_nhat"] = (text_chuan or raw_text, float(ocr_conf), trang_thai)
                            hs["crop_bien_loi"] = anh_luu_hud
                            hs["_khung_loi_np"] = m["khung_track"]
                            hs["anh_canh_loi_bytes"] = b""
                            hs["hop_bien_anh_loi"] = bbox_hien
                            xe_hien_id = next((x for x in ds_xe_frame if x["id"] == ma_id), None)
                            if xe_hien_id is not None:
                                hs["hop_xe_anh_loi"] = xe_hien_id["box_hien"]

                    da_bau_chon_buoc = da_bau_chon_theo_buoc.setdefault(buoc_nay, set())
                    if ocr_conf < nguong_ocr_min or trang_thai != "VALID" or ma_id in da_bau_chon_buoc:
                        continue

                    diem_quang_hoc, con_choi = _cham_diem_quang_hoc_crop(crop_bien, ocr_conf)
                    phieu = {
                        "text": text_chuan,
                        "conf": float(ocr_conf),
                        "tam": tam_norm_b,
                        "buoc": buoc_nay,
                        "diem_qh": diem_quang_hoc,
                        "con_choi": con_choi,
                        "anh": anh_luu_hud,
                        "lay_bytes": lambda meta=m: _lay_bytes_cho_meta(meta),
                        "du_lieu_db": {
                            "plate_raw": raw_text,
                            "plate_normalized": text_chuan,
                            "plate_color": dinh_dang_nhan_mau_bien(hieu_chinh_mau_theo_dinh_dang(mau_bien, text_chuan)),
                            "format_status": trang_thai,
                            "det_confidence": round(det_conf_b, 4),
                            "ocr_confidence": round(float(ocr_conf), 4),
                            "det_latency_ms": round((t_xe_ms / so_khung) + det_moi_bien_ms, 2),
                            "ocr_latency_ms": round(ocr_moi_bien_ms, 2),
                            "total_latency_ms": round((t_xe_ms / so_khung) + det_moi_bien_ms + ocr_moi_bien_ms, 2),
                            "model_version": model_version,
                            "plate_bbox": bbox_hien,
                        },
                    }

                    sach_moi = _chuoi_chu_so_sach(text_chuan)
                    chuoi_manh = _chuoi_manh_cua_vet(hs)
                    cho = hs.get("cho_tach")
                    if cho is not None:
                        if chuoi_manh and _tuong_dong_bien_so(sach_moi, chuoi_manh):
                            del hs["cho_tach"]
                            self.so_lan_huy_cho_tach += 1
                            cho = None
                        elif buoc_nay - cho["buoc"] > SO_BUOC_CHO_TACH_HO_SO:
                            del hs["cho_tach"]
                            cho = None
                    la_chuoi_la = (
                        bool(chuoi_manh)
                        and float(ocr_conf) >= GOP_VET_CONF_TACH
                        and _so_ky_tu_lech(sach_moi, chuoi_manh) >= GOP_VET_LECH_KHAC_XE
                    )
                    if la_chuoi_la:
                        if cho is not None and _tuong_dong_bien_so(sach_moi, cho["sach"]):
                            del hs["cho_tach"]
                            hs_moi = self._tach_ho_so(hs)
                            for p in (*cho["phieu"], phieu):
                                self._bo_phieu(hs_moi, p, nguong_diem_chot)
                            da_bau_chon_buoc.add(ma_id)
                        else:
                            bytes_luc_doc = _lay_bytes_cho_meta(m)
                            phieu["lay_bytes"] = lambda b=bytes_luc_doc: b
                            hs["cho_tach"] = {"sach": sach_moi, "buoc": buoc_nay, "phieu": [phieu]}
                        continue

                    da_bau_chon_buoc.add(ma_id)
                    self._bo_phieu(hs, phieu, nguong_diem_chot)

        tong_ms = t_xe_ms + t_bien_ms + t_ocr_ms
        so_xe_co_bien = len({v["bien_chot"] for v in self.ho_so_xe.values() if v["bien_chot"]})
        return {
            "so_buoc": so_khung,
            "xe_ms": round(t_xe_ms, 1),
            "bien_ocr_ms": round(t_bien_ms + t_ocr_ms, 1),
            "tong_ms": round(tong_ms, 1),
            "tong_xe_da_chot_bien": so_xe_co_bien,
        }

    def _dong_goi_muc_chot(self, hs: dict, buoc_frame: int = 1, fps: float = 30.0) -> dict | None:
        """Đóng gói thông tin 1 xe đã chốt biển kèm ảnh lần đầu, ảnh lần cuối và mốc thời gian."""
        bien = hs["bien_chot"]
        if not bien or bien not in hs["anh_theo_bien"]:
            return None
        diem_qh, ocr_max, crop_luu, _, bytes_khung_sach, du_lieu_db = hs["anh_theo_bien"][bien]
        so_lan = hs.get("so_lan_theo_bien", {}).get(bien) or max(1, int(round(hs["diem_bau_chon"][bien] / max(0.01, ocr_max))))
        fps_an_toan = max(1.0, float(fps or 30.0))
        bf = max(1, int(buoc_frame or 1))
        if hs.get("frame_dau") is not None and hs.get("frame_cuoi") is not None:
            first_sec = round(hs["frame_dau"] / fps_an_toan, 2)
            last_sec = round(hs["frame_cuoi"] / fps_an_toan, 2)
            thoi_gian_hien = _dinh_dang_khoang_giay(hs["frame_dau"], hs["frame_cuoi"], 1, fps_an_toan)
        else:
            first_sec = round((hs["buoc_dau"] * bf) / fps_an_toan, 2)
            last_sec = round((hs["buoc_thay_cuoi"] * bf) / fps_an_toan, 2)
            thoi_gian_hien = _dinh_dang_khoang_giay(hs["buoc_dau"], hs["buoc_thay_cuoi"], bf, fps_an_toan)
        anh_cuoi_bytes = hs.get("anh_lan_cuoi_bytes") or b""
        if not anh_cuoi_bytes and hs.get("_khung_cuoi_np") is not None:
            ok_c, buf_c = cv2.imencode(".jpg", hs["_khung_cuoi_np"], [int(cv2.IMWRITE_JPEG_QUALITY), 85])
            if ok_c:
                anh_cuoi_bytes = buf_c.tobytes()
                hs["anh_lan_cuoi_bytes"] = anh_cuoi_bytes
            hs["_khung_cuoi_np"] = None
        return {
            "ma_id": hs["id_track"],
            "nhan_id": hs["nhan"],
            "loai_xe": hs["loai_xe"],
            "bien_so": bien,
            "mau_bien": du_lieu_db.get("plate_color", "—"),
            "ocr_phan_tram": round(ocr_max * 100.0, 1),
            "so_lan_xac_nhan": so_lan,
            "diem_quang_hoc": diem_qh,
            "du_lieu_db": du_lieu_db,
            "anh_goc_bytes": bytes_khung_sach,
            "anh_dau_bytes": hs.get("anh_dau_theo_bien", {}).get(bien) or hs.get("anh_lan_dau_bytes") or bytes_khung_sach,
            "anh_cuoi_bytes": anh_cuoi_bytes or bytes_khung_sach,
            "first_seen_sec": first_sec,
            "last_seen_sec": last_sec,
            "thoi_gian_hien": thoi_gian_hien,
            "thoi_gian_thuc_dau": hs.get("thoi_gian_thuc_dau"),
            "thoi_gian_thuc_cuoi": hs.get("thoi_gian_thuc_cuoi"),
            "anh_crop": crop_luu,
        }

    @staticmethod
    def _chot_vot_cuoi_track(hs: dict) -> None:
        """Chốt vớt cuối track khi xe rời khung nếu có ứng viên VALID đạt OCR >= 92% và điểm >= 0.85."""
        if hs["bien_chot"] or not hs["diem_bau_chon"]:
            return
        bien_uv, diem_uv = max(hs["diem_bau_chon"].items(), key=lambda cap: cap[1])
        anh_uv = hs["anh_theo_bien"].get(bien_uv)
        if anh_uv is not None and diem_uv >= 0.85 and float(anh_uv[1]) >= 0.92:
            hs["bien_chot"] = bien_uv
            hs["ocr_tot_nhat"] = float(anh_uv[1])

    def lay_danh_sach_chot_duy_nhat(self, buoc_frame: int = 1, fps: float = 30.0) -> list[dict]:
        """Trả về danh sách các xe đã chốt biển số (mỗi biển số duy nhất 1 dòng tốt nhất) kèm ảnh đầu/cuối & mốc thời gian."""
        theo_bien: dict[str, dict] = {}
        for hs in self.ho_so_xe.values():
            self._chot_vot_cuoi_track(hs)
            muc = self._dong_goi_muc_chot(hs, buoc_frame=buoc_frame, fps=fps)
            if muc is None:
                continue
            bien = muc["bien_so"]
            if bien not in theo_bien or muc["diem_quang_hoc"] > theo_bien[bien]["diem_quang_hoc"]:
                theo_bien[bien] = muc
        return sorted(theo_bien.values(), key=lambda x: x["ma_id"])

    def thu_hoach_xe_roi_khung(
        self,
        nguong_buoc_vang: int = 15,
        buoc_frame: int = 1,
        fps: float = 30.0,
        cho_phep_tat_ca: bool = False,
    ) -> list[dict]:
        """Dùng cho luồng Stream RTSP: chốt và trả về các xe đã rời khỏi khung hình quá `nguong_buoc_vang` bước để lưu dần vào DB và giải phóng RAM."""
        ds_thu_hoach: list[dict] = []
        ds_id_xoa: list[int] = []

        for ma_id, hs in self.ho_so_xe.items():
            buoc_vang = self.buoc_hien_tai - hs["buoc_thay_cuoi"]
            if not cho_phep_tat_ca and buoc_vang < nguong_buoc_vang:
                continue
            self._chot_vot_cuoi_track(hs)
            if hs["bien_chot"] and not hs.get("da_luu_stream"):
                muc = self._dong_goi_muc_chot(hs, buoc_frame=buoc_frame, fps=fps)
                if muc is not None:
                    hs["da_luu_stream"] = True
                    ds_thu_hoach.append(muc)
            ds_id_xoa.append(ma_id)

        for ma_id in ds_id_xoa:
            self.ho_so_xe.pop(ma_id, None)
            self.quy_dao.pop(ma_id, None)
        return ds_thu_hoach

    def lay_danh_sach_xe_chua_nhan_dien(self, buoc_frame: int = 1, fps: float = 30.0) -> list[dict]:
        """Cách A: Trả về danh sách các phương tiện (#ID) đi qua vùng camera nhưng không chốt được biển số kèm tầng lỗi & ảnh."""
        ds_da_chot = [v for v in self.ho_so_xe.values() if v["bien_chot"]]
        tap_sach_da_chot = {_chuoi_chu_so_sach(v["bien_chot"]) for v in ds_da_chot}
        ket_qua_loi: list[dict] = []

        for hs in sorted(self.ho_so_xe.values(), key=lambda x: (x["id_track"], x["buoc_dau"])):
            if hs["bien_chot"]:
                continue
            if hs["so_buoc_thay"] < 4 or hs["dt_hien_max"] < 3200:
                continue

            # Kiểm tra tránh báo trùng mảnh vỡ quỹ đạo (ID-switch) của 1 xe đã chốt biển thành công
            ung_vien_bau = max(hs["diem_bau_chon"], key=hs["diem_bau_chon"].get) if hs["diem_bau_chon"] else ""
            tho_txt, tho_conf, tho_tt = hs["ocr_tho_tot_nhat"]
            sach_ung_vien = _chuoi_chu_so_sach(ung_vien_bau or tho_txt)
            if sach_ung_vien and any(_tuong_dong_bien_so(sach_ung_vien, sc) for sc in tap_sach_da_chot):
                continue

            la_manh_id_switch = False
            for vc in ds_da_chot:
                if vc["id_track"] == hs["id_track"]:
                    continue  # hồ sơ tách cùng ID ByteTrack: là xe khác, không phải mảnh vỡ của nhau
                noi_tiep_sau = (
                    abs(vc["buoc_dau"] - hs["buoc_thay_cuoi"]) <= 4
                    and float(np.hypot(vc["tam_dau_norm"][0] - hs["tam_cuoi_norm"][0], vc["tam_dau_norm"][1] - hs["tam_cuoi_norm"][1])) <= 0.14
                )
                noi_tiep_truoc = (
                    abs(hs["buoc_dau"] - vc["buoc_thay_cuoi"]) <= 4
                    and float(np.hypot(hs["tam_dau_norm"][0] - vc["tam_cuoi_norm"][0], hs["tam_dau_norm"][1] - vc["tam_cuoi_norm"][1])) <= 0.14
                )
                if noi_tiep_sau or noi_tiep_truoc:
                    la_manh_id_switch = True
                    break
            if la_manh_id_switch:
                continue

            anh_canh_bytes = hs["anh_canh_loi_bytes"]
            if not anh_canh_bytes and hs.get("_khung_loi_np") is not None:
                ok_err, buf_err = cv2.imencode(".jpg", hs["_khung_loi_np"], [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                if ok_err:
                    anh_canh_bytes = buf_err.tobytes()
                    hs["anh_canh_loi_bytes"] = anh_canh_bytes
                hs["_khung_loi_np"] = None
            hop_xe = hs["hop_xe_anh_loi"]
            hop_bien = hs["hop_bien_anh_loi"]
            anh_crop = hs["crop_bien_loi"]
            ocr_max_pct = round(tho_conf * 100.0, 1)
            det_max_pct = round(hs["det_bien_max"] * 100.0, 1)
            bien_goi_y = "—"

            if ung_vien_bau and ung_vien_bau in hs["anh_theo_bien"]:
                _, ocr_v, crop_v, _, bytes_v, db_v = hs["anh_theo_bien"][ung_vien_bau]
                diem_v = hs["diem_bau_chon"][ung_vien_bau]
                tang_loi = "4. Đọc được VALID nhưng thiếu điểm bầu chọn"
                chi_tiet = (
                    f"Đọc ra '{ung_vien_bau}' (OCR={ocr_v*100:.1f}%), tổng điểm bầu chọn={diem_v:.2f} < ngưỡng chốt (xe chỉ rõ trong 1 frame)"
                )
                bien_goi_y = ung_vien_bau
                ocr_max_pct = round(ocr_v * 100.0, 1)
                det_max_pct = round(float(db_v["det_confidence"]) * 100.0, 1)
                if bytes_v:
                    anh_canh_bytes = bytes_v
                    hop_bien = db_v["plate_bbox"]
                if crop_v is not None:
                    anh_crop = crop_v
            elif tho_txt or tho_conf > 0.0:
                tang_loi = "3. Thấy biển nhưng OCR mờ / sai chuẩn VN"
                chi_tiet = (
                    f"OCR đọc thử tốt nhất: '{tho_txt or '?'}' ({tho_tt or 'INVALID'}, OCR={tho_conf*100:.1f}% < ngưỡng hợp lệ)"
                )
                bien_goi_y = tho_txt or "—"
            elif hs["ly_do_loc_bien"]:
                ly_do_chinh = max(hs["ly_do_loc_bien"], key=hs["ly_do_loc_bien"].get)
                so_lan_loc = hs["ly_do_loc_bien"][ly_do_chinh]
                tang_loi = "2. Bắt được hộp biển nhưng bị lọc bỏ"
                chi_tiet = f"{ly_do_chinh} ({so_lan_loc} frame, Det biển max={det_max_pct:.1f}%)"
            else:
                tang_loi = "1. Thấy xe nhưng Detector không thấy biển"
                chi_tiet = (
                    f"Theo dõi qua {hs['so_buoc_thay']} bước (quét biển {hs['so_lan_quet_bien']} lần) nhưng Detector trả về 0 box "
                    f"(biển khuất, mất biển, chói đèn hoặc quá xa)"
                )

            ket_qua_loi.append({
                "ma_id": hs["id_track"],
                "nhan_id": hs["nhan"],
                "loai_xe": hs["loai_xe"],
                "thoi_gian_hien": _dinh_dang_khoang_giay(hs["buoc_dau"], hs["buoc_thay_cuoi"], buoc_frame, fps),
                "so_buoc_thay": hs["so_buoc_thay"],
                "tang_loi": tang_loi,
                "chi_tiet_loi": chi_tiet,
                "bien_ung_vien": bien_goi_y,
                "det_max_pct": det_max_pct,
                "ocr_max_pct": ocr_max_pct,
                "anh_canh_bytes": anh_canh_bytes,
                "hop_xe": hop_xe,
                "hop_bien": hop_bien,
                "anh_crop": anh_crop,
            })

        return ket_qua_loi

    def _ve_giao_dien_hud(self, khung: np.ndarray, ds_xe_frame: list[dict]) -> np.ndarray:
        h_hien, w_hien = khung.shape[:2]

        # Bảng HUD đặt ở cột riêng bên phải video (không che khung hình)
        x_hud_trai = w_hien + 12
        ds_nhan_pil: list[tuple[int, int, str]] = []

        # 4.1. Vẽ quỹ đạo vàng, chấm tâm đáy & khung viền vàng quanh từng xe
        for xe in ds_xe_frame:
            ma_id = xe["id"]
            x1, y1, x2, y2 = xe["box_hien"]
            tam_day = ((x1 + x2) // 2, y2)
            lich_su = self.quy_dao.get(ma_id, ())

            # Vẽ vệt quỹ đạo di chuyển màu vàng
            if len(lich_su) >= 2:
                pts = list(lich_su)
                for idx_p in range(1, len(pts)):
                    do_day = 1 if idx_p < len(pts) // 2 else 2
                    cv2.line(khung, pts[idx_p - 1], pts[idx_p], MAU_VANG_BGR, do_day, cv2.LINE_AA)

            cv2.rectangle(khung, (x1, y1), (x2, y2), MAU_VANG_BGR, 2)
            cv2.circle(khung, tam_day, 5, MAU_DIEM_TAM_BGR, -1, cv2.LINE_AA)

            hs = self.ho_so_xe[ma_id]
            phan_tram = int(round(xe["conf_xe"] * 100))
            if hs["bien_chot"]:
                chuoi_nhan = f"{hs['nhan']} {xe['loai_xe']} {phan_tram}% | {hs['bien_chot']}"
            else:
                chuoi_nhan = f"{hs['nhan']} {xe['loai_xe']} {phan_tram}%"
            ds_nhan_pil.append((x1, y1, chuoi_nhan))

        # 4.2. Ghép video bên trái + cột Bảng HUD bên phải trên cùng 1 khung nền tối
        khung_video = khung
        khung = np.full((h_hien, w_hien + self.chieu_rong_hud + 24, 3), (14, 15, 18), dtype=np.uint8)
        khung[:, :w_hien] = khung_video
        y_hud_tren, y_hud_duoi = 12, h_hien - 12
        x_hud_phai = x_hud_trai + self.chieu_rong_hud
        cv2.rectangle(khung, (x_hud_trai, y_hud_tren), (x_hud_phai, y_hud_duoi), MAU_NEN_HUD_BGR, -1)
        cv2.rectangle(khung, (x_hud_trai, y_hud_tren), (x_hud_phai, y_hud_duoi), MAU_VIEN_HUD_BGR, 1)
        cv2.line(khung, (x_hud_trai + 10, y_hud_tren + 48), (x_hud_phai - 10, y_hud_tren + 48), MAU_VANG_BGR, 1)

        # Chọn tối đa N biển số duy nhất gần đây nhất (không lặp trùng cùng 1 biển số trên bảng HUD)
        id_dang_thay = {xe["id"] for xe in ds_xe_frame}
        ung_vien_hud = [v for v in self.ho_so_xe.values() if v["bien_chot"] and v["bien_chot"] in v["anh_theo_bien"]]
        ung_vien_hud.sort(
            key=lambda v: (1 if v["id"] in id_dang_thay else 0, v["buoc_thay_cuoi"], v["diem_bau_chon"][v["bien_chot"]]),
            reverse=True,
        )
        ds_the = []
        bien_da_hien = set()
        for v in ung_vien_hud:
            if v["bien_chot"] in bien_da_hien:
                continue
            bien_da_hien.add(v["bien_chot"])
            ds_the.append(v)
            if len(ds_the) >= self.so_the_hud:
                break

        # Tính chiều cao mỗi thẻ vừa khít chiều cao khung hình
        y_bat_dau_the = y_hud_tren + 58
        khoang_trong = y_hud_duoi - y_bat_dau_the - 8
        cao_moi_the = min(148, max(110, khoang_trong // max(1, self.so_the_hud) - 8))

        thong_tin_chu_hud: list[tuple[int, int, int, str, str]] = []
        for idx_t, hs in enumerate(ds_the):
            yt1 = y_bat_dau_the + idx_t * (cao_moi_the + 8)
            yt2 = yt1 + cao_moi_the
            if yt2 > y_hud_duoi - 4:
                break
            xt1, xt2 = x_hud_trai + 10, x_hud_phai - 10

            # Viền thẻ mờ
            cv2.rectangle(khung, (xt1, yt1), (xt2, yt2), (55, 65, 80), 1)

            # Vùng đặt ảnh crop biển số ở giữa thẻ
            y_crop_top = yt1 + 24
            y_banner_top = yt2 - 28
            cao_vung_crop = max(24, y_banner_top - y_crop_top - 6)
            rong_vung_crop = (xt2 - xt1) - 24

            crop_b = hs["anh_theo_bien"][hs["bien_chot"]][2]
            ch, cw = crop_b.shape[:2]
            sc = min(rong_vung_crop / float(max(1, cw)), cao_vung_crop / float(max(1, ch)))
            nw, nh = max(1, int(cw * sc)), max(1, int(ch * sc))
            crop_rs = cv2.resize(crop_b, (nw, nh), interpolation=cv2.INTER_CUBIC)

            xc_dat = xt1 + ((xt2 - xt1) - nw) // 2
            yc_dat = y_crop_top + (cao_vung_crop - nh) // 2
            khung[yc_dat : yc_dat + nh, xc_dat : xc_dat + nw] = crop_rs
            cv2.rectangle(khung, (xc_dat - 1, yc_dat - 1), (xc_dat + nw, yc_dat + nh), (180, 180, 180), 1)

            # Thanh banner nền vàng bên dưới thẻ
            cv2.rectangle(khung, (xt1 + 6, y_banner_top), (xt2 - 6, yt2 - 5), MAU_VANG_BGR, -1)

            tieu_de_the = f"{hs['nhan']} {hs['loai_xe']} ({int(round(hs['ocr_tot_nhat'] * 100))}%)"
            thong_tin_chu_hud.append((xt1, yt1, y_banner_top, tieu_de_the, hs["bien_chot"]))

        # 4.3. Kết xuất toàn bộ chữ Tiếng Việt sắc nét bằng PIL trong 1 lần chuyển đổi duy nhất
        anh_pil = Image.fromarray(cv2.cvtColor(khung, cv2.COLOR_BGR2RGB))
        ve = ImageDraw.Draw(anh_pil)

        # Nhãn vàng trên đầu xe (giữ trong phạm vi video, không tràn sang cột HUD)
        for x1, y1, chuoi in ds_nhan_pil:
            hop_chu = ve.textbbox((0, 0), chuoi, font=FONT_NHAN_XE)
            tw, th = hop_chu[2] - hop_chu[0], hop_chu[3] - hop_chu[1]
            x_hop = min(max(2, x1), max(2, w_hien - tw - 14))
            y_hop = max(2, y1 - th - 10)
            ve.rectangle([x_hop, y_hop, x_hop + tw + 12, y_hop + th + 8], fill=MAU_VANG_RGB)
            ve.text((x_hop + 6, y_hop + 3), chuoi, font=FONT_NHAN_XE, fill=(10, 10, 10))

        # Cảnh báo đêm hồng ngoại: bộ tìm xe không thấy thân xe trên ảnh hồng ngoại nên HUD không tìm được biển
        if self.anh_sang.trang_thai == DEM_IR:
            chuoi_ir = "ĐÊM HỒNG NGOẠI: dùng chế độ quét lô, không bật Video góc rộng"
            hop_ir = ve.textbbox((0, 0), chuoi_ir, font=FONT_NHAN_XE)
            tw_ir, th_ir = hop_ir[2] - hop_ir[0], hop_ir[3] - hop_ir[1]
            ve.rectangle([8, 8, 8 + tw_ir + 16, 8 + th_ir + 12], fill=(200, 30, 30))
            ve.text((16, 13), chuoi_ir, font=FONT_NHAN_XE, fill=(255, 255, 255))

        # Tiêu đề bảng HUD bên phải
        ve.text((x_hud_trai + 12, y_hud_tren + 8), "BẢNG PHÂN TÍCH PHƯƠNG TIỆN", font=FONT_TIEU_DE_HUD, fill=(245, 245, 245))
        ve.text((x_hud_trai + 12, y_hud_tren + 28), "THEO DÕI THỜI GIAN THỰC", font=FONT_THE_HUD, fill=MAU_VANG_RGB)

        if not thong_tin_chu_hud:
            ve.text(
                (x_hud_trai + 18, y_bat_dau_the + 20),
                "Đang chờ phương tiện rõ biển số...",
                font=FONT_THE_HUD,
                fill=(170, 175, 185),
            )

        for xt1, yt1, y_banner_top, tieu_de_the, bien_chot in thong_tin_chu_hud:
            xt2 = x_hud_phai - 10
            ve.text((xt1 + 8, yt1 + 5), tieu_de_the, font=FONT_THE_HUD, fill=MAU_VANG_RGB)
            hop_b = ve.textbbox((0, 0), bien_chot, font=FONT_NHAN_XE)
            bw_t = hop_b[2] - hop_b[0]
            xb_giua = xt1 + ((xt2 - xt1) - bw_t) // 2
            ve.text((xb_giua, y_banner_top + 3), bien_chot, font=FONT_NHAN_XE, fill=(10, 10, 10))

        return cv2.cvtColor(np.asarray(anh_pil), cv2.COLOR_RGB2BGR)


def _chuoi_chu_so_sach(chuoi: str) -> str:
    return "".join(ch for ch in chuoi.upper() if ch.isalnum())


def doc_lo_video_da_luong(cap: cv2.VideoCapture, buoc_frame: int = 3, co_lo: int = 16, su_kien_dung: threading.Event | None = None):
    """Luồng nền đọc trước lô frame bằng grab/retrieve (bỏ giải mã màu các frame nhảy cóc, chạy song song với GPU)."""
    hang_doi: queue.Queue = queue.Queue(maxsize=3)

    def _cong_nhan_doc():
        chi_so = 0
        lo: list[np.ndarray] = []
        try:
            while cap.isOpened() and (su_kien_dung is None or not su_kien_dung.is_set()):
                if not cap.grab():
                    break
                chi_so += 1
                if chi_so % buoc_frame != 0:
                    continue
                ok, frame = cap.retrieve()
                if not ok or frame is None:
                    break
                lo.append(frame)
                if len(lo) == co_lo:
                    hang_doi.put((chi_so, lo))
                    lo = []
            if lo and (su_kien_dung is None or not su_kien_dung.is_set()):
                hang_doi.put((chi_so, lo))
        finally:
            hang_doi.put(None)

    luong = threading.Thread(target=_cong_nhan_doc, daemon=True)
    luong.start()
    while True:
        muc = hang_doi.get()
        if muc is None:
            break
        yield muc
    luong.join(timeout=1.0)


def _tuong_dong_bien_so(sach_a: str, sach_b: str) -> bool:
    """Kiểm tra 2 chuỗi biển số sạch có trùng hoặc chỉ lệch tối đa 1 ký tự (do mép khung / nhòe nhẹ)."""
    if not sach_a or not sach_b:
        return False
    if sach_a == sach_b:
        return True
    if len(sach_a) == len(sach_b):
        sai_khac = sum(1 for a, b in zip(sach_a, sach_b) if a != b)
        return sai_khac <= 1
    if abs(len(sach_a) - len(sach_b)) == 1:
        ngan, dai = (sach_a, sach_b) if len(sach_a) < len(sach_b) else (sach_b, sach_a)
        return ngan in dai
    return False


def _so_ky_tu_lech(sach_a: str, sach_b: str) -> int:
    """Khoảng cách Levenshtein giữa 2 chuỗi biển số sạch (số ký tự cần thêm / xóa / thay)."""
    truoc = list(range(len(sach_b) + 1))
    for i, ca in enumerate(sach_a, 1):
        hien = [i]
        for j, cb in enumerate(sach_b, 1):
            hien.append(min(truoc[j] + 1, hien[j - 1] + 1, truoc[j - 1] + (ca != cb)))
        truoc = hien
    return truoc[-1]


def _chuoi_manh_cua_vet(hs: dict) -> str:
    """Chuỗi chính của vết nếu vết đã "mạnh" (đọc >= GOP_VET_SO_LAN_MANH lần), ngược lại trả về rỗng."""
    if not hs["diem_bau_chon"]:
        return ""
    chuoi = hs["bien_chot"] or max(hs["diem_bau_chon"], key=hs["diem_bau_chon"].get)
    if hs.get("so_lan_theo_bien", {}).get(chuoi, 0) < GOP_VET_SO_LAN_MANH:
        return ""
    return _chuoi_chu_so_sach(chuoi)


class BoQuetVideoBatchTrucTiep:
    """Bộ quét ngầm tốc độ tối đa cho Video dài (10p & 30p, 144p → 4K):
    - Bỏ phân loại xe (YOLO26n) & ByteTrack thân xe, gom lô nhiều frame (Batch=16) đẩy thẳng vào YOLOv8n-Eff + SVTR26.
    - Giữ bộ nối vết siêu nhẹ trực tiếp trên tọa độ Biển số + tương đồng ký tự (~0.05 ms CPU) để bầu chọn đa frame,
      chống trùng lặp và lọc sạch biển bị khuất mép mà không tốn thời gian render giao diện.
    """

    def __init__(self, chieu_rong_luu_anh: int = 1280):
        self.chieu_rong_luu_anh = chieu_rong_luu_anh
        self.ho_so_vet: dict[int, dict] = {}
        self.ho_so_vet_loi: dict[int, dict] = {}
        self.dem_id = 0
        self.dem_id_loi = 0
        self.buoc_hien_tai = 0
        self.so_lan_chan_gop = 0

    def dat_lai(self) -> None:
        self.ho_so_vet.clear()
        self.ho_so_vet_loi.clear()
        self.dem_id = 0
        self.dem_id_loi = 0
        self.buoc_hien_tai = 0
        self.so_lan_chan_gop = 0

    def _gop_vao_vet(
        self,
        tam_norm: tuple[float, float],
        sach_moi: str,
        buoc: int,
        id_da_dung_trong_frame: set[int],
        ocr_conf: float = 1.0,
    ) -> dict:
        cx, cy = tam_norm
        id_tot_nhat = None
        diem_tot_nhat = -1.0

        for ma_id, hs in self.ho_so_vet.items():
            if ma_id in id_da_dung_trong_frame:
                continue
            kc_buoc = buoc - hs["buoc_thay_cuoi"]
            if kc_buoc <= 0 or kc_buoc > 35:
                continue
            tcx, tcy = hs["tam_cuoi"]
            kc_tam = float(np.hypot(cx - tcx, cy - tcy))
            cung_chu = any(_tuong_dong_bien_so(sach_moi, s_cu) for s_cu in hs["tap_sach"])

            if cung_chu and kc_tam <= 0.45:
                diem = 2.0 - kc_tam - 0.01 * kc_buoc
            elif kc_buoc <= 12 and kc_tam <= 0.18:
                # Xe sau dừng đúng chỗ xe trước vừa rời (hàng chờ barie / video đứng hình):
                # không gộp nếu vết đã mạnh mà chuỗi mới tự tin và khác hẳn chuỗi chính của vết.
                if ocr_conf >= GOP_VET_CONF_TACH:
                    chuoi_manh = _chuoi_manh_cua_vet(hs)
                    if chuoi_manh and _so_ky_tu_lech(sach_moi, chuoi_manh) >= GOP_VET_LECH_KHAC_XE:
                        self.so_lan_chan_gop += 1
                        continue
                diem = 1.0 - kc_tam - 0.02 * kc_buoc
            else:
                continue

            if diem > diem_tot_nhat:
                diem_tot_nhat = diem
                id_tot_nhat = ma_id

        if id_tot_nhat is not None:
            hs_chon = self.ho_so_vet[id_tot_nhat]
            hs_chon["tam_cuoi"] = tam_norm
            hs_chon["tam_theo_buoc"][buoc] = tam_norm
            hs_chon["buoc_thay_cuoi"] = buoc
            hs_chon["so_buoc_thay"] += 1
            hs_chon["tap_sach"].add(sach_moi)
            id_da_dung_trong_frame.add(id_tot_nhat)
            return hs_chon

        self.dem_id += 1
        ma_moi = self.dem_id
        hs_moi = {
            "id": ma_moi,
            "loai_xe": "— (Quét trực tiếp)",
            "tam_cuoi": tam_norm,
            "tam_theo_buoc": {buoc: tam_norm},
            "buoc_dau": buoc,
            "buoc_thay_cuoi": buoc,
            "so_buoc_thay": 1,
            "tap_sach": {sach_moi},
            "diem_bau_chon": {},
            "anh_theo_bien": {},
            "anh_dau_theo_bien": {},
            "bien_chot": "",
            "ocr_tot_nhat": 0.0,
            "anh_lan_dau_bytes": b"",
            "anh_lan_cuoi_bytes": b"",
        }
        self.ho_so_vet[ma_moi] = hs_moi
        id_da_dung_trong_frame.add(ma_moi)
        return hs_moi

    def _ghi_nhan_vet_ocr_thap(
        self,
        tam_norm: tuple[float, float],
        buoc: int,
        raw_text: str,
        text_thu: str,
        trang_thai: str,
        det_conf: float,
        ocr_conf: float,
        crop_bien: np.ndarray,
        khung_goc: np.ndarray,
        hop_goc: tuple[int, int, int, int],
    ) -> None:
        """Gom các vùng nghi biển số xuất hiện nhiều frame nhưng OCR không đạt chuẩn trong chế độ Batch trực tiếp."""
        cx, cy = tam_norm
        id_gan = None
        kc_min = 0.16
        for ma_l, hl in self.ho_so_vet_loi.items():
            kc_b = buoc - hl["buoc_thay_cuoi"]
            if kc_b < 0 or kc_b > 12:
                continue
            kc_t = float(np.hypot(cx - hl["tam_cuoi"][0], cy - hl["tam_cuoi"][1]))
            if kc_t < kc_min:
                kc_min = kc_t
                id_gan = ma_l

        if id_gan is None:
            self.dem_id_loi += 1
            id_gan = self.dem_id_loi
            self.ho_so_vet_loi[id_gan] = {
                "id": id_gan,
                "tam_cuoi": tam_norm,
                "tam_theo_buoc": {},
                "buoc_dau": buoc,
                "buoc_thay_cuoi": buoc,
                "so_buoc_thay": 0,
                "text_tot": "",
                "trang_thai_tot": "",
                "ocr_max": -1.0,
                "diem_uu_tien_max": -1.0,
                "det_max": 0.0,
                "anh_canh_bytes": b"",
                "hop_bien": None,
                "anh_crop": None,
            }

        hl = self.ho_so_vet_loi[id_gan]
        if hl["buoc_thay_cuoi"] != buoc or hl["so_buoc_thay"] == 0:
            hl["so_buoc_thay"] += 1
        hl["tam_cuoi"] = tam_norm
        hl["tam_theo_buoc"][buoc] = tam_norm
        hl["buoc_thay_cuoi"] = buoc
        hl["det_max"] = max(hl["det_max"], float(det_conf))

        diem_ut = _diem_uu_tien_ung_vien_loi(raw_text, trang_thai, float(ocr_conf))
        if diem_ut > hl["diem_uu_tien_max"]:
            hl["diem_uu_tien_max"] = diem_ut
            hl["ocr_max"] = float(ocr_conf)
            hl["text_tot"] = text_thu
            hl["trang_thai_tot"] = trang_thai
            hl["anh_crop"] = crop_bien
            # Chỉ nén ảnh toàn cảnh khi vết đã xuất hiện >= 2 bước để không tốn CPU cho nhiễu 1 frame
            if hl["so_buoc_thay"] >= 2 or not hl["anh_canh_bytes"]:
                h_g, w_g = khung_goc.shape[:2]
                if w_g > self.chieu_rong_luu_anh:
                    tl = self.chieu_rong_luu_anh / float(w_g)
                    khung_l = cv2.resize(khung_goc, (self.chieu_rong_luu_anh, int(h_g * tl)), interpolation=cv2.INTER_LINEAR)
                else:
                    tl = 1.0
                    khung_l = khung_goc
                ok_j, buf_j = cv2.imencode(".jpg", khung_l, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                if ok_j:
                    hl["anh_canh_bytes"] = buf_j.tobytes()
                    gx1, gy1, gx2, gy2 = hop_goc
                    hl["hop_bien"] = [int(gx1 * tl), int(gy1 * tl), int(gx2 * tl), int(gy2 * tl)]

    def xu_ly_lo_khung_video(
        self,
        ds_khung_bgr: list[np.ndarray],
        mo_hinh_bien: YOLO,
        bo_svtr_onnx: tuple,
        thiet_bi: str,
        nguong_conf_bien: float = 0.25,
        imgsz: int = 640,
        bat_chuan_hoa: bool = True,
        model_version: str = PHIEN_BAN_MO_HINH,
    ) -> dict:
        """Xử lý 1 lô (Batch 8–16 frame) trực tiếp trên GPU không cần dựng giao diện."""
        if not ds_khung_bgr:
            return {"so_buoc": 0, "bien_ms": 0.0, "ocr_ms": 0.0, "tong_ms": 0.0, "tong_xe_da_chot_bien": 0}

        so_khung = len(ds_khung_bgr)
        h_goc, w_goc = ds_khung_bgr[0].shape[:2]
        la_res_thap = h_goc <= 480
        dung_fp16 = thiet_bi != "cpu"
        conf_predict = min(float(nguong_conf_bien), 0.22) if h_goc <= 360 else float(nguong_conf_bien)

        # Nếu nguồn siêu mờ (144p..360p), phóng nét nhẹ bằng BICUBIC lên cỡ imgsz trước khi đưa vào YOLO
        if h_goc <= 360 and w_goc < imgsz:
            ty_le_in = imgsz / float(max(1, w_goc))
            cao_in = max(32, int(h_goc * ty_le_in))
            ds_dau_vao = [cv2.resize(f, (imgsz, cao_in), interpolation=cv2.INTER_CUBIC) for f in ds_khung_bgr]
        else:
            ty_le_in = 1.0
            ds_dau_vao = ds_khung_bgr

        t0 = time.perf_counter()
        kq_bien_lo = mo_hinh_bien.predict(
            source=ds_dau_vao,
            imgsz=imgsz,
            conf=conf_predict,
            iou=0.5,
            half=dung_fp16,
            batch=so_khung,
            device=thiet_bi,
            verbose=False,
        )
        t_bien_ms = (time.perf_counter() - t0) * 1000.0

        he_so_res = min(1.0, h_goc / 1080.0)
        le_ria = 1 if la_res_thap else 2
        rong_bien_min = max(8, int(24 * he_so_res))
        cao_bien_min = max(4, int(10 * he_so_res))

        ds_crop_bien: list[np.ndarray] = []
        # Lưu: (chi_so_trong_lo, buoc_frame, tam_norm, crop_bien, det_conf, hop_goc)
        ds_meta_crop: list[tuple[int, int, tuple[float, float], np.ndarray, float, tuple[int, int, int, int]]] = []

        for idx_k, (khung_goc, kq_b) in enumerate(zip(ds_khung_bgr, kq_bien_lo)):
            self.buoc_hien_tai += 1
            buoc_nay = self.buoc_hien_tai
            if kq_b.boxes is None or len(kq_b.boxes) == 0:
                continue
            boxes_b = kq_b.boxes.xyxy.cpu().numpy()
            confs_b = kq_b.boxes.conf.cpu().numpy()
            for bb, dc in zip(boxes_b, confs_b):
                gx1 = int(bb[0] / ty_le_in)
                gy1 = int(bb[1] / ty_le_in)
                gx2 = int(bb[2] / ty_le_in)
                gy2 = int(bb[3] / ty_le_in)
                cham_ria = (gx1 <= le_ria or gy1 <= le_ria or gx2 >= w_goc - le_ria or gy2 >= h_goc - le_ria)
                if (gx2 - gx1) < rong_bien_min or (gy2 - gy1) < cao_bien_min:
                    continue

                px = max(1, int((gx2 - gx1) * TY_LE_PADDING_CROP))
                py = max(1, int((gy2 - gy1) * TY_LE_PADDING_CROP))
                crop_bien = khung_goc[max(0, gy1 - py) : min(h_goc, gy2 + py), max(0, gx1 - px) : min(w_goc, gx2 + px)].copy()
                if crop_bien.size == 0:
                    continue
                if crop_bien.shape[1] < 80:
                    he_phong_b = 96.0 / float(max(1, crop_bien.shape[1]))
                    crop_bien = cv2.resize(
                        crop_bien,
                        (96, max(20, int(crop_bien.shape[0] * he_phong_b))),
                        interpolation=cv2.INTER_CUBIC,
                    )
                tam_norm = (((gx1 + gx2) * 0.5) / max(1, w_goc), ((gy1 + gy2) * 0.5) / max(1, h_goc))
                ds_crop_bien.append(crop_bien)
                ds_meta_crop.append((idx_k, buoc_nay, tam_norm, crop_bien, float(dc), (gx1, gy1, gx2, gy2), cham_ria))

        t_ocr_ms = 0.0
        if ds_crop_bien:
            t1 = time.perf_counter()
            kq_ocr_lo = doc_lo_ky_tu_svtr26(ds_crop_bien, bo_svtr_onnx[0], bo_svtr_onnx[1])
            t_ocr_ms = (time.perf_counter() - t1) * 1000.0

            det_moi_frame_ms = t_bien_ms / max(1, so_khung)
            ocr_moi_bien_ms = t_ocr_ms / max(1, len(ds_crop_bien))
            nguong_ocr_min = 0.68 if la_res_thap else 0.72
            nguong_diem_chot = 1.15 if la_res_thap else 1.25

            bo_nho_jpg_lo: dict[int, tuple[bytes, float]] = {}
            da_dung_theo_buoc: dict[int, set[int]] = {}
            don_sac_lo = la_anh_don_sac(ds_khung_bgr[0])

            def _lay_bytes_khung_lo(chi_so_k: int) -> tuple[bytes, float]:
                if chi_so_k not in bo_nho_jpg_lo:
                    khung_g = ds_khung_bgr[chi_so_k]
                    if w_goc > self.chieu_rong_luu_anh:
                        tl_luu = self.chieu_rong_luu_anh / float(w_goc)
                        khung_luu = cv2.resize(khung_g, (self.chieu_rong_luu_anh, int(h_goc * tl_luu)), interpolation=cv2.INTER_LINEAR)
                    else:
                        tl_luu = 1.0
                        khung_luu = khung_g
                    ok_jpg, buf_jpg = cv2.imencode(".jpg", khung_luu, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
                    bo_nho_jpg_lo[chi_so_k] = (buf_jpg.tobytes() if ok_jpg else b"", tl_luu)
                return bo_nho_jpg_lo[chi_so_k]

            for (idx_k, buoc_nay, tam_norm, crop_bien, det_conf_b, hop_goc, cham_ria), (raw_text, ocr_conf) in zip(ds_meta_crop, kq_ocr_lo):
                mau_bien = nhan_dien_mau_bien_so(
                    crop_bien,
                    anh_don_sac=don_sac_lo,
                    anh_toan_canh=ds_khung_bgr[idx_k],
                    hop_bien=hop_goc,
                )
                text_chuan = chuan_hoa_bien_so_vn(raw_text, mau_bien) if bat_chuan_hoa else raw_text
                trang_thai = danh_gia_trang_thai_bien_so(text_chuan, ocr_conf, nguong_hop_le=0.55 if la_res_thap else 0.60, mau_bien=mau_bien)
                anh_luu = crop_bien

                # Chỉ cải thiện ảnh tối/chói & đọc lại khi lần đọc đầu kém tự tin hoặc sai chuẩn
                if trang_thai != "VALID" or ocr_conf < 0.82:
                    crop_khu_loa, da_khu_loa = cai_thien_anh_crop_ocr(crop_bien)
                    if da_khu_loa:
                        raw_kl, conf_kl = doc_ky_tu_bang_svtr26(crop_khu_loa, bo_svtr_onnx[0], bo_svtr_onnx[1])
                        text_kl = chuan_hoa_bien_so_vn(raw_kl, mau_bien) if bat_chuan_hoa else raw_kl
                        tt_kl = danh_gia_trang_thai_bien_so(text_kl, conf_kl, nguong_hop_le=0.55 if la_res_thap else 0.60, mau_bien=mau_bien)
                        if tt_kl == "VALID" and (trang_thai != "VALID" or conf_kl > ocr_conf):
                            raw_text, text_chuan, ocr_conf, trang_thai = raw_kl, text_kl, conf_kl, tt_kl
                            anh_luu = crop_khu_loa

                if cham_ria and (trang_thai != "VALID" or float(ocr_conf) < 0.85):
                    continue

                if ocr_conf < nguong_ocr_min or trang_thai != "VALID":
                    self._ghi_nhan_vet_ocr_thap(
                        tam_norm=tam_norm,
                        buoc=buoc_nay,
                        raw_text=raw_text,
                        text_thu=text_chuan or raw_text,
                        trang_thai=trang_thai,
                        det_conf=det_conf_b,
                        ocr_conf=float(ocr_conf),
                        crop_bien=anh_luu,
                        khung_goc=ds_khung_bgr[idx_k],
                        hop_goc=hop_goc,
                    )
                    continue

                sach_moi = _chuoi_chu_so_sach(text_chuan)
                tap_da_dung = da_dung_theo_buoc.setdefault(buoc_nay, set())
                hs = self._gop_vao_vet(tam_norm, sach_moi, buoc_nay, tap_da_dung, float(ocr_conf))
                bytes_khung, tl_luu = _lay_bytes_khung_lo(idx_k)
                if bytes_khung:
                    if not hs["anh_lan_dau_bytes"]:
                        hs["anh_lan_dau_bytes"] = bytes_khung
                    hs["anh_lan_cuoi_bytes"] = bytes_khung

                diem_quang_hoc, con_choi = _cham_diem_quang_hoc_crop(crop_bien, ocr_conf)
                cu = hs["anh_theo_bien"].get(text_chuan)
                if cu is None and bytes_khung:
                    hs.setdefault("anh_dau_theo_bien", {}).setdefault(text_chuan, bytes_khung)
                if cu is None or diem_quang_hoc >= cu[0]:
                    gx1, gy1, gx2, gy2 = hop_goc
                    bbox_luu = [int(gx1 * tl_luu), int(gy1 * tl_luu), int(gx2 * tl_luu), int(gy2 * tl_luu)]
                    du_lieu_db = {
                        "plate_raw": raw_text,
                        "plate_normalized": text_chuan,
                        "plate_color": dinh_dang_nhan_mau_bien(hieu_chinh_mau_theo_dinh_dang(mau_bien, text_chuan)),
                        "format_status": trang_thai,
                        "det_confidence": round(det_conf_b, 4),
                        "ocr_confidence": round(float(ocr_conf), 4),
                        "det_latency_ms": round(det_moi_frame_ms, 2),
                        "ocr_latency_ms": round(ocr_moi_bien_ms, 2),
                        "total_latency_ms": round(det_moi_frame_ms + ocr_moi_bien_ms, 2),
                        "model_version": model_version,
                        "plate_bbox": bbox_luu,
                    }
                    hs["anh_theo_bien"][text_chuan] = (
                        diem_quang_hoc,
                        float(ocr_conf),
                        anh_luu,
                        con_choi,
                        bytes_khung,
                        du_lieu_db,
                    )

                _cap_nhat_bau_chon_va_chot(hs, text_chuan, float(ocr_conf), tam_norm, buoc_nay, nguong_diem_chot)

        tong_ms = t_bien_ms + t_ocr_ms
        so_chot = len({v["bien_chot"] for v in self.ho_so_vet.values() if v["bien_chot"]})
        return {
            "so_buoc": so_khung,
            "bien_ms": round(t_bien_ms, 1),
            "ocr_ms": round(t_ocr_ms, 1),
            "tong_ms": round(tong_ms, 1),
            "tb_moi_buoc_ms": round(tong_ms / max(1, so_khung), 2),
            "tong_xe_da_chot_bien": so_chot,
        }

    def lay_danh_sach_chot_duy_nhat(self, buoc_frame: int = 1, fps: float = 30.0) -> list[dict]:
        """Trả về danh sách các biển số đã chốt duy nhất kèm ảnh lần đầu/cuối và mốc thời gian trên video."""
        fps_an_toan = max(1.0, float(fps or 30.0))
        bf = max(1, int(buoc_frame or 1))
        theo_bien: dict[str, dict] = {}
        for hs in self.ho_so_vet.values():
            bien = hs["bien_chot"]
            if not bien or bien not in hs["anh_theo_bien"]:
                continue
            diem_qh, ocr_max, crop_luu, _, bytes_khung_sach, du_lieu_db = hs["anh_theo_bien"][bien]
            so_lan = hs.get("so_lan_theo_bien", {}).get(bien) or max(1, int(round(hs["diem_bau_chon"][bien] / max(0.01, ocr_max))))
            first_sec = round((hs["buoc_dau"] * bf) / fps_an_toan, 2)
            last_sec = round((hs["buoc_thay_cuoi"] * bf) / fps_an_toan, 2)
            muc = {
                "ma_id": hs["id"],
                "nhan_id": f"#{hs['id']}",
                "loai_xe": hs["loai_xe"],
                "bien_so": bien,
                "mau_bien": du_lieu_db.get("plate_color", "—"),
                "ocr_phan_tram": round(ocr_max * 100.0, 1),
                "so_lan_xac_nhan": so_lan,
                "diem_quang_hoc": diem_qh,
                "du_lieu_db": du_lieu_db,
                "anh_goc_bytes": bytes_khung_sach,
                "anh_dau_bytes": hs.get("anh_dau_theo_bien", {}).get(bien) or hs.get("anh_lan_dau_bytes") or bytes_khung_sach,
                "anh_cuoi_bytes": hs.get("anh_lan_cuoi_bytes") or bytes_khung_sach,
                "first_seen_sec": first_sec,
                "last_seen_sec": last_sec,
                "thoi_gian_hien": _dinh_dang_khoang_giay(hs["buoc_dau"], hs["buoc_thay_cuoi"], bf, fps_an_toan),
                "anh_crop": crop_luu,
            }
            if bien not in theo_bien or diem_qh > theo_bien[bien]["diem_quang_hoc"]:
                theo_bien[bien] = muc
        return sorted(theo_bien.values(), key=lambda x: x["ma_id"])

    def lay_danh_sach_xe_chua_nhan_dien(self, buoc_frame: int = 1, fps: float = 30.0) -> list[dict]:
        """Cách A cho luồng Batch trực tiếp: Trả về các vết biển đọc dở (thiếu điểm bầu chọn hoặc OCR mờ qua nhiều frame)."""
        ds_da_chot = [v for v in self.ho_so_vet.values() if v["bien_chot"]]
        tap_sach_da_chot = {_chuoi_chu_so_sach(v["bien_chot"]) for v in ds_da_chot}
        ket_qua_loi: list[dict] = []

        # 1. Các vết đọc được VALID nhưng chưa đủ điểm bầu chọn (Tầng 4)
        ds_vet_tang_4: list[dict] = []
        for hs in sorted(self.ho_so_vet.values(), key=lambda x: x["id"]):
            if hs["bien_chot"] or not hs["diem_bau_chon"]:
                continue
            ung_vien = max(hs["diem_bau_chon"], key=hs["diem_bau_chon"].get)
            sach_uv = _chuoi_chu_so_sach(ung_vien)
            if sach_uv and any(_tuong_dong_bien_so(sach_uv, sc) for sc in tap_sach_da_chot):
                continue
            if hs["so_buoc_thay"] <= 1:
                la_frame_duoi = any(
                    (abs(hs["buoc_dau"] - vc["buoc_thay_cuoi"]) <= 4 or abs(hs["buoc_dau"] - vc["buoc_dau"]) <= 4)
                    or (len(sach_uv) >= 4 and len(_chuoi_chu_so_sach(vc["bien_chot"])) >= 4
                        and sach_uv[-4:] == _chuoi_chu_so_sach(vc["bien_chot"])[-4:]
                        and abs(hs["buoc_dau"] - vc["buoc_thay_cuoi"]) <= 12)
                    for vc in ds_da_chot
                )
                if la_frame_duoi:
                    continue
            elif hs["so_buoc_thay"] <= 2:
                # Ẩn vết đầu/đuôi 2 bước nằm sát thời gian và cùng vị trí với một xe đã chốt (tránh tách vết ma do mờ ở xa)
                la_vet_dau_duoi = False
                tc_hs = hs["tam_cuoi"]
                for vc in ds_da_chot:
                    if hs["buoc_dau"] <= vc["buoc_thay_cuoi"] + 4 and hs["buoc_thay_cuoi"] >= vc["buoc_dau"] - 4:
                        tam_map = vc.get("tam_theo_buoc") or {}
                        if tam_map:
                            b_gan = min(tam_map, key=lambda b: abs(b - hs["buoc_thay_cuoi"]))
                            tc_vc = tam_map[b_gan]
                        else:
                            tc_vc = vc["tam_cuoi"]
                        if float(np.hypot(tc_hs[0] - tc_vc[0], tc_hs[1] - tc_vc[1])) <= 0.22:
                            la_vet_dau_duoi = True
                            break
                if la_vet_dau_duoi:
                    continue
            if ung_vien not in hs["anh_theo_bien"]:
                continue
            _, ocr_v, crop_v, _, bytes_v, db_v = hs["anh_theo_bien"][ung_vien]
            diem_v = hs["diem_bau_chon"][ung_vien]
            ds_vet_tang_4.append(hs)
            ket_qua_loi.append({
                "ma_id": hs["id"],
                "nhan_id": f"#V{hs['id']}",
                "loai_xe": "— (Quét trực tiếp)",
                "thoi_gian_hien": _dinh_dang_khoang_giay(hs["buoc_dau"], hs["buoc_thay_cuoi"], buoc_frame, fps),
                "so_buoc_thay": hs["so_buoc_thay"],
                "tang_loi": "4. Đọc được VALID nhưng thiếu điểm bầu chọn",
                "chi_tiet_loi": f"Đọc ra '{ung_vien}' (OCR={ocr_v*100:.1f}%), tổng điểm bầu chọn={diem_v:.2f} < ngưỡng chốt",
                "bien_ung_vien": ung_vien,
                "det_max_pct": round(float(db_v["det_confidence"]) * 100.0, 1),
                "ocr_max_pct": round(ocr_v * 100.0, 1),
                "anh_canh_bytes": bytes_v,
                "hop_xe": (0, 0, 0, 0),
                "hop_bien": db_v["plate_bbox"],
                "anh_crop": crop_v,
            })

        # 2. Các vết thấy vùng biển >= 2 bước nhưng OCR luôn dưới ngưỡng / sai chuẩn (Tầng 3)
        # Xếp theo độ ưu tiên giống biển thật giảm dần để nếu trên cùng 1 xe chưa chốt có cả biển thật mờ & biển phụ "TẬP LÁI"
        # thì giữ lại vết biển thật mờ và gộp ẩn vết biển phụ đi kèm.
        ung_vien_tang_3 = sorted(
            (hl for hl in self.ho_so_vet_loi.values() if hl["so_buoc_thay"] >= 2),
            key=lambda x: (x["diem_uu_tien_max"], x["so_buoc_thay"]),
            reverse=True,
        )
        ds_tang_3_giu: list[dict] = []
        for hl in ung_vien_tang_3:
            sach_l = _chuoi_chu_so_sach(hl["text_tot"])
            if sach_l and any(_tuong_dong_bien_so(sach_l, sc) for sc in tap_sach_da_chot):
                continue

            # Chỉ ẩn nếu ngang hàng cản xe cùng frame với: (a) xe ĐÃ chốt biển, hoặc (b) vết tốt hơn trên cùng chiếc xe đó
            trung_cung_xe = False
            for vc in [*ds_da_chot, *ds_vet_tang_4, *ds_tang_3_giu]:
                buoc_chung = set(hl["tam_theo_buoc"].keys()) & set(vc["tam_theo_buoc"].keys())
                cung_xe_cung_frame = any(
                    abs(hl["tam_theo_buoc"][b][1] - vc["tam_theo_buoc"][b][1]) <= 0.08
                    and abs(hl["tam_theo_buoc"][b][0] - vc["tam_theo_buoc"][b][0]) <= 0.30
                    for b in buoc_chung
                )
                giao_thoi_gian = not (hl["buoc_thay_cuoi"] < vc["buoc_dau"] - 8 or hl["buoc_dau"] > vc["buoc_thay_cuoi"] + 8)
                kc_tam = float(np.hypot(hl["tam_cuoi"][0] - vc["tam_cuoi"][0], hl["tam_cuoi"][1] - vc["tam_cuoi"][1]))
                if cung_xe_cung_frame or (giao_thoi_gian and kc_tam <= 0.22):
                    trung_cung_xe = True
                    break
            if trung_cung_xe:
                continue

            ds_tang_3_giu.append(hl)

        for hl in sorted(ds_tang_3_giu, key=lambda x: x["id"]):
            ket_qua_loi.append({
                "ma_id": 10000 + hl["id"],
                "nhan_id": f"#L{hl['id']}",
                "loai_xe": "— (Quét trực tiếp)",
                "thoi_gian_hien": _dinh_dang_khoang_giay(hl["buoc_dau"], hl["buoc_thay_cuoi"], buoc_frame, fps),
                "so_buoc_thay": hl["so_buoc_thay"],
                "tang_loi": "3. Thấy biển nhưng OCR mờ / sai chuẩn VN",
                "chi_tiet_loi": (
                    f"OCR đọc thử: '{hl['text_tot'] or '?'}' ({hl['trang_thai_tot'] or 'INVALID'}, "
                    f"OCR={max(0.0, hl['ocr_max'])*100:.1f}% < ngưỡng hợp lệ)"
                ),
                "bien_ung_vien": hl["text_tot"] or "—",
                "det_max_pct": round(hl["det_max"] * 100.0, 1),
                "ocr_max_pct": round(max(0.0, hl["ocr_max"]) * 100.0, 1),
                "anh_canh_bytes": hl["anh_canh_bytes"],
                "hop_xe": (0, 0, 0, 0),
                "hop_bien": hl["hop_bien"],
                "anh_crop": hl["anh_crop"],
            })

        return ket_qua_loi
