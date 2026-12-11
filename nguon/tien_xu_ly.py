"""Các hàm tiện ích đọc ảnh Unicode và chuẩn hóa, kiểm tra định dạng biển số Việt Nam."""

import re
from pathlib import Path

import cv2
import numpy as np

from nguon.cau_hinh import (
    MO_HINH_MAU_BIEN,
    NGUONG_HOP_LE_FORMAT,
    SANG_CHU,
    SANG_SO,
    SERI_KHONG_HOP_LE,
    SUA_VI_TRI_3,
)

# Bộ đệm toàn cục cho mô hình MLP phân loại màu biển số (nạp lười 1 lần)
_BO_PHAN_LOAI_MAU_CACHE: dict | None = None
_DA_KIEM_TRA_FILE_MAU = False

# Danh mục mã đơn vị Quân đội nhân dân Việt Nam (dùng dự phòng ban đêm IR khi mất thông tin màu đỏ)
MA_DON_VI_QUAN_DOI = {
    "TM", "TC", "TH", "TT", "TK", "TN",
    "KA", "KB", "KC", "KD", "KV", "KP", "KK", "KT",
    "QB", "QC", "QM", "BL", "QA", "QH",
    "AA", "AB", "AC", "AD",
    "BB", "BC", "BP", "BK", "BT", "BH",
    "AT", "AV", "AN", "AX", "AM",
    "VT", "CB", "CV", "PK", "PQ",
    "HA", "HB", "HD", "HE", "HH", "PA", "PX",
}
MA_NGOAI_GIAO = {"NG", "QT", "NN", "CV"}


def la_anh_don_sac(anh_bgr: np.ndarray | None) -> bool:
    """Kiểm tra khung hình có mất sạch kênh màu (đơn sắc / hồng ngoại IR: B == G == R kể cả ở điểm sáng) hay không."""
    if anh_bgr is None or anh_bgr.size == 0 or anh_bgr.ndim < 3:
        return True
    cao = anh_bgr.shape[0]
    # Cắt bỏ 10% viền trên/dưới để tránh dòng chữ ngày giờ / logo OSD màu trên camera IR làm lệch phân vị
    vung = anh_bgr[cao // 10 : cao - cao // 10] if cao >= 40 else anh_bgr
    mau = vung[::4, ::4]
    if mau.size == 0:
        mau = vung
    chenh = np.max(mau, axis=2).astype(np.int16) - np.min(mau, axis=2).astype(np.int16)
    return float(np.percentile(chenh, 99.5)) <= 3.0


def _la_bien_ir_am_tim(loi: np.ndarray, anh_toan_canh: np.ndarray | None = None) -> bool:
    """Kiểm tra vùng lõi biển số có bị ánh sáng cận hồng ngoại (NIR 850nm không IR-Cut) làm ám tím-hồng mất sạch màu thật hay không."""
    if loi.size == 0 or loi.ndim < 3:
        return False
    # Ảnh toàn cảnh ban ngày / hầm xe đủ sáng không phải camera đêm chiếu đèn hồng ngoại
    if anh_toan_canh is not None and anh_toan_canh.size > 0 and anh_toan_canh.ndim >= 3:
        xam_toan_canh = cv2.cvtColor(anh_toan_canh[::4, ::4], cv2.COLOR_BGR2GRAY)
        if float(np.mean(xam_toan_canh)) > 65.0 or float(np.mean(xam_toan_canh < 35)) < 0.45:
            return False
    mx = np.max(loi, axis=2)
    # Bỏ điểm quá tối (nét chữ đen) và quá cháy (bão hòa 255) để đo đúng phổ tím hồng trên bề mặt biển
    mat_na = (mx >= 35) & (mx <= 248)
    pts = loi[mat_na].astype(np.float32) if int(np.sum(mat_na)) >= 15 else loi.reshape(-1, 3).astype(np.float32)
    if len(pts) == 0:
        return False
    b_tb, g_tb, r_tb = np.mean(pts, axis=0)
    rg = float(r_tb - g_tb)
    bg = float(b_tb - g_tb)
    # Đặc trưng vật lý NIR 850nm: kênh G tụt xuống thấp nhất trên toàn bộ bề mặt biển (R > G và B > G đồng thời)
    if rg < 12.0 or bg < 12.0 or bg < 0.65 * rg:
        return False
    ty_le_tim_nhe = float(np.mean((pts[:, 2] > pts[:, 1] + 4.0) & (pts[:, 0] > pts[:, 1] + 4.0)))
    ty_le_tim_manh = float(np.mean((pts[:, 2] > pts[:, 1] + 8.0) & (pts[:, 0] > pts[:, 1] + 6.0)))
    return ty_le_tim_nhe >= 0.90 and ty_le_tim_manh >= 0.82


def _cat_loi_bien_so(anh_crop: np.ndarray) -> np.ndarray:
    """Cắt vùng lõi biển số (bỏ viền) và chuẩn hóa kích thước tối đa 64x32 để trích đặc trưng cực nhanh."""
    cao, rong = anh_crop.shape[:2]
    if cao >= 12 and rong >= 20:
        loi = anh_crop[int(cao * 0.12) : int(cao * 0.88), int(rong * 0.10) : int(rong * 0.90)]
    else:
        loi = anh_crop
    if loi.size == 0:
        loi = anh_crop
    h_l, w_l = loi.shape[:2]
    if w_l > 64 or h_l > 32:
        loi = cv2.resize(loi, (min(64, w_l), min(32, h_l)), interpolation=cv2.INTER_AREA)
    return loi


def _trich_boi_canh_dau_xe(
    anh_toan_canh: np.ndarray | None,
    hop_bien: list[int] | tuple[int, ...] | None,
    gia_tri_xam_loi: float,
    l_mean_loi: float,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Lấy thống kê ánh sáng môi trường (BGR & CIE LAB) quanh đầu xe để khử ám màu đèn pha ban đêm."""
    if anh_toan_canh is not None and anh_toan_canh.size > 0 and anh_toan_canh.ndim >= 3 and hop_bien is not None and len(hop_bien) >= 4:
        h_anh, w_anh = anh_toan_canh.shape[:2]
        x1, y1, x2, y2 = [int(v) for v in hop_bien[:4]]
        w_b = x2 - x1
        h_b = y2 - y1
        if w_b > 0 and h_b > 0 and (w_b * h_b) < 0.65 * (w_anh * h_anh):
            cx1 = max(0, int(x1 - 1.5 * w_b))
            cx2 = min(w_anh, int(x2 + 1.5 * w_b))
            cy1 = max(0, int(y1 - 2.0 * h_b))
            cy2 = min(h_anh, int(y2 + 1.0 * h_b))
            vung = anh_toan_canh[cy1:cy2, cx1:cx2]
            if vung.size > 0:
                mask_vanh = np.ones((vung.shape[0], vung.shape[1]), dtype=bool)
                bx1 = max(0, x1 - cx1)
                bx2 = min(vung.shape[1], x2 - cx1)
                by1 = max(0, y1 - cy1)
                by2 = min(vung.shape[0], y2 - cy1)
                if bx2 > bx1 and by2 > by1:
                    mask_vanh[by1:by2, bx1:bx2] = False
                buoc = max(1, int(np.sqrt((vung.shape[0] * vung.shape[1]) / 450.0)))
                mau_lay = vung[::buoc, ::buoc][mask_vanh[::buoc, ::buoc]]
                if len(mau_lay) > 0:
                    max_k = np.max(mau_lay, axis=1)
                    pts_bgr = mau_lay[(max_k >= 12) & (max_k <= 242)]
                    if len(pts_bgr) >= 20:
                        pts_f = pts_bgr.astype(np.float32)
                        pts_lab = cv2.cvtColor(pts_bgr.reshape(-1, 1, 3), cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
                        return (
                            1.0,
                            np.mean(pts_f, axis=0),
                            np.mean(pts_lab, axis=0),
                            np.median(pts_lab, axis=0),
                        )

    bgr_mac_dinh = np.array([gia_tri_xam_loi, gia_tri_xam_loi, gia_tri_xam_loi], dtype=np.float32)
    lab_mac_dinh = np.array([l_mean_loi, 128.0, 128.0], dtype=np.float32)
    return 0.0, bgr_mac_dinh, lab_mac_dinh, lab_mac_dinh


def trich_dac_trung_mau_bien(
    anh_crop: np.ndarray,
    anh_toan_canh: np.ndarray | None = None,
    hop_bien: list[int] | tuple[int, ...] | None = None,
) -> np.ndarray:
    """Trích vector 54 đặc trưng quang học đa không gian màu (BGR, HSV, CIE LAB) + cân bằng trắng quanh đầu xe."""
    loi_u8 = _cat_loi_bien_so(anh_crop)
    loi_f = loi_u8.astype(np.float32)
    hsv = cv2.cvtColor(loi_u8, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(loi_u8, cv2.COLOR_BGR2LAB).astype(np.float32)
    xam = cv2.cvtColor(loi_u8, cv2.COLOR_BGR2GRAY)

    _, nhi_phan = cv2.threshold(xam, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask_sang = nhi_phan > 0
    mask_toi = ~mask_sang
    if int(np.count_nonzero(mask_sang)) < 5:
        mask_sang = np.ones_like(xam, dtype=bool)
    if int(np.count_nonzero(mask_toi)) < 5:
        mask_toi = np.ones_like(xam, dtype=bool)

    # 1. Thống kê toàn lõi biển số (13 chiều)
    bgr_loi_mean = np.mean(loi_f, axis=(0, 1))
    bgr_loi_med = np.median(loi_f, axis=(0, 1))
    lab_loi_mean = np.mean(lab, axis=(0, 1))
    s_loi = hsv[:, :, 1].astype(np.float32)
    v_loi = hsv[:, :, 2].astype(np.float32)
    h_loi = hsv[:, :, 0]

    # 2. Thống kê cụm sáng & cụm tối theo Otsu (tách nền biển vs nét chữ)
    ty_le_sang = float(np.mean(mask_sang))
    bgr_sang = np.mean(loi_f[mask_sang], axis=0)
    lab_sang = np.mean(lab[mask_sang], axis=0)
    s_sang = float(np.mean(s_loi[mask_sang]))
    s_top15 = float(np.mean(s_loi[v_loi >= np.percentile(v_loi, 85)]))

    bgr_toi = np.mean(loi_f[mask_toi], axis=0)
    lab_toi = np.mean(lab[mask_toi], axis=0)
    s_toi = float(np.mean(s_loi[mask_toi]))

    # 3. Tỷ lệ log-chromaticity và mặt nạ sắc độ HSV
    b_ch = loi_f[:, :, 0]
    g_ch = loi_f[:, :, 1]
    r_ch = loi_f[:, :, 2]
    ty_le_do = float(np.mean(((h_loi <= 3) | (h_loi >= 164)) & (s_loi >= 85) & (v_loi >= 55) & (r_ch >= g_ch * 1.45) & (b_ch >= g_ch * 0.85)))
    ty_le_vang = float(np.mean((h_loi >= 4) & (h_loi <= 38) & (s_loi >= 65) & (v_loi >= 55) & (g_ch >= b_ch * 0.95) & (r_ch >= b_ch * 1.25)))
    ty_le_xanh = float(np.mean((h_loi >= 95) & (h_loi <= 132) & (s_loi >= 70) & (v_loi >= 45)))

    # 4. Bối cảnh đầu xe & cân bằng trắng cục bộ (13 chiều)
    co_boi_canh, bgr_ctx, lab_ctx_mean, lab_ctx_med = _trich_boi_canh_dau_xe(
        anh_toan_canh,
        hop_bien,
        float(np.mean(xam)),
        float(lab_loi_mean[0]),
    )
    if co_boi_canh > 0.5:
        he_so_wb = np.clip(float(np.mean(bgr_ctx)) / np.maximum(bgr_ctx, 8.0), 0.45, 2.2)
    else:
        he_so_wb = np.ones(3, dtype=np.float32)
    loi_wb = np.clip(loi_f * he_so_wb, 0.0, 255.0).astype(np.uint8)
    lab_wb = cv2.cvtColor(loi_wb, cv2.COLOR_BGR2LAB).astype(np.float32)
    hsv_wb = cv2.cvtColor(loi_wb, cv2.COLOR_BGR2HSV)
    lab_wb_sang = np.mean(lab_wb[mask_sang], axis=0)
    s_wb_sang = float(np.mean(hsv_wb[:, :, 1][mask_sang]))
    ty_le_vang_wb = float(
        np.mean((hsv_wb[:, :, 0] >= 6) & (hsv_wb[:, :, 0] <= 38) & (hsv_wb[:, :, 1] >= 48) & (hsv_wb[:, :, 2] >= 45))
    )

    dac_trung = np.array(
        [
            # Toàn lõi (13)
            bgr_loi_mean[0] / 255.0, bgr_loi_mean[1] / 255.0, bgr_loi_mean[2] / 255.0,
            bgr_loi_med[0] / 255.0, bgr_loi_med[1] / 255.0, bgr_loi_med[2] / 255.0,
            lab_loi_mean[0] / 255.0, (lab_loi_mean[1] - 128.0) / 128.0, (lab_loi_mean[2] - 128.0) / 128.0,
            float(np.mean(s_loi)) / 255.0, float(np.mean(v_loi)) / 255.0,
            float(np.percentile(s_loi, 75)) / 255.0, float(np.percentile(s_loi, 90)) / 255.0,
            # Cụm sáng Otsu (9)
            ty_le_sang,
            bgr_sang[0] / 255.0, bgr_sang[1] / 255.0, bgr_sang[2] / 255.0,
            lab_sang[0] / 255.0, (lab_sang[1] - 128.0) / 128.0, (lab_sang[2] - 128.0) / 128.0,
            s_sang / 255.0, s_top15 / 255.0,
            # Cụm tối Otsu (8)
            bgr_toi[0] / 255.0, bgr_toi[1] / 255.0, bgr_toi[2] / 255.0,
            (lab_toi[1] - 128.0) / 128.0, (lab_toi[2] - 128.0) / 128.0,
            s_toi / 255.0,
            float(np.log((bgr_toi[0] + 5.0) / (bgr_toi[2] + 5.0))),
            float(np.log((bgr_toi[0] + 5.0) / (bgr_toi[1] + 5.0))),
            # Tỷ lệ log-chromaticity & HSV (9)
            float(np.log((bgr_loi_mean[2] + 5.0) / (bgr_loi_mean[0] + 5.0))),
            float(np.log((bgr_loi_mean[1] + 5.0) / (bgr_loi_mean[0] + 5.0))),
            float(np.log((bgr_loi_mean[2] + 5.0) / (bgr_loi_mean[1] + 5.0))),
            float(np.log((bgr_sang[2] + 5.0) / (bgr_sang[0] + 5.0))),
            float(np.log((bgr_sang[1] + 5.0) / (bgr_sang[0] + 5.0))),
            float(np.log((bgr_sang[2] + 5.0) / (bgr_sang[1] + 5.0))),
            ty_le_do, ty_le_vang, ty_le_xanh,
            # Đặc trưng chuẩn hóa bối cảnh đầu xe (15)
            co_boi_canh,
            (lab_sang[1] - lab_ctx_mean[1]) / 128.0, (lab_sang[2] - lab_ctx_mean[2]) / 128.0,
            (lab_loi_mean[1] - lab_ctx_mean[1]) / 128.0, (lab_loi_mean[2] - lab_ctx_mean[2]) / 128.0,
            (lab_sang[1] - lab_ctx_med[1]) / 128.0, (lab_sang[2] - lab_ctx_med[2]) / 128.0,
            float(np.log((bgr_sang[2] + 5.0) / (bgr_ctx[2] + 5.0)) - np.log((bgr_sang[0] + 5.0) / (bgr_ctx[0] + 5.0))),
            float(np.log((bgr_sang[1] + 5.0) / (bgr_ctx[1] + 5.0)) - np.log((bgr_sang[0] + 5.0) / (bgr_ctx[0] + 5.0))),
            (lab_wb_sang[1] - 128.0) / 128.0, (lab_wb_sang[2] - 128.0) / 128.0,
            s_wb_sang / 255.0, ty_le_vang_wb,
            lab_ctx_mean[0] / 255.0, (lab_sang[0] - lab_ctx_mean[0]) / 255.0,
        ],
        dtype=np.float32,
    )
    return np.nan_to_num(dac_trung, nan=0.0, posinf=3.0, neginf=-3.0)


def nap_bo_phan_loai_mau(buoc_nap_lai: bool = False) -> dict | None:
    """Nạp trọng số bộ phân loại màu biển số MLP siêu nhẹ (.npz) vào bộ nhớ đệm."""
    global _BO_PHAN_LOAI_MAU_CACHE, _DA_KIEM_TRA_FILE_MAU
    if _DA_KIEM_TRA_FILE_MAU and not buoc_nap_lai:
        return _BO_PHAN_LOAI_MAU_CACHE
    _DA_KIEM_TRA_FILE_MAU = True
    if not MO_HINH_MAU_BIEN.exists():
        _BO_PHAN_LOAI_MAU_CACHE = None
        return None
    try:
        with np.load(MO_HINH_MAU_BIEN, allow_pickle=False) as tep:
            _BO_PHAN_LOAI_MAU_CACHE = {
                "mean": tep["mean"].astype(np.float32),
                "std": np.maximum(tep["std"].astype(np.float32), 1e-6),
                "W1": tep["W1"].astype(np.float32),
                "b1": tep["b1"].astype(np.float32),
                "W2": tep["W2"].astype(np.float32),
                "b2": tep["b2"].astype(np.float32),
                "W3": tep["W3"].astype(np.float32),
                "b3": tep["b3"].astype(np.float32),
                "nhan_lop": [str(x) for x in tep["nhan_lop"].tolist()],
            }
    except Exception:
        _BO_PHAN_LOAI_MAU_CACHE = None
    return _BO_PHAN_LOAI_MAU_CACHE


def _suy_luan_mau_mlp(dac_trung: np.ndarray, mo_hinh: dict, loai_tru: set[str] | None = None) -> str:
    """Chạy suy luận MLP 2 lớp ẩn (SiLU) thuần NumPy (< 0.01 ms)."""
    x = (dac_trung - mo_hinh["mean"]) / mo_hinh["std"]
    z1 = x @ mo_hinh["W1"] + mo_hinh["b1"]
    h1 = z1 / (1.0 + np.exp(-np.clip(z1, -40.0, 40.0)))
    z2 = h1 @ mo_hinh["W2"] + mo_hinh["b2"]
    h2 = z2 / (1.0 + np.exp(-np.clip(z2, -40.0, 40.0)))
    logits = (h2 @ mo_hinh["W3"] + mo_hinh["b3"]).astype(np.float32)
    nhan_lop = mo_hinh["nhan_lop"]
    if loai_tru:
        for i, ten in enumerate(nhan_lop):
            if ten in loai_tru:
                logits[i] = -1e9
    return nhan_lop[int(np.argmax(logits))]


def _nhan_dien_mau_theo_quy_tac_hsv(loi: np.ndarray) -> str:
    """Bộ phân loại màu HSV dự phòng khi chưa có file trọng số MLP."""
    hsv = cv2.cvtColor(loi, cv2.COLOR_BGR2HSV)
    h = hsv[:, :, 0]
    s = hsv[:, :, 1]
    v = hsv[:, :, 2]
    b_ch = loi[:, :, 0].astype(np.float32)
    g_ch = loi[:, :, 1].astype(np.float32)
    r_ch = loi[:, :, 2].astype(np.float32)

    mask_do = ((h <= 3) | (h >= 164)) & (s >= 85) & (v >= 55) & (r_ch >= g_ch * 1.45) & (b_ch >= g_ch * 0.85)
    mask_vang = (h >= 4) & (h <= 38) & (s >= 65) & (v >= 55) & (g_ch >= b_ch * 0.95) & (r_ch >= b_ch * 1.25)
    mask_xanh = (h >= 95) & (h <= 132) & (s >= 70) & (v >= 45)

    ty_le_do = float(np.mean(mask_do))
    ty_le_vang = float(np.mean(mask_vang))
    ty_le_xanh = float(np.mean(mask_xanh))

    mau_lon_nhat = max((ty_le_do, "DO"), (ty_le_xanh, "XANH"), (ty_le_vang, "VANG"), key=lambda x: x[0])
    if mau_lon_nhat[0] >= 0.25:
        if mau_lon_nhat[1] == "DO":
            s_sang = float(np.mean(s[v >= np.percentile(v, 85)]))
            if s_sang >= 120.0 and (ty_le_vang >= 0.12 or float(np.mean(g_ch)) >= float(np.mean(b_ch))):
                return "VANG"
        return mau_lon_nhat[1]
    return "TRANG"


def nhan_dien_mau_bien_so(
    anh_crop: np.ndarray | None,
    anh_don_sac: bool | None = None,
    anh_toan_canh: np.ndarray | None = None,
    hop_bien: list[int] | tuple[int, ...] | None = None,
    dung_model: bool = True,
) -> str:
    """Nhận diện màu nền biển số: DO / XANH / VANG / TRANG / XAM_IR (ưu tiên model MLP có bối cảnh đầu xe)."""
    if anh_crop is None or anh_crop.size == 0:
        return "XAM_IR"
    if anh_don_sac is True:
        return "XAM_IR"
    loi = _cat_loi_bien_so(anh_crop)
    if loi.size == 0:
        return "XAM_IR" if anh_don_sac is None else "TRANG"

    if anh_don_sac is None:
        chenh = np.max(loi, axis=2).astype(np.int16) - np.min(loi, axis=2).astype(np.int16)
        if float(np.percentile(chenh, 99.5)) <= 3.0:
            return "XAM_IR"
    if _la_bien_ir_am_tim(loi, anh_toan_canh=anh_toan_canh):
        return "XAM_IR"

    if dung_model:
        mo_hinh = nap_bo_phan_loai_mau()
        if mo_hinh is not None:
            dac_trung = trich_dac_trung_mau_bien(anh_crop, anh_toan_canh=anh_toan_canh, hop_bien=hop_bien)
            mau_mlp = _suy_luan_mau_mlp(dac_trung, mo_hinh)
            if mau_mlp == "VANG":
                # Chặn lỗi OOD khi MLP đoán Vàng trên biển ám tím-xanh/đèn lạnh (kênh B cao hơn rõ rệt cả R lẫn G và không có điểm ảnh vàng)
                b_tb, g_tb, r_tb = (float(dac_trung[0]) * 255.0, float(dac_trung[1]) * 255.0, float(dac_trung[2]) * 255.0)
                ty_le_vang = float(dac_trung[37])
                ty_le_vang_wb = float(dac_trung[51])
                if b_tb > r_tb + 5.0 and b_tb > g_tb + 5.0 and ty_le_vang < 0.02 and ty_le_vang_wb < 0.02:
                    return "TRANG"
            return mau_mlp

    return _nhan_dien_mau_theo_quy_tac_hsv(loi)


SERI_2_CHU_OTO = {"RM", "LD", "KT", "DA", "MK", "HC", "CD"}


def hieu_chinh_mau_theo_dinh_dang(
    mau_bien: str,
    van_ban_chuan: str,
    anh_crop: np.ndarray | None = None,
    anh_toan_canh: np.ndarray | None = None,
    hop_bien: list[int] | tuple[int, ...] | None = None,
) -> str:
    """Hiệu chỉnh an toàn theo quy định biển số VN: dân sự không có Đỏ Quân đội; xe máy 9 ký tự (trừ seri 2 chữ ô tô) không có nền Vàng."""
    sach = _lam_sach_chuoi_bien_so(van_ban_chuan)
    if mau_bien == "DO" and len(sach) in (7, 8, 9) and re.match(r"^[0-9]{2}[A-Z]", sach):
        if anh_crop is not None and anh_crop.size > 0:
            mo_hinh = nap_bo_phan_loai_mau()
            if mo_hinh is not None:
                dac_trung = trich_dac_trung_mau_bien(anh_crop, anh_toan_canh=anh_toan_canh, hop_bien=hop_bien)
                mau_phu = _suy_luan_mau_mlp(dac_trung, mo_hinh, loai_tru={"DO"})
                return hieu_chinh_mau_theo_dinh_dang(mau_phu, van_ban_chuan)
        return "VANG"
    if (
        mau_bien == "VANG"
        and len(sach) == 9
        and sach[2:4] not in SERI_2_CHU_OTO
        and bool(re.match(r"^[0-9]{2}[A-Z][0-9A-Z][0-9]{5}$", sach))
    ):
        return "TRANG"
    return mau_bien


_NHAN_MAU_BIEN = {
    "TRANG": "Trắng",
    "VANG": "Vàng",
    "XANH": "Xanh",
    "DO": "Đỏ",
    "XAM_IR": "Đen trắng (IR)",
}


def dinh_dang_nhan_mau_bien(ma_mau: str | None) -> str:
    """Chuyển mã màu nội bộ sang nhãn Tiếng Việt hiển thị trên Web và Excel."""
    return _NHAN_MAU_BIEN.get(ma_mau or "", "—")


def _lam_sach_chuoi_bien_so(van_ban: str) -> str:
    """Chuyển in hoa, đổi Đ→D và loại bỏ ký tự không phải chữ/số."""
    return re.sub(r"[^A-Z0-9]", "", (van_ban or "").upper().replace("Đ", "D"))


def doc_anh_unicode(duong_dan: Path) -> np.ndarray | None:
    """Đọc ảnh BGR hỗ trợ đường dẫn có dấu tiếng Việt trên Windows."""
    if not duong_dan.exists():
        return None
    return doc_anh_tu_bytes(duong_dan.read_bytes())


def doc_anh_tu_bytes(du_lieu_bytes: bytes) -> np.ndarray | None:
    """Giải mã bytes ảnh tải lên thành ma trận BGR (trả None nếu dữ liệu rỗng/hỏng)."""
    if not du_lieu_bytes:
        return None
    return cv2.imdecode(np.frombuffer(du_lieu_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)


def _sua_sang_so(chuoi: str) -> str:
    return "".join(SANG_SO.get(c, c) for c in chuoi)


def _sua_sang_chu(chuoi: str) -> str:
    return "".join(SANG_CHU.get(c, c) for c in chuoi)


def chuan_hoa_bien_so_vn(van_ban_tho: str, mau_bien: str | None = None) -> str:
    """Chuẩn hóa định dạng và sửa nhầm ký tự cho biển số Việt Nam (dân sự, công vụ, quân đội, ngoại giao, tạm thời, rơ-moóc)."""
    s = _lam_sach_chuoi_bien_so(van_ban_tho)
    if len(s) < 6 or len(s) > 10:
        return s

    # 1. Biển Đỏ Quân đội (6 ký tự: XX-NN-NN, VD: VT-56-69, BB-42-66, TK-72-61)
    if len(s) == 6:
        tien_to = _sua_sang_chu(s[:2])
        hau_to = _sua_sang_so(s[2:])
        la_ma_qd = (
            tien_to.isalpha()
            and tien_to[0] not in SERI_KHONG_HOP_LE
            and tien_to[1] not in SERI_KHONG_HOP_LE
            and (mau_bien == "DO" or tien_to in MA_DON_VI_QUAN_DOI)
        )
        if la_ma_qd and hau_to.isdigit():
            return f"{tien_to}-{hau_to[:2]}-{hau_to[2:]}"
        return s

    # 2. Biển Trắng Ngoại giao / Nước ngoài (9-10 ký tự: 2 số tỉnh + 3 số nước + NG/QT/NN/CV + 2-3 số)
    if mau_bien not in ("DO", "XANH", "VANG") and len(s) in (9, 10):
        ma_ng = "QT" if s[5:7] == "0T" else _sua_sang_chu(s[5:7])
        if ma_ng in MA_NGOAI_GIAO:
            dau = _sua_sang_so(s[:5])
            cuoi = _sua_sang_so(s[7:])
            if dau.isdigit() and cuoi.isdigit() and int(dau[:2]) >= 11:
                return f"{dau[:2]}-{dau[2:]}-{ma_ng}-{cuoi}"

    # 3. Biển Sơ-mi Rơ-moóc RM (8-9 ký tự: 2 số tỉnh + RM + 4-5 số, VD: 51RM-1234, 51RM-012.34)
    if len(s) in (8, 9) and s[2:4] == "RM":
        ma_tinh = _sua_sang_so(s[:2])
        so_duoi = _sua_sang_so(s[4:])
        if ma_tinh.isdigit() and so_duoi.isdigit():
            return f"{ma_tinh}RM-{so_duoi[:3]}.{so_duoi[3:]}" if len(so_duoi) == 5 else f"{ma_tinh}RM-{so_duoi}"

    # 4. Biển Đăng ký Tạm thời (7-8 ký tự: T + 2 số tỉnh + 4-5 số; tránh cướp biển dân sự tỉnh 1x đọc nhầm T5A...)
    if mau_bien not in ("DO", "XANH", "VANG") and len(s) in (7, 8) and s[0] == "T" and not s[2].isalpha():
        phan_so = _sua_sang_so(s[1:])
        if phan_so.isdigit() and int(phan_so[:2]) >= 11:
            if len(phan_so) == 7:
                return f"T{phan_so[:2]}-{phan_so[2:5]}.{phan_so[5:]}"
            return f"T{phan_so[:2]}-{phan_so[2:]}"

    if len(s) < 7 or len(s) > 9:
        return s

    # 5. Biển Dân sự / Công vụ chuẩn (7-9 ký tự)
    return _chuan_hoa_dan_su_7_9(s)


def _chuan_hoa_dan_su_7_9(s: str) -> str:
    """Chuẩn hóa biển dân sự/công vụ 7-9 ký tự: NNL-NNNN, NNL-NNN.NN, NNLX-NNNN, NNLX-NNN.NN."""
    if len(s) < 7 or len(s) > 9:
        return s

    arr = list(s)
    for idx in (0, 1):
        if arr[idx] in SANG_SO:
            arr[idx] = SANG_SO[arr[idx]]
    if arr[2] in SANG_CHU:
        arr[2] = SANG_CHU[arr[2]]

    if len(arr) in (8, 9) and arr[3] in SUA_VI_TRI_3:
        arr[3] = SUA_VI_TRI_3[arr[3]]

    bat_dau_so = 3 if len(arr) == 7 else 4
    for idx in range(bat_dau_so, len(arr)):
        if arr[idx] in SANG_SO:
            arr[idx] = SANG_SO[arr[idx]]

    sach = "".join(arr)
    if len(sach) == 9:
        return f"{sach[:4]}-{sach[4:7]}.{sach[7:]}"
    if len(sach) == 8:
        if sach[3].isalpha():
            return f"{sach[:4]}-{sach[4:]}"
        return f"{sach[:3]}-{sach[3:6]}.{sach[6:]}"
    return f"{sach[:3]}-{sach[3:]}"


def _khop_dinh_dang_bien_so(sach: str, mau_bien: str | None = None) -> bool:
    """Kiểm tra chuỗi ký tự sạch có khớp một trong các định dạng biển số Việt Nam hợp lệ hay không."""
    khop_dan_su = (
        len(sach) in (7, 8, 9)
        and bool(re.match(r"^[0-9]{2}[A-Z][0-9A-Z]?[0-9]{4,5}$", sach))
        and int(sach[:2]) >= 11
        and sach[2] not in SERI_KHONG_HOP_LE
    )
    khop_quan_doi = (
        len(sach) == 6
        and bool(re.match(r"^[A-Z]{2}[0-9]{4}$", sach))
        and sach[0] not in SERI_KHONG_HOP_LE
        and sach[1] not in SERI_KHONG_HOP_LE
        and (mau_bien == "DO" or sach[:2] in MA_DON_VI_QUAN_DOI)
    )
    khop_ngoai_giao = (
        mau_bien not in ("DO", "XANH", "VANG")
        and len(sach) in (9, 10)
        and bool(re.match(r"^[0-9]{5}(?:NG|QT|NN|CV)[0-9]{2,3}$", sach))
        and int(sach[:2]) >= 11
    )
    khop_bien_tam = (
        mau_bien not in ("DO", "XANH", "VANG")
        and len(sach) in (7, 8)
        and bool(re.match(r"^T[0-9]{6,7}$", sach))
        and int(sach[1:3]) >= 11
    )
    khop_ro_mooc = (
        len(sach) in (8, 9)
        and bool(re.match(r"^[0-9]{2}RM[0-9]{4,5}$", sach))
        and int(sach[:2]) >= 11
    )
    return khop_dan_su or khop_quan_doi or khop_ngoai_giao or khop_bien_tam or khop_ro_mooc


def danh_gia_trang_thai_bien_so(
    van_ban_chuan: str,
    ocr_conf: float,
    nguong_hop_le: float = NGUONG_HOP_LE_FORMAT,
    mau_bien: str | None = None,
) -> str:
    """Đánh giá trạng thái hợp lệ định dạng biển số Việt Nam: VALID / UNCERTAIN / INVALID."""
    sach = _lam_sach_chuoi_bien_so(van_ban_chuan)
    if not sach:
        return "INVALID"

    khop_chuan = _khop_dinh_dang_bien_so(sach, mau_bien=mau_bien)
    if khop_chuan and ocr_conf >= nguong_hop_le:
        return "VALID"
    if khop_chuan or (7 <= len(sach) <= 10):
        return "UNCERTAIN"
    return "INVALID"


def trich_nhan_tu_ten_file(ten_file: str) -> str | None:
    """Tách nhãn biển số thật từ tên file dạng '<BIEN_SO>_...jpg' hoặc '<id>_..._<BIEN_SO>_...jpg'."""
    cac_phan = Path(ten_file).stem.split("_")
    for phan in cac_phan:
        sach = _lam_sach_chuoi_bien_so(phan)
        if not sach.isdigit() and _khop_dinh_dang_bien_so(sach):
            return sach
    return None


_CLAHE_CROP_TOI = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(4, 4))
_CLAHE_KHU_LOA = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(4, 4))
_BANG_GAMMA_KHU_LOA_135 = np.clip(np.power(np.arange(256, dtype=np.float32) / 255.0, 1.35) * 255.0, 0.0, 255.0).astype(np.uint8)
_BANG_GAMMA_KHU_LOA_165 = np.clip(np.power(np.arange(256, dtype=np.float32) / 255.0, 1.65) * 255.0, 0.0, 255.0).astype(np.uint8)


def nang_sang_crop_toi(crop_bgr: np.ndarray) -> tuple[np.ndarray, bool]:
    """Làm sáng và tăng tương phản vùng crop biển số bị tối đêm (< 92 độ sáng TB)."""
    if crop_bgr is None or crop_bgr.size == 0 or float(np.mean(crop_bgr)) >= 92.0:
        return crop_bgr, False
    lab = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2LAB)
    l_kenh, a_kenh, b_kenh = cv2.split(lab)
    p_thap = float(np.percentile(l_kenh, 4))
    p_cao = max(p_thap + 20.0, float(np.percentile(l_kenh, 98)))
    l_norm = np.clip((l_kenh.astype(np.float32) - p_thap) / (p_cao - p_thap), 0.0, 1.0)
    l_sang = (np.power(l_norm, 0.72) * 240.0 + 8.0).astype(np.uint8)
    l_cuoi = _CLAHE_CROP_TOI.apply(l_sang)
    return cv2.cvtColor(cv2.merge([l_cuoi, a_kenh, b_kenh]), cv2.COLOR_LAB2BGR), True


def khu_loa_bien_so(crop_bgr: np.ndarray) -> tuple[np.ndarray, bool]:
    """Khử lóa nắng / chói đèn trên vùng crop biển số (nén Gamma trước -> CLAHE nhẹ)."""
    if crop_bgr is None or crop_bgr.size == 0:
        return crop_bgr, False
    h, w = crop_bgr.shape[:2]
    yh1, yh2 = int(h * 0.12), max(int(h * 0.12) + 1, int(h * 0.88))
    xw1, xw2 = int(w * 0.10), max(int(w * 0.10) + 1, int(w * 0.90))
    loi = crop_bgr[yh1:yh2, xw1:xw2]
    if loi.size == 0:
        return crop_bgr, False

    xam = cv2.cvtColor(loi, cv2.COLOR_BGR2GRAY)
    tb_sang = float(np.mean(xam))
    ty_le_choi = float(np.mean(xam >= 235))
    if tb_sang < 178.0 and ty_le_choi < 0.28:
        return crop_bgr, False

    do_tuong_phan = float(np.std(xam))
    bang_gamma = _BANG_GAMMA_KHU_LOA_165 if (tb_sang > 205.0 or do_tuong_phan < 32.0) else _BANG_GAMMA_KHU_LOA_135
    lab = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2LAB)
    l_kenh, a_kenh, b_kenh = cv2.split(lab)
    l_gamma = cv2.LUT(l_kenh, bang_gamma)
    l_cuoi = _CLAHE_KHU_LOA.apply(l_gamma)
    return cv2.cvtColor(cv2.merge([l_cuoi, a_kenh, b_kenh]), cv2.COLOR_LAB2BGR), True


def cai_thien_anh_crop_ocr(crop_bgr: np.ndarray) -> tuple[np.ndarray, bool]:
    """Định tuyến phục hồi chất lượng ảnh crop biển số cho Retry OCR (cứu tối hoặc khử lóa)."""
    if crop_bgr is None or crop_bgr.size == 0:
        return crop_bgr, False
    if float(np.mean(crop_bgr)) < 92.0:
        return nang_sang_crop_toi(crop_bgr)
    return khu_loa_bien_so(crop_bgr)
