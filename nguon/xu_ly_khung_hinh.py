"""Luồng xử lý khung hình đơn lẻ và xử lý hàng loạt tốc độ cao (Đa luồng đọc ảnh + Batch YOLO)."""

from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time

import cv2
import numpy as np
from ultralytics import YOLO

from nguon.cau_hinh import (
    PHIEN_BAN_MO_HINH,
    TY_LE_PADDING_CROP,
)
from nguon.mo_hinh_ai import doc_ky_tu_bang_svtr26, doc_lo_ky_tu_svtr26, dung_fp16_yolo
from nguon.tien_xu_ly import (
    chuan_hoa_bien_so_vn,
    danh_gia_trang_thai_bien_so,
    dinh_dang_nhan_mau_bien,
    doc_anh_unicode,
    hieu_chinh_mau_theo_dinh_dang,
    la_anh_don_sac,
    nhan_dien_mau_bien_so,
)


_CLAHE_ANH_TOI = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
_CLAHE_CROP_TOI = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(4, 4))


def _la_anh_cat_san_bien_so(cao: int, rong: int) -> bool:
    """Kiểm tra xem ảnh đầu vào đã là ảnh cắt sát biển số (không có nền phương tiện) hay chưa."""
    return cao < 180 and rong < 360 and 0.8 <= (rong / max(1, cao)) <= 6.5


def _nang_sang_anh_toi(anh_bgr: np.ndarray) -> np.ndarray:
    """Tăng tương phản kênh L bằng CLAHE cho ảnh ban đêm thiếu sáng (giữ nguyên nếu đủ sáng)."""
    if float(np.mean(anh_bgr)) >= 95.0:
        return anh_bgr
    lab = cv2.cvtColor(anh_bgr, cv2.COLOR_BGR2LAB)
    l_kenh, a_kenh, b_kenh = cv2.split(lab)
    return cv2.cvtColor(cv2.merge([_CLAHE_ANH_TOI.apply(l_kenh), a_kenh, b_kenh]), cv2.COLOR_LAB2BGR)


def _nang_sang_crop_toi(crop_bgr: np.ndarray) -> tuple[np.ndarray, bool]:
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


def ve_hop_bien_len_anh(anh_ve: np.ndarray, hop_bien: list[int], van_ban: str, ocr_conf_01: float) -> np.ndarray:
    """Vẽ khung biển số và nhãn kết quả trực tiếp lên ảnh BGR."""
    h, w = anh_ve.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in hop_bien]
    la_toan_anh = x1 == 0 and y1 == 0 and x2 == w and y2 == h
    co_chu = 0.55 if w < 360 else 0.8
    do_day_chu = 1 if w < 360 else 2
    cv2.rectangle(anh_ve, (x1, y1), (x2, y2), (0, 230, 80), 2 if la_toan_anh else 3)
    nhan = f"{van_ban or '?'} ({ocr_conf_01 * 100:.0f}%)"
    (tw, th), _ = cv2.getTextSize(nhan, cv2.FONT_HERSHEY_SIMPLEX, co_chu, do_day_chu)
    x_nhan = max(0, min(x1, w - tw - 10))
    y_nen = y1 - th - 10 if y1 - th - 10 >= 0 else min(max(0, h - th - 10), y2 + 2)
    cv2.rectangle(anh_ve, (x_nhan, y_nen), (x_nhan + tw + 10, y_nen + th + 10), (0, 230, 80), -1)
    cv2.putText(anh_ve, nhan, (x_nhan + 5, y_nen + th + 4), cv2.FONT_HERSHEY_SIMPLEX, co_chu, (0, 0, 0), do_day_chu)
    return anh_ve


def _khoa_uu_tien_bien_chinh(muc: dict, rong_anh: int, cao_anh: int) -> tuple[float, float]:
    """Xếp hạng ưu tiên biển của phương tiện chính khi trong ảnh có từ 2 biển trở lên."""
    bac_hop_le = 2.0 if muc["format_status"] == "VALID" else (1.0 if muc["format_status"] == "UNCERTAIN" else 0.0)
    x1, y1, x2, y2 = muc["du_lieu_db"]["plate_bbox"]
    ty_le_dt = max(1e-5, ((x2 - x1) * (y2 - y1)) / max(1.0, float(rong_anh * cao_anh)))
    tam_ngang = ((x1 + x2) * 0.5) / max(1.0, float(rong_anh))
    he_so_tam = max(0.55, 1.0 - 0.60 * abs(tam_ngang - 0.5))
    diem_roi = (muc["det_conf"] * 0.01) * (muc["ocr_conf"] * 0.01) * (ty_le_dt ** 0.25) * he_so_tam
    return (bac_hop_le, diem_roi)


def xu_ly_danh_sach_anh_nhanh(
    ds_duong_dan: list[Path],
    mo_hinh_yolo: YOLO,
    bo_svtr_onnx: tuple,
    thiet_bi: str,
    nguong_conf: float,
    imgsz: int,
    bat_chuan_hoa: bool,
    kich_thuoc_lo: int = 8,
    so_luong_doc: int = 4,
    model_version: str = PHIEN_BAN_MO_HINH,
) -> Iterator[list[tuple[Path, dict]]]:
    """Xử lý hàng loạt ảnh tốc độ cao theo Phương án A:
    - 4 luồng đọc file & giải mã JPEG gối đầu (prefetch lô kế tiếp trong lúc GPU bận).
    - 1 luồng AI chạy gom lô Batch YOLO trên GPU + Batch SVTR26 ONNX trên CPU.
    """
    if not ds_duong_dan:
        return

    cac_lo_duong_dan = [
        ds_duong_dan[i : i + kich_thuoc_lo] for i in range(0, len(ds_duong_dan), kich_thuoc_lo)
    ]

    with ThreadPoolExecutor(max_workers=so_luong_doc) as pool:
        # Giao việc đọc trước lô đầu tiên trực tiếp cho 4 worker
        ds_future = [(p, pool.submit(doc_anh_unicode, p)) for p in cac_lo_duong_dan[0]]

        for idx_lo in range(len(cac_lo_duong_dan)):
            lo_tho = [(p, fut.result()) for p, fut in ds_future]
            lo_loi = [p for p, anh in lo_tho if anh is None]
            lo_hien_tai = [(p, anh) for p, anh in lo_tho if anh is not None]

            # Gối đầu: giao ngay việc đọc & giải mã lô kế tiếp trong lúc GPU xử lý lô hiện tại
            if idx_lo + 1 < len(cac_lo_duong_dan):
                ds_future = [(p, pool.submit(doc_anh_unicode, p)) for p in cac_lo_duong_dan[idx_lo + 1]]

            ket_qua_lo: list[tuple[Path, dict]] = [
                (p_loi, {"cac_ket_qua": [], "yolo_ms": 0.0, "ocr_ms": 0.0, "tong_ms": 0.0, "loi_anh": True})
                for p_loi in lo_loi
            ]

            if not lo_hien_tai:
                if ket_qua_lo:
                    yield ket_qua_lo
                continue

            # 1. Tách ảnh đã cắt sẵn biển số (đi thẳng OCR, không cắt lại bằng YOLO) và ảnh toàn cảnh
            ds_crop: list[np.ndarray] = []
            ds_meta_crop: list[tuple[int, float, list[int], bool]] = []
            ds_toan_canh: list[tuple[int, np.ndarray]] = []
            for idx_anh, (_, anh_bgr) in enumerate(lo_hien_tai):
                h, w = anh_bgr.shape[:2]
                if _la_anh_cat_san_bien_so(h, w):
                    ds_crop.append(anh_bgr)
                    ds_meta_crop.append((idx_anh, 1.0, [0, 0, w, h], False))
                else:
                    ds_toan_canh.append((idx_anh, anh_bgr))

            # 2. Batch YOLO Detect trên GPU (FP16 Tensor Cores) chỉ cho các ảnh toàn cảnh
            dung_fp16 = dung_fp16_yolo(mo_hinh_yolo, thiet_bi)
            yolo_moi_anh_ms = 0.0
            ds_can_quet_lai: list[tuple[int, np.ndarray]] = []
            if ds_toan_canh:
                t0 = time.perf_counter()
                ds_kq_yolo = mo_hinh_yolo.predict(
                    source=[cap[1] for cap in ds_toan_canh],
                    imgsz=imgsz,
                    conf=nguong_conf,
                    iou=0.5,
                    half=dung_fp16,
                    batch=len(ds_toan_canh),
                    device=thiet_bi,
                    verbose=False,
                )
                yolo_moi_anh_ms = ((time.perf_counter() - t0) * 1000.0) / len(lo_hien_tai)

                for (idx_anh, anh_bgr), kq_yolo in zip(ds_toan_canh, ds_kq_yolo):
                    h, w = anh_bgr.shape[:2]
                    if kq_yolo.boxes is None or len(kq_yolo.boxes) == 0:
                        ds_can_quet_lai.append((idx_anh, _nang_sang_anh_toi(anh_bgr)))
                        continue
                    boxes = kq_yolo.boxes.xyxy.cpu().numpy()
                    confs = kq_yolo.boxes.conf.cpu().numpy()

                    for box, det_conf in zip(boxes, confs):
                        x1, y1, x2, y2 = [int(v) for v in box]
                        px = int((x2 - x1) * TY_LE_PADDING_CROP)
                        py = int((y2 - y1) * TY_LE_PADDING_CROP)
                        anh_crop = anh_bgr[max(0, y1 - py) : min(h, y2 + py), max(0, x1 - px) : min(w, x2 + px)]
                        if anh_crop.size == 0:
                            continue
                        ds_crop.append(anh_crop)
                        ds_meta_crop.append((idx_anh, float(det_conf), [x1, y1, x2, y2], False))

            if ds_can_quet_lai:
                t_p2 = time.perf_counter()
                ds_kq_p2 = mo_hinh_yolo.predict(
                    source=[ cap_p2[1] for cap_p2 in ds_can_quet_lai ],
                    imgsz=max(imgsz, 960),
                    conf=min(nguong_conf, 0.15),
                    iou=0.5,
                    half=dung_fp16,
                    batch=len(ds_can_quet_lai),
                    device=thiet_bi,
                    verbose=False,
                )
                yolo_moi_anh_ms += ((time.perf_counter() - t_p2) * 1000.0) / len(lo_hien_tai)
                for (idx_anh, anh_p2), kq_p2 in zip(ds_can_quet_lai, ds_kq_p2):
                    if kq_p2.boxes is None or len(kq_p2.boxes) == 0:
                        continue
                    h, w = anh_p2.shape[:2]
                    for box, det_conf in zip(kq_p2.boxes.xyxy.cpu().numpy(), kq_p2.boxes.conf.cpu().numpy()):
                        x1, y1, x2, y2 = [int(v) for v in box]
                        px = int((x2 - x1) * TY_LE_PADDING_CROP)
                        py = int((y2 - y1) * TY_LE_PADDING_CROP)
                        anh_crop = anh_p2[max(0, y1 - py) : min(h, y2 + py), max(0, x1 - px) : min(w, x2 + px)]
                        if anh_crop.size == 0:
                            continue
                        ds_crop.append(anh_crop)
                        ds_meta_crop.append((idx_anh, float(det_conf), [x1, y1, x2, y2], True))

            t1 = time.perf_counter()
            ds_kq_ocr = doc_lo_ky_tu_svtr26(ds_crop, bo_svtr_onnx[0], bo_svtr_onnx[1])

            ds_don_sac = [
                None if _la_anh_cat_san_bien_so(anh_g.shape[0], anh_g.shape[1]) else la_anh_don_sac(anh_g)
                for _, anh_g in lo_hien_tai
            ]
            ds_cac_ket_qua: list[list[dict]] = [[] for _ in range(len(lo_hien_tai))]
            for anh_crop_goc, (idx_anh, det_conf, bbox_bien, la_bypass), (raw_text, ocr_conf) in zip(ds_crop, ds_meta_crop, ds_kq_ocr):
                anh_goc_khung = lo_hien_tai[idx_anh][1]
                h_goc, w_goc = anh_goc_khung.shape[:2]
                if _la_anh_cat_san_bien_so(h_goc, w_goc):
                    crop_mau = anh_crop_goc
                    anh_boi_canh, hop_boi_canh = None, None
                else:
                    if la_bypass:
                        # Ảnh quét lại lượt 2 đã qua CLAHE: cắt lại từ ảnh BGR gốc để giữ nguyên màu sắc thật
                        x1_m, y1_m, x2_m, y2_m = [int(v) for v in bbox_bien]
                        px_m = int((x2_m - x1_m) * TY_LE_PADDING_CROP)
                        py_m = int((y2_m - y1_m) * TY_LE_PADDING_CROP)
                        crop_mau = anh_goc_khung[
                            max(0, y1_m - py_m) : min(h_goc, y2_m + py_m),
                            max(0, x1_m - px_m) : min(w_goc, x2_m + px_m),
                        ]
                        if crop_mau.size == 0:
                            crop_mau = anh_crop_goc
                    else:
                        crop_mau = anh_crop_goc
                    anh_boi_canh, hop_boi_canh = anh_goc_khung, bbox_bien

                mau_bien = nhan_dien_mau_bien_so(
                    crop_mau,
                    anh_don_sac=ds_don_sac[idx_anh],
                    anh_toan_canh=anh_boi_canh,
                    hop_bien=hop_boi_canh,
                )
                text_cuoi = chuan_hoa_bien_so_vn(raw_text, mau_bien) if bat_chuan_hoa else raw_text
                trang_thai_format = danh_gia_trang_thai_bien_so(text_cuoi, ocr_conf, mau_bien=mau_bien)
                if trang_thai_format != "VALID" or ocr_conf < 0.85:
                    crop_sang, da_nang = _nang_sang_crop_toi(anh_crop_goc)
                    if da_nang:
                        raw_s, conf_s = doc_ky_tu_bang_svtr26(crop_sang, bo_svtr_onnx[0], bo_svtr_onnx[1])
                        text_s = chuan_hoa_bien_so_vn(raw_s, mau_bien) if bat_chuan_hoa else raw_s
                        tt_s = danh_gia_trang_thai_bien_so(text_s, conf_s, mau_bien=mau_bien)
                        if tt_s == "VALID" and (trang_thai_format != "VALID" or conf_s > ocr_conf):
                            raw_text, text_cuoi, ocr_conf, trang_thai_format = raw_s, text_s, conf_s, tt_s
                if la_bypass and trang_thai_format == "INVALID":
                    continue
                nhan_mau = dinh_dang_nhan_mau_bien(
                    hieu_chinh_mau_theo_dinh_dang(
                        mau_bien,
                        text_cuoi,
                        anh_crop=crop_mau,
                        anh_toan_canh=anh_boi_canh,
                        hop_bien=hop_boi_canh,
                    )
                )
                ocr_moi_crop_ms = ((time.perf_counter() - t1) * 1000.0) / max(1, len(ds_crop))
                du_lieu_db = {
                    "plate_raw": raw_text,
                    "plate_normalized": text_cuoi,
                    "plate_color": nhan_mau,
                    "format_status": trang_thai_format,
                    "det_confidence": round(float(det_conf), 4),
                    "ocr_confidence": round(float(ocr_conf), 4),
                    "det_latency_ms": round(yolo_moi_anh_ms, 2),
                    "ocr_latency_ms": round(ocr_moi_crop_ms, 2),
                    "total_latency_ms": round(yolo_moi_anh_ms + ocr_moi_crop_ms, 2),
                    "model_version": model_version,
                    "plate_bbox": bbox_bien,
                }
                ds_cac_ket_qua[idx_anh].append({
                    "raw_text": raw_text,
                    "text_chuan": text_cuoi,
                    "mau_bien": nhan_mau,
                    "format_status": trang_thai_format,
                    "det_conf": round(det_conf * 100, 1),
                    "ocr_conf": round(ocr_conf * 100, 1),
                    "du_lieu_db": du_lieu_db,
                })

            ocr_moi_crop_ms = ((time.perf_counter() - t1) * 1000.0) / max(1, len(ds_crop))
            for idx_anh, (duong_dan, anh_goc_lo) in enumerate(lo_hien_tai):
                h_lo, w_lo = anh_goc_lo.shape[:2]
                cac_ket_qua = ds_cac_ket_qua[idx_anh]
                cac_ket_qua.sort(key=lambda x: _khoa_uu_tien_bien_chinh(x, w_lo, h_lo), reverse=True)
                t_ocr_ms = ocr_moi_crop_ms * len(cac_ket_qua)
                ket_qua_lo.append((
                    duong_dan,
                    {
                        "cac_ket_qua": cac_ket_qua,
                        "anh_cat_san": _la_anh_cat_san_bien_so(h_lo, w_lo),
                        "yolo_ms": round(yolo_moi_anh_ms, 1),
                        "ocr_ms": round(t_ocr_ms, 1),
                        "tong_ms": round(yolo_moi_anh_ms + t_ocr_ms, 1),
                    },
                ))

            yield ket_qua_lo
