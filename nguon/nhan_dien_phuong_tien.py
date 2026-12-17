"""Module riêng nhận diện 4 loại phương tiện trên ảnh bằng YOLO26n (Ô tô, Xe máy, Xe buýt, Xe tải)."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

from nguon.cau_hinh import LOP_PHUONG_TIEN_COCO, MO_HINH_PHUONG_TIEN
from nguon.mo_hinh_ai import nap_mo_hinh_yolo
from nguon.tien_xu_ly import doc_anh_unicode


MAU_KHUNG_PHUONG_TIEN = {
    0: (25, 208, 255),   # Xe máy: vàng
    1: (40, 200, 60),    # Ô tô: xanh lá
    2: (60, 90, 255),    # Xe tải: đỏ cam
    3: (255, 165, 40),   # Xe khách: xanh dương
}

MAU_KHUNG_THEO_TEN = {
    "Xe máy": (25, 208, 255),
    "Ô tô": (40, 200, 60),
    "Xe tải": (60, 90, 255),
    "Xe khách": (255, 165, 40),
}


def tai_mo_hinh_phuong_tien(duong_dan: Path | str = MO_HINH_PHUONG_TIEN) -> YOLO:
    """Nạp model YOLO nhận diện 4 class phương tiện."""
    return nap_mo_hinh_yolo(str(duong_dan))


def _trich_ket_qua_yolo(
    kq_yolo,
    rong_anh: int,
    cao_anh: int,
    bang_lop: dict[int, str] | None = None,
) -> list[dict]:
    """Chuyển kết quả YOLO boxes sang danh sách dict chuẩn, sắp xếp theo độ ưu tiên kích thước & độ tin cậy."""
    if kq_yolo.boxes is None or len(kq_yolo.boxes) == 0:
        return []
    bang_map = bang_lop or LOP_PHUONG_TIEN_COCO
    xyxy_all = kq_yolo.boxes.xyxy.cpu().numpy()
    confs_all = kq_yolo.boxes.conf.cpu().numpy()
    clss_all = kq_yolo.boxes.cls.cpu().numpy().astype(int)

    ds_xe = []
    for box, conf_f, ma_lop in zip(xyxy_all, confs_all, clss_all):
        x1 = max(0, min(rong_anh, int(box[0])))
        y1 = max(0, min(cao_anh, int(box[1])))
        x2 = max(0, min(rong_anh, int(box[2])))
        y2 = max(0, min(cao_anh, int(box[3])))
        dien_tich = max(0, x2 - x1) * max(0, y2 - y1)
        if dien_tich <= 0:
            continue
        ds_xe.append({
            "ma_lop": int(ma_lop),
            "loai_xe": bang_map.get(int(ma_lop), f"Lớp {int(ma_lop)}"),
            "conf": round(float(conf_f) * 100.0, 2),
            "bbox": [x1, y1, x2, y2],
            "dien_tich": dien_tich,
        })
    ds_xe.sort(key=lambda x: (x["dien_tich"] * (x["conf"] / 100.0)), reverse=True)
    return ds_xe


def nhan_dien_phuong_tien_mot_anh(
    anh_bgr: np.ndarray,
    mo_hinh_xe: YOLO,
    thiet_bi: str = "0",
    nguong_conf: float = 0.35,
    imgsz: int = 640,
    ds_ma_lop: list[int] | None = None,
) -> dict:
    """Nhận diện 4 loại phương tiện trên 1 ảnh BGR đơn lẻ."""
    if anh_bgr is None or anh_bgr.size == 0:
        return {"cac_xe": [], "ai_ms": 0.0}
    cao, rong = anh_bgr.shape[:2]
    lop_loc = list(LOP_PHUONG_TIEN_COCO.keys()) if ds_ma_lop is None else ds_ma_lop
    t0 = time.perf_counter()
    kq = mo_hinh_xe.predict(
        source=anh_bgr,
        imgsz=imgsz,
        conf=nguong_conf,
        iou=0.5,
        classes=lop_loc,
        half=(thiet_bi != "cpu"),
        device=thiet_bi,
        verbose=False,
    )[0]
    ai_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "cac_xe": _trich_ket_qua_yolo(kq, rong, cao),
        "ai_ms": round(ai_ms, 2),
    }


def nhan_dien_phuong_tien_theo_lo(
    ds_duong_dan: list[Path],
    mo_hinh_xe: YOLO,
    thiet_bi: str = "0",
    nguong_conf: float = 0.35,
    imgsz: int = 640,
    kich_thuoc_lo: int = 16,
    so_luong_doc: int = 6,
    ds_ma_lop: list[int] | None = None,
):
    """Đọc ảnh đa luồng và suy luận Batch GPU nhận diện 4 class phương tiện cho danh sách ảnh."""
    lop_loc = list(LOP_PHUONG_TIEN_COCO.keys()) if ds_ma_lop is None else ds_ma_lop
    dung_fp16 = thiet_bi != "cpu"

    with ThreadPoolExecutor(max_workers=so_luong_doc) as bo_doc:
        for vi_tri in range(0, len(ds_duong_dan), kich_thuoc_lo):
            lo_duong_dan = ds_duong_dan[vi_tri : vi_tri + kich_thuoc_lo]
            ds_anh = list(bo_doc.map(doc_anh_unicode, lo_duong_dan))

            ds_hop_le = [(i, anh) for i, anh in enumerate(ds_anh) if anh is not None and anh.size > 0]
            ket_qua_lo = [
                (p, {"cac_xe": [], "ai_ms": 0.0, "loi_anh": True})
                for p in lo_duong_dan
            ]
            if ds_hop_le:
                t0 = time.perf_counter()
                kq_yolo_lo = mo_hinh_xe.predict(
                    source=[anh for _, anh in ds_hop_le],
                    imgsz=imgsz,
                    conf=nguong_conf,
                    iou=0.5,
                    classes=lop_loc,
                    half=dung_fp16,
                    batch=len(ds_hop_le),
                    device=thiet_bi,
                    verbose=False,
                )
                moi_anh_ms = round(((time.perf_counter() - t0) * 1000.0) / len(ds_hop_le), 2)
                for (idx_goc, anh_goc), kq_y in zip(ds_hop_le, kq_yolo_lo):
                    cao, rong = anh_goc.shape[:2]
                    ket_qua_lo[idx_goc] = (
                        lo_duong_dan[idx_goc],
                        {
                            "cac_xe": _trich_ket_qua_yolo(kq_y, rong, cao),
                            "ai_ms": moi_anh_ms,
                            "loi_anh": False,
                        },
                    )
            yield ket_qua_lo


def _tai_font_phuong_tien(co_chu: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Tải phông chữ đậm hỗ trợ đầy đủ dấu Tiếng Việt trên Windows theo cỡ chữ yêu cầu."""
    for duong_dan in (
        Path("C:/Windows/Fonts/arialbd.ttf"),
        Path("C:/Windows/Fonts/segoeuib.ttf"),
        Path("C:/Windows/Fonts/tahomabd.ttf"),
    ):
        if duong_dan.exists():
            return ImageFont.truetype(str(duong_dan), co_chu)
    return ImageFont.load_default()


def ve_hop_phuong_tien_len_anh(anh_bgr: np.ndarray, cac_xe: list[dict]) -> np.ndarray:
    """Vẽ khung bao dày, nền nhãn nổi bật và chữ Tiếng Việt to rõ kèm % độ tin cậy."""
    if not cac_xe:
        return anh_bgr.copy()

    anh_ve = anh_bgr.copy()
    cao_anh, rong_anh = anh_ve.shape[:2]
    do_day = max(3, int(round(rong_anh / 420.0)))
    co_chu = max(20, int(round(rong_anh / 46.0)))
    pad_x = max(8, co_chu // 3)
    pad_y = max(5, co_chu // 5)

    for xe in cac_xe:
        x1, y1, x2, y2 = [int(v) for v in xe["bbox"]]
        mau_bgr = MAU_KHUNG_THEO_TEN.get(xe["loai_xe"], MAU_KHUNG_PHUONG_TIEN.get(xe["ma_lop"], (0, 255, 255)))
        cv2.rectangle(anh_ve, (x1, y1), (x2, y2), mau_bgr, do_day)

    anh_pil = Image.fromarray(cv2.cvtColor(anh_ve, cv2.COLOR_BGR2RGB))
    ve = ImageDraw.Draw(anh_pil)
    font = _tai_font_phuong_tien(co_chu)

    for xe in cac_xe:
        x1, y1, x2, y2 = [int(v) for v in xe["bbox"]]
        mau_bgr = MAU_KHUNG_THEO_TEN.get(xe["loai_xe"], MAU_KHUNG_PHUONG_TIEN.get(xe["ma_lop"], (0, 255, 255)))
        mau_rgb = (mau_bgr[2], mau_bgr[1], mau_bgr[0])
        nhan = f"{xe['loai_xe']} ({xe['conf']:.1f}%)"

        hop_chu = ve.textbbox((0, 0), nhan, font=font)
        tw = hop_chu[2] - hop_chu[0]
        th = hop_chu[3] - hop_chu[1]
        rong_nen = tw + 2 * pad_x
        cao_nen = th + 2 * pad_y

        # Đặt nhãn phía trên box; nếu box chạm sát mép trên ảnh thì đặt ngay bên trong mép trên của box
        x_nen = max(0, min(x1, rong_anh - rong_nen))
        y_nen = (y1 - cao_nen - 2) if (y1 - cao_nen - 2) >= 0 else min(max(0, y1 + do_day), max(0, cao_anh - cao_nen))

        # Chọn chữ đen hoặc trắng tùy độ sáng màu nền để luôn dễ đọc nhất
        do_sang_nen = 0.299 * mau_rgb[0] + 0.587 * mau_rgb[1] + 0.114 * mau_rgb[2]
        mau_chu = (10, 10, 10) if do_sang_nen >= 140 else (255, 255, 255)

        ve.rectangle([x_nen, y_nen, x_nen + rong_nen, y_nen + cao_nen], fill=mau_rgb)
        ve.text((x_nen + pad_x - hop_chu[0], y_nen + pad_y - hop_chu[1]), nhan, font=font, fill=mau_chu)

    return cv2.cvtColor(np.asarray(anh_pil), cv2.COLOR_RGB2BGR)
