"""Giao diện Web Demo Nhận diện Biển số Xe Việt Nam (Streamlit).

Sử dụng mặc định cặp mô hình tối ưu nhất cho cả Ô tô & Xe máy:
- Phát hiện biển số: litealpr_yolov8n_eff.pt (GPU FP16)
- Đọc ký tự OCR: svtr26_hon_hop.onnx (SVTR26-Tiny Đa năng Ô tô + Xe máy)
"""

from itertools import product
import re
import sqlite3
import sys
import threading
import time
from pathlib import Path

import cv2
import pandas as pd
import streamlit as st
import torch

THU_MUC_HIEN_TAI = Path(__file__).resolve().parent
if str(THU_MUC_HIEN_TAI) not in sys.path:
    sys.path.insert(0, str(THU_MUC_HIEN_TAI))

cau_hinh_stdout = getattr(sys.stdout, "reconfigure", None)
if callable(cau_hinh_stdout):
    cau_hinh_stdout(encoding="utf-8")

from luu_csdl import doc_creation_time_video, luu_ket_qua_bien_so, luu_nhieu_ket_qua_bien_so
from nguon.cau_hinh import (
    KICH_THUOC_SVTR_THEO_TY_LE,
    LOP_PHUONG_TIEN_COCO,
    MO_HINH_DETECT,
    MO_HINH_OCR,
    MO_HINH_PHUONG_TIEN,
    NHAN_HIEN_THI_DETECT,
    NHAN_HIEN_THI_OCR,
    NHAN_HIEN_THI_PHUONG_TIEN,
    THU_MUC_GOC,
    THU_MUC_MO_HINH,
    TY_LE_PADDING_CROP,
    lay_bang_lop_phuong_tien,
)
from nguon.mo_hinh_ai import la_model_fast_plate, nap_mo_hinh_yolo, nap_svtr26_onnx
from nguon.nhan_dien_phuong_tien import ve_hop_phuong_tien_len_anh
from nguon.tien_xu_ly import doc_anh_tu_bytes, doc_anh_unicode, trich_nhan_tu_ten_file
from nguon.tra_cuu_va_stream import (
    chuan_bi_ban_ghi_luu_video,
    dinh_dang_giay_mmss,
    hien_thi_che_do_stream_rtsp,
    hien_thi_che_do_thu_muc_video,
    hien_thi_tab_tra_cuu_video,
)
from nguon.xu_ly_khung_hinh import ve_hop_bien_len_anh, xu_ly_danh_sach_anh_nhanh
from nguon.xu_ly_video_hud import (
    BoQuetVideoBatchTrucTiep,
    BoTheoDoiVideoHUD,
    _xoa_vet_tracker,
    doc_lo_video_da_luong,
)
from nguon.xuat_bao_cao import (
    _dinh_dang_thoi_gian,
    doc_bang_dap_an,
    doi_chieu_video_voi_dap_an,
    tim_file_dap_an_tu_dong,
    tra_nhan_dap_an_anh,
    xuat_file_ket_qua_rieng,
)


DUOI_ANH_HOP_LE = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
DUOI_VIDEO_HOP_LE = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


def _quet_mot_tap_anh_va_doi_chieu(
    ten_muc_hien: str,
    ds_anh: list[Path],
    bang_dap_an: dict | None,
    mo_hinh_yolo,
    bo_svtr_onnx,
    thiet_bi: str,
    nguong_conf: float,
    imgsz: int,
    bat_chuan_hoa: bool,
    phien_ban_mo_hinh: str,
    thanh_tien_do,
    tien_to_tien_do: str = "",
    mo_hinh_phuong_tien=None,
    nguong_conf_xe: float = 0.35,
    ds_ma_lop_xe: list[int] | None = None,
    bang_lop_xe: dict[int, str] | None = None,
) -> dict:
    """Chạy Batch GPU toàn bộ danh sách ảnh trong 1 mục và đối chiếu trực tiếp với bảng đáp án (.xlsx / .csv)."""
    bang_ket_qua = []
    tong_thoi_gian_ai_ms = 0.0
    so_phat_hien = 0
    so_hop_le = 0
    so_co_nhan = 0
    so_dung_nhan = 0
    so_sai_ky_tu = 0
    so_bo_sot_co_nhan = 0
    so_anh_loi = 0
    so_anh_cat_san = 0
    so_toan_canh_co_vung_bien = 0
    ds_ocr_conf = []

    t_bat_dau = time.perf_counter()
    da_xu_ly = 0
    for ket_qua_lo in xu_ly_danh_sach_anh_nhanh(
        ds_anh, mo_hinh_yolo, bo_svtr_onnx, thiet_bi,
        nguong_conf, imgsz, bat_chuan_hoa,
        kich_thuoc_lo=16, so_luong_doc=6, model_version=phien_ban_mo_hinh,
        mo_hinh_phuong_tien=mo_hinh_phuong_tien,
        nguong_conf_xe=nguong_conf_xe,
        ds_ma_lop_xe=ds_ma_lop_xe,
        bang_lop_xe=bang_lop_xe,
    ):
        for duong_dan_anh, kq in ket_qua_lo:
            da_xu_ly += 1
            tong_thoi_gian_ai_ms += kq["tong_ms"]
            anh_cat_san = bool(kq.get("anh_cat_san", False))
            so_anh_cat_san += int(anh_cat_san)
            so_anh_loi += int(bool(kq.get("loi_anh", False)))

            nhan_ten_file = trich_nhan_tu_ten_file(duong_dan_anh.name)
            nhan_that, ma_ticket = tra_nhan_dap_an_anh(duong_dan_anh, bang_dap_an, nhan_ten_file)

            if kq["cac_ket_qua"]:
                so_phat_hien += 1
                if not anh_cat_san:
                    so_toan_canh_co_vung_bien += 1
                b0 = kq["cac_ket_qua"][0]
                bien_doc = b0["text_chuan"]
                bien_doc_sach = re.sub(r"[^A-Z0-9]", "", bien_doc.upper())
                mau_bien_anh = b0.get("mau_bien", "—")
                det_conf = b0["det_conf"]
                ocr_conf = b0["ocr_conf"]
                trang_thai = b0["format_status"]
                if trang_thai == "VALID":
                    so_hop_le += 1
                du_lieu_db_anh = b0["du_lieu_db"]
                ds_ocr_conf.append(ocr_conf)
            else:
                bien_doc, bien_doc_sach, mau_bien_anh = "", "", "—"
                det_conf, ocr_conf = 0.0, 0.0
                trang_thai = "LOI_FILE_ANH" if kq.get("loi_anh") else "KHONG_THAY"
                du_lieu_db_anh = None

            if nhan_that is not None:
                so_co_nhan += 1
                if bien_doc_sach == nhan_that:
                    so_dung_nhan += 1
                    ket_luan_khop = "✅ ĐÚNG"
                elif not bien_doc_sach:
                    so_bo_sot_co_nhan += 1
                    ket_luan_khop = "❌ KHÔNG THẤY BIỂN"
                else:
                    so_sai_ky_tu += 1
                    ket_luan_khop = "❌ SAI KÝ TỰ"
            else:
                ket_luan_khop = "—"

            bang_ket_qua.append({
                "STT": da_xu_ly,
                "TICKET_ID": ma_ticket,
                "Tên file": duong_dan_anh.name,
                "Biển đáp án": nhan_that or "—",
                "Biển nhận diện": bien_doc or "(Không thấy)",
                "Biển viết liền": bien_doc_sach,
                "Màu biển": mau_bien_anh,
                "Loại phương tiện": kq.get("loai_xe_chinh", "—"),
                "Đối chiếu": ket_luan_khop,
                "Trạng thái": trang_thai,
                "Det (%)": det_conf,
                "OCR (%)": ocr_conf,
                "Thời gian (ms)": kq["tong_ms"],
                "_duong_dan": str(duong_dan_anh),
                "_du_lieu_db": du_lieu_db_anh,
                "_cac_xe": kq.get("cac_xe", []),
            })

        if da_xu_ly % 32 == 0 or da_xu_ly == len(ds_anh):
            thanh_tien_do.progress(
                min(1.0, da_xu_ly / max(1, len(ds_anh))),
                text=f"{tien_to_tien_do}Đang xử lý {da_xu_ly:,}/{len(ds_anh):,} ảnh...",
            )

    tong_thoi_gian_thuc_s = time.perf_counter() - t_bat_dau
    df_xuat = pd.DataFrame([
        {
            "STT": d["STT"],
            "TICKET_ID": d["TICKET_ID"],
            "Tên file": d["Tên file"],
            "Biển đáp án": d["Biển đáp án"],
            "Biển nhận diện": "" if d["Biển nhận diện"] == "(Không thấy)" else d["Biển nhận diện"],
            "Biển viết liền": d["Biển viết liền"],
            "Màu biển": "" if d["Màu biển"] == "—" else d["Màu biển"],
            "Loại phương tiện": "" if d["Loại phương tiện"] == "—" else d["Loại phương tiện"],
            "Đối chiếu": d["Đối chiếu"],
            "Trạng thái": d["Trạng thái"],
            "Det (%)": d["Det (%)"],
            "OCR (%)": d["OCR (%)"],
            "Thời gian AI (ms)": d["Thời gian (ms)"],
        }
        for d in bang_ket_qua
    ])

    return {
        "ten_thu_muc": ten_muc_hien,
        "ten_file_dap_an": bang_dap_an["ten_file_dap_an"] if bang_dap_an else "—",
        "bang": bang_ket_qua,
        "df_xuat": df_xuat,
        "tong_anh": len(bang_ket_qua),
        "so_phat_hien": so_phat_hien,
        "so_anh_loi": so_anh_loi,
        "so_anh_cat_san": so_anh_cat_san,
        "so_toan_canh_co_vung_bien": so_toan_canh_co_vung_bien,
        "so_hop_le": so_hop_le,
        "so_co_nhan": so_co_nhan,
        "so_dung_nhan": so_dung_nhan,
        "so_sai_ky_tu": so_sai_ky_tu,
        "so_bo_sot_co_nhan": so_bo_sot_co_nhan,
        "tong_thuc_s": tong_thoi_gian_thuc_s,
        "tong_ai_ms": tong_thoi_gian_ai_ms,
        "ocr_tb": (sum(ds_ocr_conf) / len(ds_ocr_conf)) if ds_ocr_conf else 0.0,
    }


def _doc_thong_so_video(duong_dan: str) -> dict:
    """Đọc nhanh độ phân giải, FPS và thời lượng video mà không tốn RAM nạp frame."""
    cap_tam = cv2.VideoCapture(duong_dan)
    if not cap_tam.isOpened():
        return {"hop_le": False, "rong": 0, "cao": 0, "fps": 0.0, "so_frame": 0, "thoi_luong_s": 0.0, "nhan_res": "Không rõ"}
    rong = int(cap_tam.get(cv2.CAP_PROP_FRAME_WIDTH))
    cao = int(cap_tam.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap_tam.get(cv2.CAP_PROP_FPS) or 0.0)
    so_frame = int(cap_tam.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap_tam.release()
    thoi_luong_s = (so_frame / fps) if (fps > 0 and so_frame > 0) else 0.0
    return {
        "hop_le": True,
        "rong": rong,
        "cao": cao,
        "fps": fps,
        "so_frame": so_frame,
        "thoi_luong_s": thoi_luong_s,
        "nhan_res": f"{cao}p ({rong}x{cao})",
    }

st.set_page_config(page_title="Nhận diện Biển số Xe Việt Nam", page_icon="🚘", layout="wide")
st.title("🚘 Nhận diện Biển số Xe Việt Nam (YOLO + SVTR26)")


@st.cache_resource
def tai_yolo_cache(duong_dan: str, thiet_bi_chay: str, kich_thuoc_anh: int = 640):
    import numpy as np
    mo_hinh = nap_mo_hinh_yolo(duong_dan)
    # Warmup trước kernel CUDA FP16 để lần bấm đầu tiên không bị trễ khởi tạo
    nhap = [np.zeros((kich_thuoc_anh, kich_thuoc_anh, 3), dtype=np.uint8) for _ in range(8)]
    mo_hinh.predict(
        source=nhap, imgsz=kich_thuoc_anh, conf=0.25, half=(thiet_bi_chay != "cpu"), batch=8, device=thiet_bi_chay, verbose=False
    )
    mo_hinh.predict(
        source=nhap[0], imgsz=kich_thuoc_anh, conf=0.25, half=(thiet_bi_chay != "cpu"), device=thiet_bi_chay, verbose=False
    )
    return mo_hinh


@st.cache_resource
def tai_svtr_cache(duong_dan: str):
    sess, ten_vao = nap_svtr26_onnx(duong_dan)
    import numpy as np
    if la_model_fast_plate(sess):
        for co_n in (1, 8):
            sess.run(None, {ten_vao: np.zeros((co_n, 64, 128, 3), dtype=np.uint8)})
    else:
        # Warmup đủ 4 tỷ lệ kích thước SVTR26 để ngay cả ảnh đầu tiên cũng đạt tốc độ thực tế
        for img_w, img_h in KICH_THUOC_SVTR_THEO_TY_LE:
            for co_n in (1, 8):
                sess.run(None, {ten_vao: np.zeros((co_n, 3, img_h, img_w), dtype=np.float32)})
    return sess, ten_vao


@st.cache_resource
def tai_yolo_phuong_tien_cache(duong_dan: str, thiet_bi_chay: str):
    import numpy as np
    mo_hinh = nap_mo_hinh_yolo(duong_dan)
    mo_hinh.predict(
        source=np.zeros((640, 640, 3), dtype=np.uint8),
        imgsz=640,
        conf=0.35,
        half=(thiet_bi_chay != "cpu"),
        device=thiet_bi_chay,
        verbose=False,
    )
    return mo_hinh


def hien_thi_so_sanh_model(
    ds_anh: list[Path],
    bang_dap_an: dict | None,
    duong_dap_an: str,
    ds_file_detect: list[str],
    ds_file_ocr: list[str],
    ten_detect_mac_dinh: str,
    ten_ocr_mac_dinh: str,
    thiet_bi: str,
    nguong_conf: float,
    imgsz: int,
    bat_chuan_hoa: bool,
) -> None:
    """Chạy đối chiếu nhiều cặp Detector + OCR trên cùng 1 tập ảnh ngay trên Web."""
    ds_detect = st.multiselect("Detector cần so sánh", ds_file_detect, default=[ten_detect_mac_dinh])
    ds_ocr = st.multiselect("OCR cần so sánh", ds_file_ocr, default=[ten_ocr_mac_dinh])
    cac_cap = list(product(ds_detect, ds_ocr))
    if not cac_cap:
        st.info("Chọn ít nhất một detector và một OCR.")
        return

    st.caption(
        f"{len(cac_cap):,} cặp × {len(ds_anh):,} ảnh · imgsz {imgsz} · "
        f"ngưỡng YOLO {nguong_conf:.2f} · chuẩn hóa {'bật' if bat_chuan_hoa else 'tắt'}"
    )
    khoa = (tuple(ds_anh), duong_dap_an, tuple(cac_cap), thiet_bi, nguong_conf, imgsz, bat_chuan_hoa)
    if st.button("⚖️ Chạy so sánh", type="primary"):
        thanh_tien_do = st.progress(0.0)
        bang_tong_hop = []
        chi_tiet = {}
        for i, (ten_detect, ten_ocr) in enumerate(cac_cap, 1):
            cap_model = f"{ten_detect} + {ten_ocr}"
            tien_to = f"Cặp {i}/{len(cac_cap)} · {cap_model} · "
            thanh_tien_do.progress(0.0, text=f"{tien_to}Đang nạp model...")
            dong = {"Detector": ten_detect, "OCR": ten_ocr}
            try:
                detector = tai_yolo_cache(str(THU_MUC_MO_HINH / ten_detect), thiet_bi, imgsz)
                ocr = tai_svtr_cache(str(THU_MUC_MO_HINH / ten_ocr))
                ocr_gpu = "CUDAExecutionProvider" in ocr[0].get_providers()
                kq = _quet_mot_tap_anh_va_doi_chieu(
                    "", ds_anh, bang_dap_an, detector, ocr,
                    thiet_bi, nguong_conf, imgsz, bat_chuan_hoa, cap_model, thanh_tien_do,
                    tien_to_tien_do=tien_to,
                )
            except Exception as exc:
                dong["Trạng thái"] = f"Lỗi {type(exc).__name__}: {exc}"
            else:
                so_doc_duoc = kq["tong_anh"] - kq["so_anh_loi"]
                so_toan_canh = so_doc_duoc - kq["so_anh_cat_san"]
                so_co_nhan = kq["so_co_nhan"]
                dong.update({
                    "Ảnh toàn cảnh có kết quả": f"{kq['so_toan_canh_co_vung_bien']}/{so_toan_canh}" if so_toan_canh else None,
                    "Ảnh cắt sẵn": kq["so_anh_cat_san"],
                    "Lỗi đọc ảnh": kq["so_anh_loi"],
                    "Ảnh khớp đáp án": f"{kq['so_dung_nhan']}/{so_co_nhan}" if so_co_nhan else None,
                    "Khớp đáp án (%)": round(100 * kq["so_dung_nhan"] / so_co_nhan, 2) if so_co_nhan else None,
                    "AI (ms/ảnh)": round(kq["tong_ai_ms"] / so_doc_duoc, 2) if so_doc_duoc else None,
                    "Xử lý (giây)": round(kq["tong_thuc_s"], 2),
                    "OCR chạy trên": "GPU" if ocr_gpu else "CPU",
                    "Trạng thái": "Hoàn tất",
                })
                chi_tiet[cap_model] = kq["df_xuat"]
            bang_tong_hop.append(dong)

        thanh_tien_do.empty()
        st.session_state["kq_so_sanh_model"] = (khoa, bang_tong_hop, chi_tiet)

    ket_qua = st.session_state.get("kq_so_sanh_model")
    if ket_qua and ket_qua[0] == khoa:
        _, bang_tong_hop, chi_tiet = ket_qua
        st.dataframe(pd.DataFrame(bang_tong_hop), use_container_width=True, hide_index=True)
        if chi_tiet:
            st.caption(
                "Ảnh cắt sẵn đi thẳng vào OCR. Tỷ lệ khớp dùng các ảnh có đáp án từ bảng hoặc tên file. "
                "Thời gian xử lý gồm đọc ảnh và suy luận sau khi nạp model."
            )
            cap_xem = st.selectbox("Chi tiết theo cặp model", list(chi_tiet))
            st.dataframe(chi_tiet[cap_xem], use_container_width=True, hide_index=True)


# ----------------- THANH CẤU HÌNH BÊN TRÁI -----------------
co_cuda = torch.cuda.is_available()
thiet_bi = "0" if co_cuda else "cpu"

with st.sidebar:
    st.header("⚙️ Cấu hình")

    ds_file_detect = [
        ten for ten in NHAN_HIEN_THI_DETECT
        if (THU_MUC_MO_HINH / ten).exists()
    ]
    if not ds_file_detect:
        ds_file_detect = [MO_HINH_DETECT.name]
    idx_det_mac_dinh = ds_file_detect.index(MO_HINH_DETECT.name) if MO_HINH_DETECT.name in ds_file_detect else 0

    ten_detect_chon = st.selectbox(
        "Model phát hiện biển số (GPU):",
        ds_file_detect,
        index=idx_det_mac_dinh,
        format_func=lambda ten: NHAN_HIEN_THI_DETECT.get(ten, ten),
    )
    duong_dan_detect_chon = THU_MUC_MO_HINH / ten_detect_chon

    # Quét danh sách các model OCR SVTR26 ONNX trong thư mục mo_hinh/ (bỏ qua detector & bản svtr26 gốc)
    ds_file_ocr = sorted(
        p.name for p in THU_MUC_MO_HINH.glob("*.onnx")
        if "yolo" not in p.name.lower() and "416" not in p.name.lower() and p.name != "svtr26_goc.onnx"
    )
    if not ds_file_ocr:
        ds_file_ocr = [MO_HINH_OCR.name]
    idx_mac_dinh = ds_file_ocr.index(MO_HINH_OCR.name) if MO_HINH_OCR.name in ds_file_ocr else 0

    ten_ocr_chon = st.selectbox(
        "Model OCR biển số (GPU):",
        ds_file_ocr,
        index=idx_mac_dinh,
        format_func=lambda ten: NHAN_HIEN_THI_OCR.get(ten, ten),
    )
    duong_dan_ocr_chon = THU_MUC_MO_HINH / ten_ocr_chon

    nguong_conf = st.slider("Ngưỡng tin cậy YOLO:", 0.10, 0.90, 0.25, 0.05)
    imgsz = st.select_slider("Kích thước ảnh YOLO (imgsz):", [416, 640, 960], value=640)

    st.markdown("---")
    st.subheader("🔧 Tối ưu nhận diện")
    bat_chuan_hoa = st.checkbox("Chuẩn hóa biển số VN (Ô tô + Xe máy)", value=True)

    st.markdown("---")
    st.subheader("🚗 Nhận diện & Lọc loại xe")
    ds_file_xe = [
        ten for ten in NHAN_HIEN_THI_PHUONG_TIEN
        if (THU_MUC_MO_HINH / ten).exists()
    ]
    if not ds_file_xe:
        ds_file_xe = [MO_HINH_PHUONG_TIEN.name]
    idx_xe_mac_dinh = ds_file_xe.index(MO_HINH_PHUONG_TIEN.name) if MO_HINH_PHUONG_TIEN.name in ds_file_xe else 0
    ten_xe_chon = st.selectbox(
        "Model nhận diện phương tiện (GPU):",
        ds_file_xe,
        index=idx_xe_mac_dinh,
        format_func=lambda ten: NHAN_HIEN_THI_PHUONG_TIEN.get(ten, ten),
    )
    duong_dan_xe_chon = THU_MUC_MO_HINH / ten_xe_chon
    bang_lop_xe_chon = lay_bang_lop_phuong_tien(ten_xe_chon)

    ds_ten_loai_xe = list(LOP_PHUONG_TIEN_COCO.values())
    cac_loai_xe_chon = st.multiselect(
        "Theo dõi & đọc biển các nhóm xe:",
        options=ds_ten_loai_xe,
        default=ds_ten_loai_xe,
    )
    nguong_conf_xe = st.slider("Ngưỡng tin cậy phát hiện xe:", 0.20, 0.85, 0.35, 0.05)

# ----------------- CHỌN ĐẦU VÀO: ẢNH, VIDEO/STREAM, TRA CỨU HOẶC SO SÁNH -----------------
loai_vao = st.radio(
    "Chọn chế độ:",
    ("🖼️ Ảnh", "🎬 Video / Stream", "🔍 Tra cứu BSX Video", "⚖️ So sánh model trên ảnh"),
    horizontal=True,
)
la_so_sanh_model = loai_vao == "⚖️ So sánh model trên ảnh"

if not la_so_sanh_model:
    if not duong_dan_detect_chon.exists() or not duong_dan_ocr_chon.exists():
        st.error(f"Thiếu file model bắt buộc: `{duong_dan_detect_chon}` hoặc `{duong_dan_ocr_chon}`.")
        st.stop()
    mo_hinh_yolo = tai_yolo_cache(str(duong_dan_detect_chon), thiet_bi)
    bo_svtr_onnx = tai_svtr_cache(str(duong_dan_ocr_chon))
    PHIEN_BAN_MO_HINH = f"{ten_detect_chon} + {ten_ocr_chon}"

if loai_vao in ("🖼️ Ảnh", "⚖️ So sánh model trên ảnh"):
    tm_goi_y_50 = THU_MUC_GOC / "ảnh test" / "IMAGE_PLATE_TEST_OCR" / "50"
    duong_dan_mac_dinh = str(tm_goi_y_50 if tm_goi_y_50.exists() else (THU_MUC_GOC / "du_lieu" / "anh_mau"))
    duong_dan_nhap = st.text_input(
        "Nhập đường dẫn thư mục ảnh (hoặc đường dẫn 1 file ảnh):",
        value=duong_dan_mac_dinh,
    ).strip().strip('"').strip("'")

    duong_anh_goc = Path(duong_dan_nhap)
    if not duong_dan_nhap or not duong_anh_goc.exists():
        st.warning(f"Không tìm thấy đường dẫn hợp lệ: `{duong_dan_nhap}`")
    else:
        if duong_anh_goc.is_file() and duong_anh_goc.suffix.lower() in DUOI_ANH_HOP_LE:
            thu_muc_anh_don = duong_anh_goc.parent
            ds_anh_don = [duong_anh_goc]
            ten_nhan_xuat = duong_anh_goc.stem
        elif duong_anh_goc.is_dir():
            thu_muc_anh_don = duong_anh_goc
            ds_anh_don = sorted(p for p in duong_anh_goc.rglob("*") if p.is_file() and p.suffix.lower() in DUOI_ANH_HOP_LE)
            ten_nhan_xuat = duong_anh_goc.name
        else:
            thu_muc_anh_don = duong_anh_goc
            ds_anh_don = []
            ten_nhan_xuat = "Anh"
            st.warning(f"Đường dẫn không phải thư mục hoặc file ảnh hợp lệ: `{duong_dan_nhap}`")

        if ds_anh_don:
            f_gt_tu_dong = tim_file_dap_an_tu_dong(thu_muc_anh_don)
            duong_gt_anh_nhap = st.text_input(
                "📄 File đáp án đối chiếu (.xlsx / .csv — tự động phát hiện trong thư mục, có thể sửa hoặc để trống):",
                value=str(f_gt_tu_dong) if f_gt_tu_dong else "",
                key=f"gt_anh_{thu_muc_anh_don}",
            ).strip().strip('"').strip("'")
            bang_gt_don = doc_bang_dap_an(duong_gt_anh_nhap) if duong_gt_anh_nhap else None

            ten_file_xuat_anh = f"KetQua_Anh_{ten_nhan_xuat}"
            if la_so_sanh_model:
                if bang_gt_don:
                    st.caption(f"Bảng đáp án: {bang_gt_don['ten_file_dap_an']} ({bang_gt_don['so_dong']:,} dòng)")
                hien_thi_so_sanh_model(
                    ds_anh_don, bang_gt_don, duong_gt_anh_nhap,
                    ds_file_detect, ds_file_ocr, ten_detect_chon, ten_ocr_chon,
                    thiet_bi, nguong_conf, imgsz, bat_chuan_hoa,
                )
            else:
                st.caption(f"📂 Tìm thấy **{len(ds_anh_don):,}** ảnh")

            if not la_so_sanh_model and st.button(f"🚀 Chạy xử lý ({len(ds_anh_don):,} ảnh)", type="primary"):
                mo_hinh_xe_anh = tai_yolo_phuong_tien_cache(str(duong_dan_xe_chon), thiet_bi) if duong_dan_xe_chon.exists() else None
                ds_ma_lop_xe_anh = [ma for ma, ten in bang_lop_xe_chon.items() if ten in cac_loai_xe_chon] or list(bang_lop_xe_chon.keys())
                thanh_tien_do = st.progress(0.0, text=f"Đang bắt đầu xử lý {len(ds_anh_don):,} ảnh...")
                kq_don = _quet_mot_tap_anh_va_doi_chieu(
                    ten_muc_hien=ten_nhan_xuat,
                    ds_anh=ds_anh_don,
                    bang_dap_an=bang_gt_don,
                    mo_hinh_yolo=mo_hinh_yolo,
                    bo_svtr_onnx=bo_svtr_onnx,
                    thiet_bi=thiet_bi,
                    nguong_conf=nguong_conf,
                    imgsz=imgsz,
                    bat_chuan_hoa=bat_chuan_hoa,
                    phien_ban_mo_hinh=PHIEN_BAN_MO_HINH,
                    thanh_tien_do=thanh_tien_do,
                    mo_hinh_phuong_tien=mo_hinh_xe_anh,
                    nguong_conf_xe=nguong_conf_xe,
                    ds_ma_lop_xe=ds_ma_lop_xe_anh,
                    bang_lop_xe=bang_lop_xe_chon,
                )
                thanh_tien_do.empty()

                tong_a = max(1, kq_don["tong_anh"])
                tb_ms_don = kq_don["tong_ai_ms"] / tong_a
                ty_le_det_don = (kq_don["so_phat_hien"] / tong_a) * 100.0
                so_anh_co_xe_don = sum(1 for d in kq_don.get("bang", []) if d.get("_cac_xe"))
                ty_le_xe_don = (so_anh_co_xe_don / tong_a) * 100.0
                toc_do_anh = kq_don["tong_anh"] / max(1e-6, kq_don["tong_thuc_s"])

                if kq_don["so_co_nhan"] > 0:
                    cx_chung = (kq_don["so_dung_nhan"] / kq_don["so_co_nhan"]) * 100.0
                    so_bat_co_nhan = max(1, kq_don["so_co_nhan"] - kq_don["so_bo_sot_co_nhan"])
                    cx_ocr = (kq_don["so_dung_nhan"] / so_bat_co_nhan) * 100.0
                    thong_tin_chung_anh = [
                        ("Tên mục kiểm tra", ten_nhan_xuat),
                        ("Đường dẫn dữ liệu", str(duong_anh_goc)),
                        ("Tổng số ảnh đã quét", kq_don["tong_anh"]),
                        ("File đáp án đối chiếu", kq_don["ten_file_dap_an"]),
                        ("Tổng số đáp án chuẩn", kq_don["so_co_nhan"]),
                        ("Số ảnh nhận diện ĐÚNG tuyệt đối", kq_don["so_dung_nhan"]),
                        ("Độ chính xác chung (Exact Match %)", f"{cx_chung:.2f}%"),
                        ("Tỷ lệ phát hiện biển số (%)", f"{ty_le_det_don:.2f}% ({kq_don['so_phat_hien']}/{kq_don['tong_anh']})"),
                        ("Tỷ lệ phát hiện phương tiện (%)", f"{ty_le_xe_don:.2f}% ({so_anh_co_xe_don}/{kq_don['tong_anh']})"),
                        ("Độ chính xác OCR trên biển bắt được (%)", f"{cx_ocr:.2f}%"),
                        ("Số ảnh đọc sai ký tự", kq_don["so_sai_ky_tu"]),
                        ("Số ảnh không thấy biển", kq_don["so_bo_sot_co_nhan"]),
                        ("Tổng thời gian xử lý", _dinh_dang_thoi_gian(kq_don["tong_thuc_s"])),
                        ("Tổng thời gian xử lý (giây)", round(kq_don["tong_thuc_s"], 2)),
                        ("Thời gian AI trung bình (ms/ảnh)", round(tb_ms_don, 2)),
                        ("Tốc độ xử lý trung bình", f"{toc_do_anh:.1f} ảnh/giây"),
                        ("Model sử dụng", PHIEN_BAN_MO_HINH),
                    ]
                else:
                    thong_tin_chung_anh = [
                        ("Tên mục kiểm tra", ten_nhan_xuat),
                        ("Đường dẫn dữ liệu", str(duong_anh_goc)),
                        ("Tổng số ảnh đã quét", kq_don["tong_anh"]),
                        ("Số ảnh phát hiện thấy biển", kq_don["so_phat_hien"]),
                        ("Tỷ lệ phát hiện biển số (%)", f"{ty_le_det_don:.2f}%"),
                        ("Tỷ lệ phát hiện phương tiện (%)", f"{ty_le_xe_don:.2f}% ({so_anh_co_xe_don}/{kq_don['tong_anh']})"),
                        ("Số biển hợp lệ chuẩn VN (VALID)", kq_don["so_hop_le"]),
                        ("Độ tin cậy OCR trung bình (%)", f"{kq_don['ocr_tb']:.2f}%"),
                        ("Tổng thời gian xử lý", _dinh_dang_thoi_gian(kq_don["tong_thuc_s"])),
                        ("Tổng thời gian xử lý (giây)", round(kq_don["tong_thuc_s"], 2)),
                        ("Thời gian AI trung bình (ms/ảnh)", round(tb_ms_don, 2)),
                        ("Tốc độ xử lý trung bình", f"{toc_do_anh:.1f} ảnh/giây"),
                        ("Model sử dụng", PHIEN_BAN_MO_HINH),
                    ]

                st.session_state["kq_thu_muc"] = kq_don
                st.session_state["da_luu_thu_muc"] = {}
                st.session_state["cho_luu_xlsx_anh"] = {
                    "ten_file_goc": ten_file_xuat_anh,
                    "bang_thong_tin_chung": thong_tin_chung_anh,
                    "df_chi_tiet": kq_don["df_xuat"],
                }
                st.session_state.pop("file_xlsx_anh_vua_xuat", None)
        else:
            st.warning(f"Không tìm thấy file ảnh hợp lệ nào trong `{duong_anh_goc}`.")

        if not la_so_sanh_model and "kq_thu_muc" in st.session_state:
            tk = st.session_state["kq_thu_muc"]
            tong_anh = max(1, tk["tong_anh"])
            tb_ms = tk["tong_ai_ms"] / tong_anh
            ty_le_det = (tk["so_phat_hien"] / tong_anh) * 100.0
            so_anh_co_xe = sum(1 for d in tk.get("bang", []) if d.get("_cac_xe"))
            ty_le_xe = (so_anh_co_xe / tong_anh) * 100.0

            c1, c2, c3, c4, c5 = st.columns(5)
            c1.metric("⏱️ Tổng thời gian xử lý", f"{tk['tong_thuc_s']:.2f} s", f"AI thuần: {tb_ms:.1f} ms/ảnh")
            if tk["so_co_nhan"] > 0:
                do_chinh_xac = (tk["so_dung_nhan"] / tk["so_co_nhan"]) * 100.0
                c2.metric("🎯 Độ chính xác chung", f"{do_chinh_xac:.2f}%", f"{tk['so_dung_nhan']:,}/{tk['so_co_nhan']:,} ảnh đúng")
                c3.metric("🔍 Tỷ lệ phát hiện biển", f"{ty_le_det:.1f}%", f"Không thấy: {tk.get('so_bo_sot_co_nhan', 0)}")
                so_bat_duoc_co_nhan = max(1, tk["so_co_nhan"] - tk.get("so_bo_sot_co_nhan", 0))
                ocr_cx = (tk["so_dung_nhan"] / so_bat_duoc_co_nhan) * 100.0
                c4.metric("🔤 Chính xác OCR (biển bắt được)", f"{ocr_cx:.2f}%", f"Sai ký tự: {tk.get('so_sai_ky_tu', 0)}")
            else:
                c2.metric("✅ Biển hợp lệ (VALID)", f"{tk.get('so_hop_le', 0)}/{tk['tong_anh']}", "Không có file đáp án")
                c3.metric("🔍 Tỷ lệ phát hiện biển", f"{ty_le_det:.1f}%", f"{tk['so_phat_hien']}/{tk['tong_anh']} ảnh")
                c4.metric("🔤 Độ tin cậy OCR TB", f"{tk['ocr_tb']:.1f}%")
            c5.metric(
                "🚗 Phát hiện phương tiện",
                f"{so_anh_co_xe:,}/{tk['tong_anh']:,}",
                f"{ty_le_xe:.2f}% ảnh có xe",
            )

            p_xlsx_a = Path(st.session_state["file_xlsx_anh_vua_xuat"]) if st.session_state.get("file_xlsx_anh_vua_xuat") else None
            cho_luu_anh = st.session_state.get("cho_luu_xlsx_anh")
            if (p_xlsx_a is not None and p_xlsx_a.exists()) or cho_luu_anh is not None:
                with st.container(border=True):
                    ca_trai, ca_phai = st.columns([2.2, 1.0])
                    if p_xlsx_a is not None and p_xlsx_a.exists():
                        with ca_trai:
                            st.success(
                                f"✅ Đã lưu file riêng **`{p_xlsx_a.name}`** gồm 2 Sheet (`THONG_TIN_CHUNG` & `CHI_TIET_TUNG_ANH`) tại:  \n"
                                f"`{p_xlsx_a}`"
                            )
                        with ca_phai:
                            st.download_button(
                                f"⬇️ Tải {p_xlsx_a.name}",
                                data=p_xlsx_a.read_bytes(),
                                file_name=p_xlsx_a.name,
                                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                                type="primary",
                                use_container_width=True,
                                key="nut_tai_xlsx_anh_rieng",
                            )
                    elif cho_luu_anh is not None:
                        ten_du_kien = f"{cho_luu_anh['ten_file_goc']}.xlsx"
                        with ca_trai:
                            st.info(
                                f"📄 Kết quả xử lý ảnh đã sẵn sàng. Nhấn nút bên cạnh để lưu file **`{ten_du_kien}`** "
                                f"gồm 2 Sheet (`THONG_TIN_CHUNG` & `CHI_TIET_TUNG_ANH`) vào thư mục báo cáo."
                            )
                        with ca_phai:
                            if st.button(
                                f"💾 Lưu {ten_du_kien}",
                                type="primary",
                                use_container_width=True,
                                key="nut_luu_xlsx_anh_rieng",
                            ):
                                duong_xlsx_rieng = xuat_file_ket_qua_rieng(
                                    ten_file_goc=cho_luu_anh["ten_file_goc"],
                                    ten_sheet_chi_tiet="CHI_TIET_TUNG_ANH",
                                    bang_thong_tin_chung=cho_luu_anh["bang_thong_tin_chung"],
                                    df_chi_tiet=cho_luu_anh["df_chi_tiet"],
                                )
                                st.session_state["file_xlsx_anh_vua_xuat"] = str(duong_xlsx_rieng)
                                st.rerun()

            da_luu_tm: dict[str, int] = st.session_state.setdefault("da_luu_thu_muc", {})

            with st.container(border=True):
                cl1, cl2 = st.columns([1.8, 1.2])
                with cl1:
                    pham_vi_luu = st.radio(
                        "💾 Tùy chọn lưu kết quả vào CSDL:",
                        ("Chỉ lưu biển hợp lệ (VALID)", "Lưu tất cả ảnh tìm thấy biển"),
                        horizontal=True,
                    )
                ds_ung_vien_luu = [
                    dong for dong in tk["bang"]
                    if dong.get("_du_lieu_db") is not None
                    and dong["_duong_dan"] not in da_luu_tm
                    and (pham_vi_luu != "Chỉ lưu biển hợp lệ (VALID)" or dong["Trạng thái"] == "VALID")
                ]
                with cl2:
                    if st.button(
                        f"💾 Lưu {len(ds_ung_vien_luu)} ảnh vào CSDL",
                        disabled=(len(ds_ung_vien_luu) == 0),
                        use_container_width=True,
                    ):
                        thanh_luu = st.progress(0.0, text="Đang lưu ảnh & ghi vào SQLite...")
                        tong_can_luu = len(ds_ung_vien_luu)
                        da_ghi = 0
                        try:
                            for vi_tri in range(0, tong_can_luu, 40):
                                nhom = ds_ung_vien_luu[vi_tri : vi_tri + 40]
                                lo_ghi = []
                                ds_duong_nhom = []
                                for dong in nhom:
                                    anh_g = doc_anh_unicode(Path(dong["_duong_dan"]))
                                    if anh_g is None:
                                        continue
                                    hg, wg = anh_g.shape[:2]
                                    x1, y1, x2, y2 = dong["_du_lieu_db"]["plate_bbox"]
                                    px, py = int((x2 - x1) * TY_LE_PADDING_CROP), int((y2 - y1) * TY_LE_PADDING_CROP)
                                    anh_c = anh_g[max(0, y1 - py) : min(hg, y2 + py), max(0, x1 - px) : min(wg, x2 + px)]
                                    if anh_c.size == 0:
                                        continue
                                    lo_ghi.append((dong["_du_lieu_db"], anh_g, anh_c))
                                    ds_duong_nhom.append(dong["_duong_dan"])
                                cac_id_moi = luu_nhieu_ket_qua_bien_so(lo_ghi)
                                for dd, rid in zip(ds_duong_nhom, cac_id_moi):
                                    da_luu_tm[dd] = rid
                                da_ghi += len(cac_id_moi)
                                thanh_luu.progress(min(1.0, (vi_tri + len(nhom)) / tong_can_luu), text=f"Đã lưu {da_ghi}/{tong_can_luu} ảnh...")
                        except (sqlite3.Error, OSError, ValueError, TypeError) as exc:
                            thanh_luu.empty()
                            st.error(f"Lỗi khi lưu vào CSDL: {exc}")
                        else:
                            thanh_luu.empty()
                            st.rerun()
                if da_luu_tm:
                    st.success(f"✅ Đã lưu tổng cộng **{len(da_luu_tm)}** ảnh vào CSDL.")

            df_kq = pd.DataFrame(tk["bang"])
            df_kq["Trạng thái CSDL"] = df_kq["_duong_dan"].map(
                lambda d: f"✅ ID: {da_luu_tm[d]}" if d in da_luu_tm else "—"
            )
            chi_xem_sai = st.checkbox("Chỉ lọc các ảnh nhận sai / không thấy biển", value=False)
            df_hien = df_kq[df_kq["Đối chiếu"].str.startswith("❌")] if (chi_xem_sai and tk["so_co_nhan"] > 0) else (
                df_kq[df_kq["Trạng thái"] != "VALID"] if chi_xem_sai else df_kq
            )
            df_bang_web = df_hien.head(1000) if len(df_hien) > 1000 else df_hien
            if len(df_hien) > 1000:
                st.caption(
                    f"ℹ️ Đang hiển thị **1.000/{len(df_hien)}** dòng đầu trên trình duyệt để mượt trang web "
                    f"(file Excel riêng đã lưu đầy đủ 100% cả **{len(tk['bang']):,}** ảnh)."
                )
            st.dataframe(df_bang_web.drop(columns=["_duong_dan", "_du_lieu_db", "_cac_xe"], errors="ignore"), use_container_width=True, hide_index=True)

            if not df_hien.empty:
                ds_chon_xem = df_hien["Tên file"].head(500).tolist()
                ten_xem = st.selectbox("Xem chi tiết ảnh kết quả (tối đa 500 mục đầu danh sách lọc):", ds_chon_xem)
                dong_xem = df_hien.loc[df_hien["Tên file"] == ten_xem].iloc[0]
                duong_dan_xem = dong_xem["_duong_dan"]
                anh_xem = doc_anh_unicode(Path(duong_dan_xem))
                if anh_xem is not None:
                    db_xem = dong_xem.get("_du_lieu_db")
                    cac_xe_xem = dong_xem.get("_cac_xe")
                    anh_hien_xem = (
                        ve_hop_phuong_tien_len_anh(anh_xem, cac_xe_xem)
                        if isinstance(cac_xe_xem, list) and cac_xe_xem
                        else anh_xem.copy()
                    )
                    if isinstance(db_xem, dict):
                        ve_hop_bien_len_anh(
                            anh_hien_xem,
                            db_xem["plate_bbox"],
                            db_xem["plate_normalized"],
                            float(db_xem["ocr_confidence"]),
                        )
                    st.image(cv2.cvtColor(anh_hien_xem, cv2.COLOR_BGR2RGB), caption=ten_xem, width=650)
                    st.caption(
                        f"🚗 Phương tiện: **{dong_xem.get('Loại phương tiện', '—')}** | "
                        f"🎨 Màu nền biển số: **{dong_xem.get('Màu biển', '—')}**"
                    )
                    if isinstance(db_xem, dict):
                        da_co_le = duong_dan_xem in da_luu_tm
                        if st.button(
                            f"💾 Lưu ảnh `{ten_xem}` vào CSDL",
                            key=f"luu_le_tm_{ten_xem}",
                            disabled=da_co_le,
                        ):
                            hx, wx = anh_xem.shape[:2]
                            x1, y1, x2, y2 = db_xem["plate_bbox"]
                            if x1 == 0 and y1 == 0 and x2 == wx and y2 == hx:
                                crop_le = anh_xem.copy()
                            else:
                                px = int((x2 - x1) * TY_LE_PADDING_CROP)
                                py = int((y2 - y1) * TY_LE_PADDING_CROP)
                                crop_le = anh_xem[max(0, y1 - py) : min(hx, y2 + py), max(0, x1 - px) : min(wx, x2 + px)].copy()
                            rid_le = luu_ket_qua_bien_so(db_xem, anh_xem, crop_le if crop_le.size > 0 else anh_xem)
                            if rid_le is not None:
                                da_luu_tm[duong_dan_xem] = rid_le
                                st.rerun()
                        if da_co_le:
                            st.caption(f"✅ Ảnh này đã được lưu vào CSDL (ID: {da_luu_tm[duong_dan_xem]}).")

elif loai_vao == "🔍 Tra cứu BSX Video":
    ds_ma_lop_xe_tc = [ma for ma, ten in bang_lop_xe_chon.items() if ten in cac_loai_xe_chon] or list(bang_lop_xe_chon.keys())
    mo_hinh_xe_tc = tai_yolo_phuong_tien_cache(str(duong_dan_xe_chon), thiet_bi) if duong_dan_xe_chon.exists() else None
    hien_thi_tab_tra_cuu_video(
        mo_hinh_xe=mo_hinh_xe_tc,
        mo_hinh_bien=mo_hinh_yolo,
        bo_svtr_onnx=bo_svtr_onnx,
        thiet_bi=thiet_bi,
        ds_ma_lop_xe=ds_ma_lop_xe_tc,
        nguong_conf_xe=nguong_conf_xe,
        nguong_conf_bien=nguong_conf,
        bat_chuan_hoa=bat_chuan_hoa,
        phien_ban_mo_hinh=PHIEN_BAN_MO_HINH,
    )

else:
    nguon_video_mode = st.radio(
        "Chọn nguồn Video:",
        ("📁 1 File Video", "📂 Thư mục nhiều Video", "📡 Luồng Stream (RTSP / Camera)"),
        horizontal=True,
    )
    ds_ma_lop_xe_chung = [ma for ma, ten in bang_lop_xe_chon.items() if ten in cac_loai_xe_chon]

    if nguon_video_mode != "📁 1 File Video":
        if not duong_dan_xe_chon.exists():
            st.error(f"Thiếu model phát hiện phương tiện: `{duong_dan_xe_chon}`")
            st.stop()
        if not ds_ma_lop_xe_chung:
            st.warning("Hãy chọn ít nhất 1 loại phương tiện ở thanh bên trái.")
            st.stop()
        mo_hinh_xe_chung = tai_yolo_phuong_tien_cache(str(duong_dan_xe_chon), thiet_bi)
        buoc_frame_chung = st.slider("Xử lý mỗi N frame:", 1, 10, 2, key="buoc_frame_stream_batch")
        if nguon_video_mode == "📂 Thư mục nhiều Video":
            hien_thi_che_do_thu_muc_video(
                mo_hinh_xe=mo_hinh_xe_chung,
                mo_hinh_bien=mo_hinh_yolo,
                bo_svtr_onnx=bo_svtr_onnx,
                thiet_bi=thiet_bi,
                ds_ma_lop_xe=ds_ma_lop_xe_chung,
                nguong_conf_xe=nguong_conf_xe,
                nguong_conf_bien=nguong_conf,
                buoc_frame=buoc_frame_chung,
                bat_chuan_hoa=bat_chuan_hoa,
                phien_ban_mo_hinh=PHIEN_BAN_MO_HINH,
            )
        else:
            hien_thi_che_do_stream_rtsp(
                mo_hinh_xe=mo_hinh_xe_chung,
                mo_hinh_bien=mo_hinh_yolo,
                bo_svtr_onnx=bo_svtr_onnx,
                thiet_bi=thiet_bi,
                ds_ma_lop_xe=ds_ma_lop_xe_chung,
                nguong_conf_xe=nguong_conf_xe,
                nguong_conf_bien=nguong_conf,
                buoc_frame=buoc_frame_chung,
                bat_chuan_hoa=bat_chuan_hoa,
                phien_ban_mo_hinh=PHIEN_BAN_MO_HINH,
            )
        st.stop()

    vid_goi_y_1 = THU_MUC_GOC / "ảnh test" / "10_PHUT" / "10phut_360p.mp4"
    vid_goi_y_2 = THU_MUC_GOC / "video test" / "clip_000.mp4"
    mac_dinh_vid = str(vid_goi_y_1 if vid_goi_y_1.exists() else (vid_goi_y_2 if vid_goi_y_2.exists() else ""))

    duong_vid_nhap = st.text_input(
        "Nhập đường dẫn file Video (.mp4, .avi, .mov, .mkv):",
        value=mac_dinh_vid,
    ).strip().strip('"').strip("'")

    duong_dan_video_chay: str | None = None
    ten_file_video_hien: str = "Video"
    nguon_do_dap_an_vid: Path | None = None

    if duong_vid_nhap:
        p_vid = Path(duong_vid_nhap)
        if p_vid.exists() and p_vid.is_file() and p_vid.suffix.lower() in DUOI_VIDEO_HOP_LE:
            duong_dan_video_chay = str(p_vid)
            ten_file_video_hien = p_vid.stem
            nguon_do_dap_an_vid = p_vid
        else:
            st.warning(f"Đường dẫn không tồn tại hoặc không phải file video hợp lệ: `{duong_vid_nhap}`")

    f_gt_vid_tu_dong = tim_file_dap_an_tu_dong(nguon_do_dap_an_vid) if nguon_do_dap_an_vid else None
    duong_gt_vid_nhap = st.text_input(
        "📄 File đáp án đối chiếu Video:",
        value=str(f_gt_vid_tu_dong) if f_gt_vid_tu_dong else "",
        key=f"gt_vid_{nguon_do_dap_an_vid}",
    ).strip().strip('"').strip("'")
    bang_dap_an_vid = doc_bang_dap_an(duong_gt_vid_nhap) if duong_gt_vid_nhap else None
    if bang_dap_an_vid:
        st.caption(
            f"✅ Đã nạp file đáp án Video **`{bang_dap_an_vid['ten_file_dap_an']}`**: "
            f"**{bang_dap_an_vid['so_bien_duy_nhat']:,}** biển số chuẩn qua trạm."
        )

    che_do_chay_vid = st.radio(
        "Chế độ xử lý Video:",
        (
            "🚀 Xử lý ngầm (không hiển thị hình)",
            "🖥️ Hiển thị stream",
        ),
        horizontal=True,
    )
    la_xu_ly_ngam = che_do_chay_vid.startswith("🚀")

    cv_opt1, cv_opt2 = st.columns([1.1, 1.7])
    with cv_opt1:
        buoc_frame = st.slider("Xử lý mỗi N frame (12–15 FPS chọn 1–2, 30–60 FPS chọn 3–5):", 1, 10, 2)
    with cv_opt2:
        st.write("")
        if la_xu_ly_ngam:
            giu_cat_xe_goc_rong = st.checkbox(
                "🔍 YOLO26n + ByteTrack chạy ngầm",
                value=False,
            )
            quet_nhanh_vid = False
        else:
            giu_cat_xe_goc_rong = False
            quet_nhanh_vid = st.checkbox(
                "⚡ Chỉ cập nhật hình minh họa mỗi 30 bước (giảm tải trình duyệt khi xem video dài)",
                value=False,
            )

    ds_ma_lop_xe = [ma for ma, ten in bang_lop_xe_chon.items() if ten in cac_loai_xe_chon]

    if "vid_dang_chay" not in st.session_state:
        st.session_state.vid_dang_chay = False
    if st.session_state.get("vid_duong_dan_cu") != duong_dan_video_chay:
        st.session_state["vid_duong_dan_cu"] = duong_dan_video_chay
        st.session_state["vid_vi_tri_giay"] = 0.0
        st.session_state["vid_slider_giay"] = 0
        st.session_state["vid_vua_tua"] = False
        st.session_state.pop("bo_hud_phien", None)
        st.session_state.pop("vid_ts_cache", None)
    if "vid_vi_tri_giay" not in st.session_state:
        st.session_state["vid_vi_tri_giay"] = 0.0
    if "vid_vua_tua" not in st.session_state:
        st.session_state["vid_vua_tua"] = False

    nhan_nut_chay = (
        f"🚀 Chạy ngầm `{ten_file_video_hien}`"
        if la_xu_ly_ngam
        else "▶️ Bắt đầu nhận diện HUD"
    )
    b1, b2, _ = st.columns([1.6, 1, 3.4])
    if b1.button(nhan_nut_chay, type="primary", disabled=(duong_dan_video_chay is None), use_container_width=True):
        st.session_state.vid_dang_chay = True
        st.session_state["vid_vua_tua"] = False
        st.session_state.pop("bo_hud_phien", None)
        st.session_state["ds_xe_video_cho_luu"] = []
        st.session_state["ds_xe_video_loi"] = []
        st.session_state["bien_video_da_luu"] = {}
        st.session_state.pop("thong_ke_video", None)
        st.session_state.pop("file_xlsx_vid_vua_xuat", None)
        st.session_state.pop("khoa_vid_da_xuat_xlsx", None)
    if b2.button("⏹️ Dừng", use_container_width=True):
        st.session_state.vid_dang_chay = False

    if (not la_xu_ly_ngam) and (duong_dan_video_chay is not None):
        ts_vid_tua = st.session_state.get("vid_ts_cache")
        if ts_vid_tua is None:
            ts_vid_tua = _doc_thong_so_video(duong_dan_video_chay)
            st.session_state["vid_ts_cache"] = ts_vid_tua
        tong_thoi_luong_tua = float(ts_vid_tua.get("thoi_luong_s") or 0.0)
        co_the_tua = tong_thoi_luong_tua > 0.0
        gioi_han_slider = max(1, int(tong_thoi_luong_tua)) if co_the_tua else 1

        def _khi_keo_thanh_tua(toi_da_giay: float):
            vi_tri_moi = min(max(0.0, float(st.session_state.get("vid_slider_giay", 0.0))), max(0.0, float(toi_da_giay)))
            st.session_state["vid_vi_tri_giay"] = vi_tri_moi
            st.session_state["vid_vua_tua"] = True

        def _khi_tua_nhanh(delta_giay: float | None, toi_da_giay: float):
            if delta_giay is None:
                vi_tri_moi = 0.0
            else:
                hien_tai = float(st.session_state.get("vid_vi_tri_giay", 0.0))
                vi_tri_moi = min(max(0.0, hien_tai + delta_giay), max(0.0, float(toi_da_giay)))
            st.session_state["vid_vi_tri_giay"] = vi_tri_moi
            st.session_state["vid_slider_giay"] = int(min(max(0, round(vi_tri_moi)), max(1, int(toi_da_giay))))
            st.session_state["vid_vua_tua"] = True

        vi_tri_hien = (
            min(max(0.0, float(st.session_state.get("vid_vi_tri_giay", 0.0))), tong_thoi_luong_tua)
            if co_the_tua
            else 0.0
        )
        # Đồng bộ giá trị slider trước khi dựng widget để nút nhảy giây và trạng thái dừng hiển thị đúng mốc hiện tại.
        st.session_state["vid_slider_giay"] = int(min(max(0, round(vi_tri_hien)), gioi_han_slider))

        ds_nut_tua = [
            ("⏮️ 00:00", "btn_tua_ve_dau", None),
            ("⏪ -30s", "btn_tua_lui_30", -30.0),
            ("⏪ -10s", "btn_tua_lui_10", -10.0),
            ("⏩ +10s", "btn_tua_tien_10", 10.0),
            ("⏩ +30s", "btn_tua_tien_30", 30.0),
        ]
        cac_cot_tua = st.columns(len(ds_nut_tua))
        for cot, (nhan_nut, khoa_nut, delta_giay) in zip(cac_cot_tua, ds_nut_tua):
            cot.button(
                nhan_nut,
                key=khoa_nut,
                disabled=(not co_the_tua),
                use_container_width=True,
                on_click=_khi_tua_nhanh,
                args=(delta_giay, tong_thoi_luong_tua),
            )
        st.slider(
            "⏩ Tua vị trí video (giây)",
            min_value=0,
            max_value=gioi_han_slider,
            step=1,
            key="vid_slider_giay",
            disabled=(not co_the_tua),
            on_change=_khi_keo_thanh_tua,
            args=(tong_thoi_luong_tua,),
        )
        st.caption(
            f"⏱️ Vị trí phát: **{dinh_dang_giay_mmss(vi_tri_hien)} / {dinh_dang_giay_mmss(tong_thoi_luong_tua)}**"
        )

    if (duong_dan_video_chay is not None) and st.session_state.vid_dang_chay:
        duong_mo_cap = duong_dan_video_chay

        ts_vid = _doc_thong_so_video(duong_mo_cap)
        cap = cv2.VideoCapture(duong_mo_cap)
        tong_frame_vid = ts_vid["so_frame"]

        # ----------------- NHÁNH 1: XỬ LÝ NGẦM BATCH TRỰC TIẾP (NHANH NHẤT) -----------------
        if la_xu_ly_ngam and not giu_cat_xe_goc_rong:
            bo_batch = BoQuetVideoBatchTrucTiep(chieu_rong_luu_anh=1280)
            bo_batch.dat_lai()
            co_lo_vid = 16

            t1, t2, t3, t4 = st.columns(4)
            the_det, the_ocr, the_luong, the_chot = t1.empty(), t2.empty(), t3.empty(), t4.empty()
            thanh_vid = st.progress(0.0, text="Đang khởi chạy luồng Batch GPU ngầm (không dựng giao diện)...")

            chi_so = 0
            so_lo_da_chay = 0
            tong_ai_vid_ms = 0.0
            co_dung_luong = threading.Event()
            t_bat_dau_vid = time.perf_counter()

            for chi_so_moi, lo_khung in doc_lo_video_da_luong(cap, buoc_frame=buoc_frame, co_lo=co_lo_vid, su_kien_dung=co_dung_luong):
                if not st.session_state.vid_dang_chay:
                    co_dung_luong.set()
                    break
                chi_so = chi_so_moi
                kq_lo = bo_batch.xu_ly_lo_khung_video(
                    lo_khung,
                    mo_hinh_bien=mo_hinh_yolo,
                    bo_svtr_onnx=bo_svtr_onnx,
                    thiet_bi=thiet_bi,
                    nguong_conf_bien=nguong_conf,
                    imgsz=imgsz,
                    bat_chuan_hoa=bat_chuan_hoa,
                    model_version=PHIEN_BAN_MO_HINH,
                )
                so_lo_da_chay += 1
                tong_ai_vid_ms += kq_lo["tong_ms"]

                if so_lo_da_chay == 1 or so_lo_da_chay % 4 == 0:
                    da_chay_s = time.perf_counter() - t_bat_dau_vid
                    fps_luong_thuc = chi_so / max(1e-6, da_chay_s)
                    tb_buoc = tong_ai_vid_ms / max(1, bo_batch.buoc_hien_tai)
                    the_det.metric("⚡ Batch YOLO Biển số", f"{kq_lo['bien_ms'] / max(1, kq_lo['so_buoc']):.1f} ms/bước", f"Lô {kq_lo['so_buoc']} frame")
                    the_ocr.metric("🔤 Batch SVTR26", f"{kq_lo['ocr_ms']:.1f} ms/lô")
                    the_luong.metric("🚀 Tốc độ quét video", f"{fps_luong_thuc:.1f} frame/s", f"AI TB: {tb_buoc:.1f} ms/bước")
                    the_chot.metric("🎯 Đã chốt biển số", f"{kq_lo['tong_xe_da_chot_bien']} xe")
                    if tong_frame_vid > 0:
                        con_lai_s = max(0.0, (tong_frame_vid - chi_so) / max(1e-6, fps_luong_thuc))
                        thanh_vid.progress(
                            min(1.0, chi_so / tong_frame_vid),
                            text=f"Đang quét ngầm: {chi_so:,}/{tong_frame_vid:,} frame ({chi_so * 100.0 / tong_frame_vid:.1f}%) | {fps_luong_thuc:.1f} frame/s | Ước còn: {con_lai_s:.0f}s",
                        )
                    st.session_state["ds_xe_video_cho_luu"] = bo_batch.lay_danh_sach_chot_duy_nhat(buoc_frame=buoc_frame, fps=ts_vid["fps"])
                    st.session_state["ds_xe_video_loi"] = bo_batch.lay_danh_sach_xe_chua_nhan_dien(buoc_frame=buoc_frame, fps=ts_vid["fps"])
                    st.session_state["thong_ke_video"] = {
                        "ten_video": ten_file_video_hien,
                        "cao_p": ts_vid["cao"],
                        "nhan_res": ts_vid["nhan_res"],
                        "thoi_luong_vid_s": ts_vid["thoi_luong_s"],
                        "frame_da_doc": chi_so,
                        "tong_frame_vid": tong_frame_vid,
                        "so_buoc_ai": bo_batch.buoc_hien_tai,
                        "buoc_frame": buoc_frame,
                        "tong_thuc_s": da_chay_s,
                        "tb_ai_ms": tb_buoc,
                        "che_do_mo_ta": "Ngầm Batch trực tiếp (batch=16)",
                    }
            else:
                st.session_state.vid_dang_chay = False

            co_dung_luong.set()
            cap.release()
            thanh_vid.empty()
            tong_thuc_vid_s = time.perf_counter() - t_bat_dau_vid
            st.session_state["ds_xe_video_cho_luu"] = bo_batch.lay_danh_sach_chot_duy_nhat(buoc_frame=buoc_frame, fps=ts_vid["fps"])
            st.session_state["ds_xe_video_loi"] = bo_batch.lay_danh_sach_xe_chua_nhan_dien(buoc_frame=buoc_frame, fps=ts_vid["fps"])
            st.session_state["thong_ke_video"] = {
                "ten_video": ten_file_video_hien,
                "cao_p": ts_vid["cao"],
                "nhan_res": ts_vid["nhan_res"],
                "thoi_luong_vid_s": ts_vid["thoi_luong_s"],
                "frame_da_doc": chi_so,
                "tong_frame_vid": tong_frame_vid,
                "so_buoc_ai": bo_batch.buoc_hien_tai,
                "buoc_frame": buoc_frame,
                "tong_thuc_s": tong_thuc_vid_s,
                "tb_ai_ms": tong_ai_vid_ms / max(1, bo_batch.buoc_hien_tai),
                "che_do_mo_ta": "Ngầm Batch trực tiếp (batch=16)",
            }

        # ----------------- NHÁNH 2: LUỒNG 2 TẦNG (CHẠY NGẦM GÓC RỘNG HOẶC HIỂN THỊ HUD) -----------------
        else:
            if not duong_dan_xe_chon.exists():
                cap.release()
                st.error(f"Thiếu model phát hiện phương tiện: `{duong_dan_xe_chon}`")
                st.stop()
            if not ds_ma_lop_xe:
                cap.release()
                st.warning("Hãy chọn ít nhất 1 loại phương tiện ở thanh bên trái.")
                st.stop()

            mo_hinh_xe = tai_yolo_phuong_tien_cache(str(duong_dan_xe_chon), thiet_bi)
            dang_tua_tiep = (
                (not la_xu_ly_ngam)
                and bool(st.session_state.get("vid_vua_tua", False))
                and (st.session_state.get("bo_hud_phien") is not None)
            )
            if dang_tua_tiep:
                bo_hud = st.session_state["bo_hud_phien"]
                # Xóa dấu vết đang theo dõi của tracker nhưng giữ bộ đếm ID để không trùng hồ sơ xe cũ sau khi tua.
                _xoa_vet_tracker(mo_hinh_xe)
            else:
                bo_hud = BoTheoDoiVideoHUD(chieu_rong_hien=1280, chieu_rong_hud=300, so_the_hud=4)
                bo_hud.dat_lai(mo_hinh_xe)
                if not la_xu_ly_ngam:
                    st.session_state["bo_hud_phien"] = bo_hud
            st.session_state["vid_vua_tua"] = False

            fps_chuan_vid = max(1.0, float(ts_vid["fps"] or 30.0))
            vi_tri_bd_s = 0.0 if la_xu_ly_ngam else float(st.session_state.get("vid_vi_tri_giay", 0.0))
            frame_bd = max(0, int(round(vi_tri_bd_s * fps_chuan_vid)))
            if tong_frame_vid > 0:
                frame_bd = min(frame_bd, max(0, tong_frame_vid - 1))
            if frame_bd > 0:
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_bd)

            t1, t2, t3, t4 = st.columns(4)
            the_xe, the_bien, the_fps, the_chot = t1.empty(), t2.empty(), t3.empty(), t4.empty()
            thanh_vid = st.progress(0.0, text="Đang khởi chạy luồng Video...")
            khung_vid = None if la_xu_ly_ngam else st.empty()

            chi_so = frame_bd
            so_buoc_trong_luot = 0
            da_het_video = False
            so_chot_truoc = -1
            tong_ai_vid_ms = 0.0
            t_bat_dau_vid = time.perf_counter()
            mo_ta_che_do = "Ngầm 2 tầng góc rộng" if la_xu_ly_ngam else "Hiển thị HUD trực quan"

            if la_xu_ly_ngam:
                co_dung_luong_hud = threading.Event()
                for chi_so_lo, lo_khung in doc_lo_video_da_luong(
                    cap, buoc_frame=buoc_frame, co_lo=16, su_kien_dung=co_dung_luong_hud
                ):
                    if not st.session_state.vid_dang_chay:
                        co_dung_luong_hud.set()
                        break
                    chi_so = frame_bd + chi_so_lo
                    kq_v = bo_hud.xu_ly_lo_khung_hud(
                        lo_khung,
                        mo_hinh_xe=mo_hinh_xe,
                        mo_hinh_bien=mo_hinh_yolo,
                        bo_svtr_onnx=bo_svtr_onnx,
                        thiet_bi=thiet_bi,
                        ds_ma_lop_xe=ds_ma_lop_xe,
                        nguong_conf_xe=nguong_conf_xe,
                        nguong_conf_bien=nguong_conf,
                        bat_chuan_hoa=bat_chuan_hoa,
                        model_version=PHIEN_BAN_MO_HINH,
                        giay_moi_buoc=buoc_frame / fps_chuan_vid,
                        chi_so_frame_cuoi=chi_so,
                        buoc_frame=buoc_frame,
                    )
                    tong_ai_vid_ms += kq_v["tong_ms"]
                    so_buoc_trong_luot += kq_v["so_buoc"]
                    da_chay_s = time.perf_counter() - t_bat_dau_vid
                    fps_thuc_vid = max(0, chi_so - frame_bd) / max(1e-6, da_chay_s)
                    the_xe.metric("🚗 Track Xe (ByteTrack)", f"{kq_v['xe_ms'] / max(1, kq_v['so_buoc']):.1f} ms/bước", f"Lô {kq_v['so_buoc']} frame")
                    the_bien.metric("🔤 Detect + SVTR26", f"{kq_v['bien_ocr_ms']:.1f} ms/lô")
                    the_fps.metric("🚀 Tốc độ quét video", f"{fps_thuc_vid:.1f} frame/s", f"AI: {kq_v['tong_ms'] / max(1, kq_v['so_buoc']):.1f} ms/bước")
                    the_chot.metric("🎯 Đã chốt biển số", f"{kq_v['tong_xe_da_chot_bien']} xe")
                    if tong_frame_vid > 0:
                        con_lai_s = max(0.0, (tong_frame_vid - chi_so) / max(1e-6, fps_thuc_vid))
                        moc_hien_str = dinh_dang_giay_mmss(chi_so / fps_chuan_vid)
                        tong_thoi_luong_str = dinh_dang_giay_mmss(tong_frame_vid / fps_chuan_vid)
                        thanh_vid.progress(
                            min(1.0, chi_so / tong_frame_vid),
                            text=f"{moc_hien_str} / {tong_thoi_luong_str} (Frame {chi_so:,}/{tong_frame_vid:,}) | Tốc độ luồng: {fps_thuc_vid:.1f} frame/s | Ước còn: {con_lai_s:.0f}s",
                        )
                    st.session_state["ds_xe_video_cho_luu"] = bo_hud.lay_danh_sach_chot_duy_nhat(buoc_frame=buoc_frame, fps=ts_vid["fps"])
                    st.session_state["ds_xe_video_loi"] = bo_hud.lay_danh_sach_xe_chua_nhan_dien(buoc_frame=buoc_frame, fps=ts_vid["fps"])
                    st.session_state["thong_ke_video"] = {
                        "ten_video": ten_file_video_hien,
                        "cao_p": ts_vid["cao"],
                        "nhan_res": ts_vid["nhan_res"],
                        "thoi_luong_vid_s": ts_vid["thoi_luong_s"],
                        "frame_da_doc": max(0, chi_so - frame_bd),
                        "tong_frame_vid": tong_frame_vid,
                        "so_buoc_ai": bo_hud.buoc_hien_tai,
                        "buoc_frame": buoc_frame,
                        "tong_thuc_s": da_chay_s,
                        "tb_ai_ms": tong_ai_vid_ms / max(1, so_buoc_trong_luot),
                        "che_do_mo_ta": mo_ta_che_do,
                    }
                else:
                    da_het_video = True
                    st.session_state.vid_dang_chay = False
                co_dung_luong_hud.set()
            else:
                while cap.isOpened() and st.session_state.vid_dang_chay:
                    if not cap.grab():
                        da_het_video = True
                        st.session_state.vid_dang_chay = False
                        break
                    chi_so += 1
                    if chi_so % buoc_frame != 0:
                        continue
                    ok, frame = cap.retrieve()
                    if not ok or frame is None:
                        da_het_video = True
                        st.session_state.vid_dang_chay = False
                        break

                    buoc_tiep = bo_hud.buoc_hien_tai + 1
                    can_ve_hud = (not quet_nhanh_vid) or (buoc_tiep == 1) or (buoc_tiep % 30 == 0)

                    kq_v = bo_hud.xu_ly_khung_video(
                        frame,
                        mo_hinh_xe=mo_hinh_xe,
                        mo_hinh_bien=mo_hinh_yolo,
                        bo_svtr_onnx=bo_svtr_onnx,
                        thiet_bi=thiet_bi,
                        ds_ma_lop_xe=ds_ma_lop_xe,
                        nguong_conf_xe=nguong_conf_xe,
                        nguong_conf_bien=nguong_conf,
                        bat_chuan_hoa=bat_chuan_hoa,
                        model_version=PHIEN_BAN_MO_HINH,
                        ve_hud=can_ve_hud,
                        giay_moi_buoc=buoc_frame / max(1.0, float(ts_vid["fps"] or 30.0)),
                        chi_so_frame=chi_so,
                    )
                    tong_ai_vid_ms += kq_v["tong_ms"]
                    so_buoc_trong_luot += 1
                    st.session_state["vid_vi_tri_giay"] = chi_so / fps_chuan_vid

                    if kq_v["tong_xe_da_chot_bien"] != so_chot_truoc or bo_hud.buoc_hien_tai % 20 == 0:
                        st.session_state["ds_xe_video_cho_luu"] = bo_hud.lay_danh_sach_chot_duy_nhat(buoc_frame=buoc_frame, fps=ts_vid["fps"])
                        st.session_state["ds_xe_video_loi"] = bo_hud.lay_danh_sach_xe_chua_nhan_dien(buoc_frame=buoc_frame, fps=ts_vid["fps"])
                        so_chot_truoc = kq_v["tong_xe_da_chot_bien"]
                        da_chay_s = time.perf_counter() - t_bat_dau_vid
                        st.session_state["thong_ke_video"] = {
                            "ten_video": ten_file_video_hien,
                            "cao_p": ts_vid["cao"],
                            "nhan_res": ts_vid["nhan_res"],
                            "thoi_luong_vid_s": ts_vid["thoi_luong_s"],
                            "frame_da_doc": max(0, chi_so - frame_bd),
                            "tong_frame_vid": tong_frame_vid,
                            "so_buoc_ai": bo_hud.buoc_hien_tai,
                            "buoc_frame": buoc_frame,
                            "tong_thuc_s": da_chay_s,
                            "tb_ai_ms": tong_ai_vid_ms / max(1, so_buoc_trong_luot),
                            "che_do_mo_ta": mo_ta_che_do,
                        }

                    cap_nhat_chi_so = (not quet_nhanh_vid) or can_ve_hud or (bo_hud.buoc_hien_tai % 20 == 0)
                    if cap_nhat_chi_so:
                        da_chay_s = time.perf_counter() - t_bat_dau_vid
                        fps_thuc_vid = max(0, chi_so - frame_bd) / max(1e-6, da_chay_s)
                        the_xe.metric("🚗 Track Xe (ByteTrack)", f"{kq_v['xe_ms']} ms", f"{kq_v['so_xe_khung_hinh']} xe trong hình")
                        the_bien.metric("🔤 Detect + SVTR26", f"{kq_v['bien_ocr_ms']} ms")
                        the_fps.metric("🚀 Tốc độ quét video", f"{fps_thuc_vid:.1f} frame/s", f"AI: {kq_v['tong_ms']} ms")
                        the_chot.metric("🎯 Đã chốt biển số", f"{kq_v['tong_xe_da_chot_bien']} xe")
                        if tong_frame_vid > 0:
                            con_lai_s = max(0.0, (tong_frame_vid - chi_so) / max(1e-6, fps_thuc_vid))
                            moc_hien_str = dinh_dang_giay_mmss(chi_so / fps_chuan_vid)
                            tong_thoi_luong_str = dinh_dang_giay_mmss(tong_frame_vid / fps_chuan_vid)
                            thanh_vid.progress(
                                min(1.0, chi_so / tong_frame_vid),
                                text=f"{moc_hien_str} / {tong_thoi_luong_str} (Frame {chi_so:,}/{tong_frame_vid:,}) | Tốc độ luồng: {fps_thuc_vid:.1f} frame/s | Ước còn: {con_lai_s:.0f}s",
                            )

                    if khung_vid is not None and kq_v["anh_ve"] is not None:
                        khung_vid.image(cv2.cvtColor(kq_v["anh_ve"], cv2.COLOR_BGR2RGB), use_container_width=True)

            cap.release()
            thanh_vid.empty()
            if da_het_video and (not la_xu_ly_ngam):
                st.session_state["vid_vi_tri_giay"] = 0.0
                st.session_state["vid_vua_tua"] = False
            tong_thuc_vid_s = time.perf_counter() - t_bat_dau_vid
            st.session_state["ds_xe_video_cho_luu"] = bo_hud.lay_danh_sach_chot_duy_nhat(buoc_frame=buoc_frame, fps=ts_vid["fps"])
            st.session_state["ds_xe_video_loi"] = bo_hud.lay_danh_sach_xe_chua_nhan_dien(buoc_frame=buoc_frame, fps=ts_vid["fps"])
            st.session_state["thong_ke_video"] = {
                "ten_video": ten_file_video_hien,
                "cao_p": ts_vid["cao"],
                "nhan_res": ts_vid["nhan_res"],
                "thoi_luong_vid_s": ts_vid["thoi_luong_s"],
                "frame_da_doc": max(0, chi_so - frame_bd),
                "tong_frame_vid": tong_frame_vid,
                "so_buoc_ai": bo_hud.buoc_hien_tai,
                "buoc_frame": buoc_frame,
                "tong_thuc_s": tong_thuc_vid_s,
                "tb_ai_ms": tong_ai_vid_ms / max(1, so_buoc_trong_luot),
                "che_do_mo_ta": mo_ta_che_do,
            }

    elif not st.session_state.get("ds_xe_video_cho_luu") and "thong_ke_video" not in st.session_state:
        st.info("💡 Chọn chế độ chạy và video ở trên rồi bấm nút **🚀 Chạy**.")

    ds_cho_luu: list[dict] = st.session_state.get("ds_xe_video_cho_luu", [])
    tk_vid: dict | None = st.session_state.get("thong_ke_video")

    # Tự động đối chiếu Đáp án & tự động xuất ra 1 file Excel riêng biệt (2 Sheet: THONG_TIN_CHUNG + CHI_TIET_BIEN_SO)
    if tk_vid is not None and not st.session_state.vid_dang_chay:
        tk_gt_don, df_xuat_vid_don = doi_chieu_video_voi_dap_an(ds_cho_luu, bang_dap_an_vid)
        co_gt_don = tk_gt_don.get("co_dap_an", False)
        fps_luong = tk_vid["frame_da_doc"] / max(1e-6, tk_vid["tong_thuc_s"])
        ten_file_xuat_vid = f"KetQua_Video_{tk_vid['ten_video']}"

        if co_gt_don:
            thong_tin_chung_vid = [
                ("Tên video kiểm tra", tk_vid["ten_video"]),
                ("Độ phân giải video", tk_vid["nhan_res"]),
                ("Thời lượng gốc video (phút)", round(tk_vid["thoi_luong_vid_s"] / 60.0, 2)),
                ("Chế độ xử lý", tk_vid.get("che_do_mo_ta", "Chạy ngầm")),
                ("Số frame đã đọc / Bước nhảy", f"{tk_vid['frame_da_doc']:,} frame (xử lý mỗi {tk_vid['buoc_frame']} frame -> {tk_vid['so_buoc_ai']:,} bước AI)"),
                ("File đáp án đối chiếu", tk_gt_don["ten_file_dap_an"]),
                ("Tổng số biển đáp án chuẩn", tk_gt_don["tong_dap_an"]),
                ("Số biển nhận diện ĐÚNG tuyệt đối", tk_gt_don["so_dung"]),
                ("Độ chính xác chung (Exact Match %)", f"{tk_gt_don['do_chinh_xac_pct']:.2f}%"),
                ("Tỷ lệ bắt được xe qua trạm (%)", f"{tk_gt_don['ty_le_bat_duoc_xe_pct']:.2f}%"),
                ("Số xe đọc lệch 1–2 ký tự", tk_gt_don["so_lech_ky_tu"]),
                ("Số xe bị bỏ sót", tk_gt_don["so_bo_sot"]),
                ("Tổng số biển AI chốt ra", len(ds_cho_luu)),
                ("Tổng thời gian xử lý", _dinh_dang_thoi_gian(tk_vid["tong_thuc_s"])),
                ("Tổng thời gian xử lý (giây)", round(tk_vid["tong_thuc_s"], 2)),
                ("Thời gian AI trung bình (ms/bước)", round(tk_vid["tb_ai_ms"], 2)),
                ("Tốc độ quét trung bình", f"{fps_luong:.1f} frame/giây"),
                ("Model sử dụng", PHIEN_BAN_MO_HINH),
            ]
        else:
            thong_tin_chung_vid = [
                ("Tên video kiểm tra", tk_vid["ten_video"]),
                ("Độ phân giải video", tk_vid["nhan_res"]),
                ("Thời lượng gốc video (phút)", round(tk_vid["thoi_luong_vid_s"] / 60.0, 2)),
                ("Chế độ xử lý", tk_vid.get("che_do_mo_ta", "Chạy ngầm")),
                ("Số frame đã đọc / Bước nhảy", f"{tk_vid['frame_da_doc']:,} frame (xử lý mỗi {tk_vid['buoc_frame']} frame -> {tk_vid['so_buoc_ai']:,} bước AI)"),
                ("Tổng số biển hợp lệ AI chốt ra", len(ds_cho_luu)),
                ("Tổng thời gian xử lý", _dinh_dang_thoi_gian(tk_vid["tong_thuc_s"])),
                ("Tổng thời gian xử lý (giây)", round(tk_vid["tong_thuc_s"], 2)),
                ("Thời gian AI trung bình (ms/bước)", round(tk_vid["tb_ai_ms"], 2)),
                ("Tốc độ quét trung bình", f"{fps_luong:.1f} frame/giây"),
                ("Model sử dụng", PHIEN_BAN_MO_HINH),
            ]

        khoa_da_xuat = (tk_vid["ten_video"], tk_vid["frame_da_doc"], duong_gt_vid_nhap)
        if st.session_state.get("khoa_vid_da_xuat_xlsx") != khoa_da_xuat:
            st.session_state.pop("file_xlsx_vid_vua_xuat", None)
            st.session_state["khoa_vid_da_xuat_xlsx"] = khoa_da_xuat

        if co_gt_don:
            mv1, mv2, mv3, mv4 = st.columns(4)
            mv1.metric("⏱️ Tổng thời gian xử lý", f"{tk_vid['tong_thuc_s']:.2f} s", f"Tốc độ: {fps_luong:.1f} frame/s")
            mv2.metric(
                "🎯 Độ chính xác chung",
                f"{tk_gt_don['do_chinh_xac_pct']:.2f}%",
                f"{tk_gt_don['so_dung']}/{tk_gt_don['tong_dap_an']} xe chuẩn",
            )
            mv3.metric(
                "🔍 Tỷ lệ bắt được xe qua trạm",
                f"{tk_gt_don['ty_le_bat_duoc_xe_pct']:.2f}%",
                f"Bỏ sót: {tk_gt_don['so_bo_sot']} xe",
            )
            mv4.metric("⚠️ Đọc lệch 1–2 ký tự", f"{tk_gt_don['so_lech_ky_tu']} xe", f"Đáp án: {tk_gt_don['ten_file_dap_an']}")
        else:
            mv1, mv2, mv3 = st.columns(3)
            mv1.metric("⏱️ Tổng thời gian xử lý", f"{tk_vid['tong_thuc_s']:.2f} s", f"Tốc độ: {fps_luong:.1f} frame/s")
            mv2.metric("⚡ Thời gian AI TB", f"{tk_vid['tb_ai_ms']:.1f} ms/bước")
            mv3.metric("🎯 Tổng số biển chốt", f"{len(ds_cho_luu)} biển")

        p_xlsx_v = Path(st.session_state["file_xlsx_vid_vua_xuat"]) if st.session_state.get("file_xlsx_vid_vua_xuat") else None
        with st.container(border=True):
            cv_trai, cv_phai = st.columns([2.2, 1.0])
            if p_xlsx_v is not None and p_xlsx_v.exists():
                with cv_trai:
                    st.success(
                        f"✅ Đã lưu file riêng **`{p_xlsx_v.name}`** gồm 2 Sheet (`THONG_TIN_CHUNG` & `CHI_TIET_BIEN_SO`) tại:  \n"
                        f"`{p_xlsx_v}`"
                    )
                with cv_phai:
                    st.download_button(
                        f"⬇️ Tải {p_xlsx_v.name}",
                        data=p_xlsx_v.read_bytes(),
                        file_name=p_xlsx_v.name,
                        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                        type="primary",
                        use_container_width=True,
                        key="nut_tai_xlsx_vid_rieng",
                    )
            else:
                ten_vid_xlsx = f"{ten_file_xuat_vid}.xlsx"
                with cv_trai:
                    st.info(
                        f"📄 Kết quả Video đã sẵn sàng. Nhấn nút bên cạnh để lưu file **`{ten_vid_xlsx}`** "
                        f"gồm 2 Sheet (`THONG_TIN_CHUNG` & `CHI_TIET_BIEN_SO`) vào thư mục báo cáo."
                    )
                with cv_phai:
                    if st.button(
                        f"💾 Lưu {ten_vid_xlsx}",
                        type="primary",
                        use_container_width=True,
                        key="nut_luu_xlsx_vid_rieng",
                    ):
                        duong_xlsx_vid_rieng = xuat_file_ket_qua_rieng(
                            ten_file_goc=ten_file_xuat_vid,
                            ten_sheet_chi_tiet="CHI_TIET_BIEN_SO",
                            bang_thong_tin_chung=thong_tin_chung_vid,
                            df_chi_tiet=df_xuat_vid_don,
                        )
                        st.session_state["file_xlsx_vid_vua_xuat"] = str(duong_xlsx_vid_rieng)
                        st.rerun()
            if co_gt_don:
                with st.expander(f"📋 Xem bảng đối chiếu chi tiết từng xe với `{tk_gt_don['ten_file_dap_an']}` ({len(df_xuat_vid_don)} dòng)"):
                    st.dataframe(df_xuat_vid_don, use_container_width=True, hide_index=True)

    if ds_cho_luu:
        st.subheader(f"📋 Danh sách {len(ds_cho_luu)} phương tiện nhận diện từ video (Xem trước & Chọn lưu CSDL)")
        bien_da_luu_vid: dict[str, int] = st.session_state.setdefault("bien_video_da_luu", {})

        df_vid = pd.DataFrame([
            {
                "Chọn lưu": (muc["bien_so"] not in bien_da_luu_vid),
                "Mã xe (#ID)": muc["nhan_id"],
                "Loại xe": muc["loai_xe"],
                "Biển số chốt": muc["bien_so"],
                "Màu biển": muc.get("mau_bien", "—"),
                "Thời gian (MM:SS)": muc.get("thoi_gian_hien", "—"),
                "Độ tin cậy OCR (%)": muc["ocr_phan_tram"],
                "Số lần xác nhận": muc["so_lan_xac_nhan"],
                "Trạng thái CSDL": (
                    f"✅ Đã lưu (ID: {bien_da_luu_vid[muc['bien_so']]})"
                    if muc["bien_so"] in bien_da_luu_vid
                    else "⏳ Chờ lưu"
                ),
            }
            for muc in ds_cho_luu
        ])

        df_sua = st.data_editor(
            df_vid,
            disabled=["Mã xe (#ID)", "Loại xe", "Biển số chốt", "Màu biển", "Thời gian (MM:SS)", "Độ tin cậy OCR (%)", "Số lần xác nhận", "Trạng thái CSDL"],
            use_container_width=True,
            hide_index=True,
            key="bang_chon_luu_video",
        )

        ds_bien_duoc_tich = [
            hang["Biển số chốt"]
            for _, hang in df_sua.iterrows()
            if bool(hang["Chọn lưu"]) and hang["Biển số chốt"] not in bien_da_luu_vid
        ]

        cv1, cv2_col = st.columns([1.4, 2.0])
        with cv1:
            if st.button(
                f"💾 Lưu {len(ds_bien_duoc_tich)} phương tiện đã chọn vào CSDL",
                type="primary",
                disabled=(len(ds_bien_duoc_tich) == 0),
                use_container_width=True,
            ):
                map_muc = {m["bien_so"]: m for m in ds_cho_luu}
                ds_muc_luu = [map_muc[bs] for bs in ds_bien_duoc_tich if bs in map_muc]
                p_vid_hien_tai = Path(duong_dan_video_chay) if duong_dan_video_chay else None
                creation_dt = doc_creation_time_video(p_vid_hien_tai) if p_vid_hien_tai else None
                lo_luu_vid = chuan_bi_ban_ghi_luu_video(
                    ds_muc_luu,
                    source_type="video",
                    video_name=p_vid_hien_tai.name if p_vid_hien_tai else ten_file_video_hien,
                    video_path=str(p_vid_hien_tai) if p_vid_hien_tai else "",
                    thoi_gian_bat_dau_video=creation_dt,
                )
                try:
                    ds_id_vid = luu_nhieu_ket_qua_bien_so(lo_luu_vid)
                except (sqlite3.Error, OSError, ValueError, TypeError) as exc:
                    st.error(f"Chưa lưu được danh sách video vào CSDL: {exc}")
                else:
                    for bs, rid in zip(ds_bien_duoc_tich, ds_id_vid):
                        bien_da_luu_vid[bs] = rid
                    st.rerun()
        with cv2_col:
            if bien_da_luu_vid:
                st.success(f"✅ Đã lưu **{len(bien_da_luu_vid)}/{len(ds_cho_luu)}** phương tiện của video này vào CSDL!")

        with st.expander("🔍 Xem trước ảnh Crop & Toàn cảnh (Lần đầu / Tốt nhất / Lần cuối) của phương tiện"):
            bien_xem_vid = st.selectbox("Chọn biển số muốn kiểm tra:", [m["bien_so"] for m in ds_cho_luu])
            muc_xem = next(m for m in ds_cho_luu if m["bien_so"] == bien_xem_vid)
            px1, px2 = st.columns([1.0, 2.2])
            with px1:
                st.image(cv2.cvtColor(muc_xem["anh_crop"], cv2.COLOR_BGR2RGB), caption=f"Crop: {bien_xem_vid}", width=240)
                st.json(muc_xem["du_lieu_db"])
            with px2:
                anh_dau = doc_anh_tu_bytes(muc_xem["anh_dau_bytes"]) if muc_xem.get("anh_dau_bytes") else None
                anh_cuoi = doc_anh_tu_bytes(muc_xem["anh_cuoi_bytes"]) if muc_xem.get("anh_cuoi_bytes") else None
                if anh_dau is not None and anh_cuoi is not None:
                    c_dau, c_cuoi = st.columns(2)
                    c_dau.image(cv2.cvtColor(anh_dau, cv2.COLOR_BGR2RGB), caption="Ảnh xuất hiện lần đầu", use_container_width=True)
                    c_cuoi.image(cv2.cvtColor(anh_cuoi, cv2.COLOR_BGR2RGB), caption="Ảnh xuất hiện lần cuối", use_container_width=True)
                else:
                    anh_toan_canh = doc_anh_tu_bytes(muc_xem["anh_goc_bytes"]) if muc_xem.get("anh_goc_bytes") else None
                    if anh_toan_canh is not None:
                        st.image(cv2.cvtColor(anh_toan_canh, cv2.COLOR_BGR2RGB), caption="Khung hình toàn cảnh tương ứng", use_container_width=True)

    # ----------------- BẢNG CHẨN ĐOÁN PHƯƠNG TIỆN KHÔNG NHẬN DIỆN ĐƯỢC (CÁCH A) -----------------
    ds_xe_loi: list[dict] = st.session_state.get("ds_xe_video_loi", [])
    if tk_vid is not None and not st.session_state.vid_dang_chay:
        st.markdown("---")
        st.subheader(f"🔎 Chẩn đoán phương tiện / vết biển chưa nhận diện được ({len(ds_xe_loi)} trường hợp)")
        if "Batch trực tiếp" in tk_vid.get("che_do_mo_ta", ""):
            st.caption(
                "ℹ️ Chế độ **Batch trực tiếp** ghi nhận các vùng thấy biển nhưng OCR mờ hoặc thiếu điểm bầu chọn (Tầng 3 & 4). "
                "Muốn bắt cả các xe đi qua nhưng mất/khuất biển hoàn toàn (`0 box` — Tầng 1 & 2), hãy bật tùy chọn giữ `YOLO26n + ByteTrack` hoặc chạy chế độ **HUD**."
            )
        if not ds_xe_loi:
            st.success("✅ Không phát hiện phương tiện / vết biển ổn định nào bị bỏ lọt mà chưa chốt được biển số.")
        else:
            dem_tang: dict[str, int] = {}
            for ml in ds_xe_loi:
                dem_tang[ml["tang_loi"]] = dem_tang.get(ml["tang_loi"], 0) + 1
            ds_tuy_chon_tang = ["Tất cả"] + [f"{ten_t} ({so_l})" for ten_t, so_l in sorted(dem_tang.items())]
            bo_loc_tang = st.selectbox("Lọc theo tầng nguyên nhân lỗi:", ds_tuy_chon_tang, key="loc_tang_loi_vid")
            if bo_loc_tang == "Tất cả":
                ds_loi_hien = ds_xe_loi
            else:
                ten_tang_chon = bo_loc_tang.rsplit(" (", 1)[0]
                ds_loi_hien = [ml for ml in ds_xe_loi if ml["tang_loi"] == ten_tang_chon]

            df_loi_vid = pd.DataFrame([
                {
                    "STT": idx_l,
                    "Mã theo dõi": ml["nhan_id"],
                    "Loại xe": ml["loai_xe"],
                    "Thời điểm (MM:SS)": ml["thoi_gian_hien"],
                    "Số bước thấy": ml["so_buoc_thay"],
                    "Tầng lỗi": ml["tang_loi"],
                    "Đọc thử gần nhất": ml["bien_ung_vien"],
                    "Det max (%)": ml["det_max_pct"],
                    "OCR max (%)": ml["ocr_max_pct"],
                    "Chi tiết nguyên nhân": ml["chi_tiet_loi"],
                }
                for idx_l, ml in enumerate(ds_loi_hien, 1)
            ])
            st.dataframe(df_loi_vid, use_container_width=True, hide_index=True)

            if ds_loi_hien:
                map_nhan_loi = {
                    f"{ml['nhan_id']} | {ml['loai_xe']} | {ml['thoi_gian_hien']} | {ml['tang_loi']}": ml
                    for ml in ds_loi_hien
                }
                khoa_chon_loi = st.selectbox(
                    "📸 Chọn trường hợp lỗi để xem ảnh thực tế lúc phương tiện đi qua:",
                    list(map_nhan_loi.keys()),
                    key="chon_xem_anh_xe_loi",
                )
                muc_loi_xem = map_nhan_loi[khoa_chon_loi]
                cl_trai, cl_phai = st.columns([1.0, 2.2])
                with cl_trai:
                    if muc_loi_xem.get("anh_crop") is not None and muc_loi_xem["anh_crop"].size > 0:
                        st.image(
                            cv2.cvtColor(muc_loi_xem["anh_crop"], cv2.COLOR_BGR2RGB),
                            caption=f"Vùng biển cắt được ({muc_loi_xem['nhan_id']})",
                            width=260,
                        )
                    else:
                        st.warning("Không cắt được vùng biển số (Detector trả về `0 box` trên mọi frame).")
                    st.info(
                        f"**Mã theo dõi:** `{muc_loi_xem['nhan_id']}` ({muc_loi_xem['loai_xe']})  \n"
                        f"**Thời điểm:** `{muc_loi_xem['thoi_gian_hien']}` ({muc_loi_xem['so_buoc_thay']} bước)  \n"
                        f"**Tầng lỗi:** {muc_loi_xem['tang_loi']}  \n"
                        f"**Chẩn đoán:** {muc_loi_xem['chi_tiet_loi']}"
                    )
                with cl_phai:
                    anh_canh_loi = doc_anh_tu_bytes(muc_loi_xem["anh_canh_bytes"]) if muc_loi_xem.get("anh_canh_bytes") else None
                    if anh_canh_loi is not None:
                        anh_ve_loi = anh_canh_loi.copy()
                        hx1, hy1, hx2, hy2 = muc_loi_xem.get("hop_xe", (0, 0, 0, 0))
                        if hx2 > hx1 and hy2 > hy1:
                            cv2.rectangle(anh_ve_loi, (int(hx1), int(hy1)), (int(hx2), int(hy2)), (0, 180, 255), 2)
                            cv2.putText(
                                anh_ve_loi,
                                f"{muc_loi_xem['nhan_id']} ({muc_loi_xem['thoi_gian_hien']})",
                                (max(4, int(hx1)), max(22, int(hy1) - 8)),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.65,
                                (0, 180, 255),
                                2,
                            )
                        hb = muc_loi_xem.get("hop_bien")
                        if isinstance(hb, (list, tuple)) and len(hb) == 4 and hb[2] > hb[0]:
                            cv2.rectangle(anh_ve_loi, (int(hb[0]), int(hb[1])), (int(hb[2]), int(hb[3])), (50, 50, 255), 2)
                        st.image(
                            cv2.cvtColor(anh_ve_loi, cv2.COLOR_BGR2RGB),
                            caption=f"Khung hình lúc phương tiện {muc_loi_xem['nhan_id']} xuất hiện rõ nhất (khung cam: thân xe, khung đỏ: vùng biển)",
                            use_container_width=True,
                        )
