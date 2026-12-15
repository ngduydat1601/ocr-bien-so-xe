"""Các luồng bổ sung cho Video: Quét hàng loạt nhiều Video, Luồng Stream RTSP/Camera và Tra cứu BSX."""

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, time as dt_time, timedelta
import math
from pathlib import Path
import sqlite3
import threading
import time

import cv2
import pandas as pd
import streamlit as st
from ultralytics import YOLO
from ultralytics.trackers.byte_tracker import BYTETracker
from ultralytics.utils import IterableSimpleNamespace, YAML
from ultralytics.utils.checks import check_yaml

from luu_csdl import (
    THU_MUC_LUU_ANH,
    bat_dau_quet_video,
    danh_dau_video_quet_xong,
    doc_creation_time_video,
    lay_danh_sach_video_da_luu,
    luu_nhieu_ket_qua_bien_so,
    tim_kiem_bien_so_trong_video,
)
from nguon.cau_hinh import GIAY_CHU_KY_GHI_DAN, SO_LAN_BYTETRACK_GIU_VET
from nguon.tien_xu_ly import doc_anh_tu_bytes
from nguon.xu_ly_video_hud import BoTheoDoiVideoHUD, gop_luot_cung_bien, tach_luot_ghi_duoc


DUOI_VIDEO_HOP_LE = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


class MoHinhKhoaSongSong:
    """Bảo vệ predictor YOLO dùng chung khi chạy tối đa 2 luồng quét video song song."""

    def __init__(self, mo_hinh):
        self._mo_hinh = mo_hinh
        self.ckpt_path = getattr(mo_hinh, "ckpt_path", None)
        self._khoa = threading.Lock()

    def predict(self, **tham_so):
        with self._khoa:
            return self._mo_hinh.predict(**tham_so)


def dinh_dang_giay_mmss(giay: float | None) -> str:
    """Đổi số giây sang chuỗi MM:SS hoặc HH:MM:SS."""
    if giay is None:
        return "—"
    tong_giay = max(0, int(round(float(giay))))
    gio, phan_du = divmod(tong_giay, 3600)
    phut, giay_le = divmod(phan_du, 60)
    if gio > 0:
        return f"{gio:02d}:{phut:02d}:{giay_le:02d}"
    return f"{phut:02d}:{giay_le:02d}"


def chuan_bi_ban_ghi_luu_video(
    ds_muc: list[dict],
    source_type: str,
    video_name: str,
    video_path: str,
    thoi_gian_bat_dau_video: datetime | None = None,
) -> list[tuple]:
    """Đóng gói danh sách xe đã chốt thành bộ 5 `(du_lieu_db, anh_goc, anh_crop, anh_dau, anh_cuoi)` để lưu SQLite."""
    lo_luu: list[tuple] = []
    for muc in ds_muc:
        anh_crop = muc["anh_crop"]
        anh_goc = doc_anh_tu_bytes(muc["anh_goc_bytes"]) if muc.get("anh_goc_bytes") else None
        if anh_goc is None:
            anh_goc = anh_crop
        anh_dau = doc_anh_tu_bytes(muc["anh_dau_bytes"]) if muc.get("anh_dau_bytes") else anh_goc
        anh_cuoi = doc_anh_tu_bytes(muc["anh_cuoi_bytes"]) if muc.get("anh_cuoi_bytes") else anh_goc

        first_sec = muc.get("first_seen_sec")
        last_sec = muc.get("last_seen_sec")
        if source_type == "rtsp":
            time_source = "realtime"
            event_first_at = muc.get("thoi_gian_thuc_dau") or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            event_last_at = muc.get("thoi_gian_thuc_cuoi") or event_first_at
        elif thoi_gian_bat_dau_video is not None and first_sec is not None and last_sec is not None:
            time_source = "metadata"
            event_first_at = (thoi_gian_bat_dau_video + timedelta(seconds=float(first_sec))).strftime("%Y-%m-%d %H:%M:%S")
            event_last_at = (thoi_gian_bat_dau_video + timedelta(seconds=float(last_sec))).strftime("%Y-%m-%d %H:%M:%S")
        else:
            time_source = "video_offset"
            event_first_at = None
            event_last_at = None

        du_lieu_db = {
            **muc["du_lieu_db"],
            "source_type": source_type,
            "video_name": video_name,
            "video_path": video_path,
            "time_source": time_source,
            "first_seen_sec": first_sec,
            "last_seen_sec": last_sec,
            "event_first_at": event_first_at,
            "event_last_at": event_last_at,
        }
        lo_luu.append((du_lieu_db, anh_goc, anh_crop, anh_dau, anh_cuoi))
    return lo_luu


def _doc_thong_so_video_co_ban(duong_dan: str) -> tuple[float, int, float]:
    """Trả về `(fps, so_frame, thoi_luong_s)` của 1 file video."""
    cap = cv2.VideoCapture(duong_dan)
    if not cap.isOpened():
        return 30.0, 0, 0.0
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    so_frame = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()
    thoi_luong_s = (so_frame / fps) if (fps > 0 and so_frame > 0) else 0.0
    return fps, so_frame, thoi_luong_s


def quet_va_luu_mot_video_hud(
    duong_dan_video: Path,
    mo_hinh_xe: YOLO,
    mo_hinh_bien: YOLO,
    bo_svtr_onnx: tuple,
    thiet_bi: str,
    ds_ma_lop_xe: list[int],
    nguong_conf_xe: float,
    nguong_conf_bien: float,
    buoc_frame: int,
    bat_chuan_hoa: bool,
    phien_ban_mo_hinh: str,
    bo_theo_doi=None,
    bao_tien_do=None,
    khoa_csdl=None,
    ghi_dan: bool = True,
) -> dict:
    """Chạy đồng bộ ngầm 2 tầng `BoTheoDoiVideoHUD` trên 1 file video và lưu kết quả vào SQLite.
    ghi_dan=True: định kỳ lấy xe đã rời khung ra khỏi RAM và ghi các lượt không còn gộp được (RAM không tăng theo độ dài video);
    False: giữ mọi hồ sơ đến hết video rồi ghi một lần (cách cũ, để so sánh)."""
    fps, so_frame, thoi_luong_s = _doc_thong_so_video_co_ban(str(duong_dan_video))
    creation_time = doc_creation_time_video(duong_dan_video)
    giay_moi_buoc = buoc_frame / max(1.0, float(fps or 30.0))
    # Chờ quá lúc ByteTrack bỏ vết bị mất (cộng thêm ~1 giây) rồi mới lấy hồ sơ ra, để xe được tìm lại cùng ID không thành hồ sơ mới
    nguong_lan_vang = SO_LAN_BYTETRACK_GIU_VET + math.ceil(1.0 / giay_moi_buoc)
    buoc_chu_ky = max(1, int(round(GIAY_CHU_KY_GHI_DAN / giay_moi_buoc)))
    hang_cho: list[dict] = []
    ds_id: list[int] = []
    so_luot_da_ghi = 0

    def _ghi(ds_muc: list[dict]) -> None:
        nonlocal so_luot_da_ghi
        lo_luu = chuan_bi_ban_ghi_luu_video(
            ds_muc,
            source_type="video",
            video_name=duong_dan_video.name,
            video_path=str(duong_dan_video),
            thoi_gian_bat_dau_video=creation_time,
        )
        so_luot_da_ghi += len(ds_muc)
        if not lo_luu:
            return
        if khoa_csdl is not None:
            with khoa_csdl:
                ds_id.extend(luu_nhieu_ket_qua_bien_so(lo_luu))
        else:
            ds_id.extend(luu_nhieu_ket_qua_bien_so(lo_luu))

    # Video quét dở lần trước: xóa dòng dở rồi quét lại; đánh dấu đang quét (xong mới đánh dấu quét xong)
    if khoa_csdl is not None:
        with khoa_csdl:
            bat_dau_quet_video(duong_dan_video)
    else:
        bat_dau_quet_video(duong_dan_video)

    cap = cv2.VideoCapture(str(duong_dan_video))
    bo_hud = BoTheoDoiVideoHUD(chieu_rong_hien=1280, chieu_rong_hud=300, so_the_hud=4)
    bo_hud.dat_lai(None if bo_theo_doi is not None else mo_hinh_xe)

    chi_so = 0
    t_bd = time.perf_counter()
    try:
        if bao_tien_do is not None:
            bao_tien_do(0, so_frame, 0)
        while cap.isOpened():
            if not cap.grab():
                break
            chi_so += 1
            if chi_so % buoc_frame != 0:
                continue
            ok, frame = cap.retrieve()
            if not ok or frame is None:
                break
            kq_v = bo_hud.xu_ly_khung_video(
                frame,
                mo_hinh_xe=mo_hinh_xe,
                mo_hinh_bien=mo_hinh_bien,
                bo_svtr_onnx=bo_svtr_onnx,
                thiet_bi=thiet_bi,
                ds_ma_lop_xe=ds_ma_lop_xe,
                nguong_conf_xe=nguong_conf_xe,
                nguong_conf_bien=nguong_conf_bien,
                bat_chuan_hoa=bat_chuan_hoa,
                model_version=phien_ban_mo_hinh,
                ve_hud=False,
                giay_moi_buoc=giay_moi_buoc,
                chi_so_frame=chi_so,
                bo_theo_doi=bo_theo_doi,
            )
            if ghi_dan and bo_hud.buoc_hien_tai % buoc_chu_ky == 0:
                hang_cho += bo_hud.thu_hoach_xe_roi_khung(nguong_buoc_vang=nguong_lan_vang, buoc_frame=buoc_frame, fps=fps)
                # Ghi lượt đã khuất quá ngưỡng gộp tính đến giây hiện tại, không chờ xe còn trong khung: xe nằm lì không chặn được hàng chờ
                # (đổi lại, hiếm khi một xe quay lại cùng biển sát mốc ngưỡng gộp thành 2 dòng thay vì 1)
                ds_ghi, hang_cho = tach_luot_ghi_duoc(hang_cho, round(chi_so / max(1.0, float(fps or 30.0)), 2))
                if ds_ghi:
                    _ghi(ds_ghi)
            if bao_tien_do is not None and (bo_hud.buoc_hien_tai == 1 or bo_hud.buoc_hien_tai % 20 == 0):
                bao_tien_do(chi_so, so_frame, so_luot_da_ghi + len(hang_cho) + kq_v["tong_xe_da_chot_bien"])
    finally:
        cap.release()

    if ghi_dan:
        hang_cho += bo_hud.thu_hoach_xe_roi_khung(buoc_frame=buoc_frame, fps=fps, cho_phep_tat_ca=True)
        ds_cuoi = gop_luot_cung_bien(hang_cho)
    else:
        ds_cuoi = bo_hud.lay_danh_sach_chot_duy_nhat(buoc_frame=buoc_frame, fps=fps)
    _ghi(ds_cuoi)
    if khoa_csdl is not None:
        with khoa_csdl:
            danh_dau_video_quet_xong(duong_dan_video, so_luot_da_ghi)
    else:
        danh_dau_video_quet_xong(duong_dan_video, so_luot_da_ghi)
    if bao_tien_do is not None:
        bao_tien_do(so_frame if so_frame > 0 else chi_so, so_frame, so_luot_da_ghi)
    return {
        "ten_video": duong_dan_video.name,
        "so_xe_chot": so_luot_da_ghi,
        "so_da_luu": len(ds_id),
        "thoi_gian_s": round(time.perf_counter() - t_bd, 2),
        "co_metadata": creation_time is not None,
        "thoi_luong_s": round(thoi_luong_s, 1),
    }


def hien_thi_che_do_thu_muc_video(
    mo_hinh_xe: YOLO,
    mo_hinh_bien: YOLO,
    bo_svtr_onnx: tuple,
    thiet_bi: str,
    ds_ma_lop_xe: list[int],
    nguong_conf_xe: float,
    nguong_conf_bien: float,
    buoc_frame: int,
    bat_chuan_hoa: bool,
    phien_ban_mo_hinh: str,
) -> None:
    """Giao diện quét hàng loạt 1 tập nhiều video trong thư mục (lọc theo metadata nếu có) và lưu vào SQLite."""
    thu_muc_nhap = st.text_input(
        "Nhập đường dẫn thư mục chứa tập Video:",
        value=str(Path("video test").resolve()) if Path("video test").exists() else "",
        key="thu_muc_nhieu_video",
    ).strip().strip('"').strip("'")

    if not thu_muc_nhap:
        st.info("Nhập đường dẫn thư mục chứa nhiều file video (`.mp4`, `.avi`, `.mov`, `.mkv`) để quét & lập chỉ mục.")
        return

    tm = Path(thu_muc_nhap)
    if not tm.exists() or not tm.is_dir():
        st.warning(f"Không tìm thấy thư mục hợp lệ: `{thu_muc_nhap}`")
        return

    ds_video = sorted(p for p in tm.rglob("*") if p.is_file() and p.suffix.lower() in DUOI_VIDEO_HOP_LE)
    if not ds_video:
        st.warning("Thư mục không có file video hợp lệ nào.")
        return

    da_luu_db = lay_danh_sach_video_da_luu()
    c1, c2 = st.columns(2)
    bo_qua_da_quet = c1.checkbox("Bỏ qua video đã quét lưu trong CSDL", value=True, key="bo_qua_vid_da_quet")
    bat_loc_gio_meta = c2.checkbox("Lọc video theo khoảng thời gian (nếu file có metadata creation_time)", value=False)

    tu_dt = den_dt = None
    giu_video_khong_meta = True
    if bat_loc_gio_meta:
        g1, g2, g3, g4, g5 = st.columns([1.2, 1, 1.2, 1, 1.4])
        hom_nay = datetime.now().date()
        ngay_bd = g1.date_input("Từ ngày:", value=hom_nay, key="batch_tu_ngay")
        gio_bd = g2.time_input("Từ giờ:", value=dt_time(0, 0), key="batch_tu_gio")
        ngay_kt = g3.date_input("Đến ngày:", value=hom_nay, key="batch_den_ngay")
        gio_kt = g4.time_input("Đến giờ:", value=dt_time(23, 59), key="batch_den_gio")
        giu_video_khong_meta = g5.checkbox("Vẫn giữ video không có metadata", value=True, key="giu_khong_meta")
        tu_dt = datetime.combine(ngay_bd, gio_bd)
        den_dt = datetime.combine(ngay_kt, gio_kt)

    ds_can_quet: list[Path] = []
    ds_bang_preview = []
    for p in ds_video:
        meta_dt = doc_creation_time_video(p)
        da_co = str(p) in da_luu_db
        if bo_qua_da_quet and da_co:
            continue
        if bat_loc_gio_meta and tu_dt is not None and den_dt is not None:
            if meta_dt is None:
                if not giu_video_khong_meta:
                    continue
            else:
                _, _, tl_s = _doc_thong_so_video_co_ban(str(p))
                kt_dt = meta_dt + timedelta(seconds=tl_s)
                if kt_dt < tu_dt or meta_dt > den_dt:
                    continue
        ds_can_quet.append(p)
        ds_bang_preview.append({
            "Tên video": p.name,
            "Thời gian quay (metadata)": meta_dt.strftime("%Y-%m-%d %H:%M:%S") if meta_dt else "Không có (dùng mốc trong video)",
            "Trạng thái CSDL": "✅ Đã quét" if da_co else "⏳ Chưa quét",
        })

    st.caption(f"📂 Tìm thấy **{len(ds_video)}** video trong thư mục | Sẽ quét **{len(ds_can_quet)}** video.")
    if ds_bang_preview:
        with st.expander("📋 Xem danh sách video sẽ quét", expanded=False):
            st.dataframe(pd.DataFrame(ds_bang_preview), use_container_width=True, hide_index=True)

    if st.button(f"🚀 Quét & Lưu {len(ds_can_quet)} video vào CSDL", type="primary", disabled=(len(ds_can_quet) == 0)):
        thanh = st.progress(0.0, text="Đang chuẩn bị quét tập video...")
        khung_trang_thai = st.empty()
        khoa_tien_do = threading.Lock()
        khoa_csdl = threading.Lock()
        tien_do_video: dict[str, dict] = {
            p_vid.name: {
                "trang_thai": "Chờ quét",
                "da_doc": 0,
                "tong_frame": _doc_thong_so_video_co_ban(str(p_vid))[1],
                "so_xe_chot": 0,
                "thoi_gian_s": None,
            }
            for p_vid in ds_can_quet
        }
        ket_qua_tong = []
        ds_loi_video = []

        def _cap_nhat_bang_trang_thai() -> None:
            with khoa_tien_do:
                ban_sao = {k: v.copy() for k, v in tien_do_video.items()}
            so_vid = max(1, len(ds_can_quet))
            tong_ti_le = 0.0
            so_xong = 0
            cac_dong = []
            for p_vid in ds_can_quet:
                tt = ban_sao[p_vid.name]
                da_doc = tt["da_doc"]
                tong_f = tt["tong_frame"]
                if tt["trang_thai"].startswith("✅") or tt["trang_thai"].startswith("❌"):
                    ti_le = 1.0
                    so_xong += 1
                elif tong_f > 0:
                    ti_le = min(0.99, da_doc / float(tong_f))
                else:
                    ti_le = 0.0
                tong_ti_le += ti_le
                ti_le_pct = round(ti_le * 100.0, 1)
                chuoi_tien_do = (
                    f"{da_doc:,}/{tong_f:,} frame ({ti_le_pct:.1f}%)"
                    if tong_f > 0
                    else f"{da_doc:,} frame"
                )
                cac_dong.append({
                    "Tên video": p_vid.name,
                    "Trạng thái": tt["trang_thai"],
                    "Tiến độ": chuoi_tien_do,
                    "Xe đã chốt": tt["so_xe_chot"],
                    "Thời gian (s)": tt["thoi_gian_s"] if tt["thoi_gian_s"] is not None else "—",
                })
            ti_le_chung = min(1.0, tong_ti_le / float(so_vid))
            che_do_nhan = "song song 2 luồng" if len(ds_can_quet) >= 2 else "1 luồng"
            thanh.progress(
                ti_le_chung,
                text=f"Đang quét {che_do_nhan} · Hoàn tất {so_xong}/{len(ds_can_quet)} video · Tổng tiến độ {ti_le_chung * 100:.1f}%",
            )
            khung_trang_thai.dataframe(pd.DataFrame(cac_dong), hide_index=True)

        if len(ds_can_quet) >= 2:
            mo_hinh_xe_khoa = MoHinhKhoaSongSong(mo_hinh_xe)
            mo_hinh_bien_khoa = MoHinhKhoaSongSong(mo_hinh_bien)
            duong_dan_bt = check_yaml("bytetrack.yaml")

            def _chay_mot_video(p_vid: Path) -> dict:
                cau_hinh_bt = IterableSimpleNamespace(**YAML.load(duong_dan_bt))
                bo_bt_rieng = BYTETracker(cau_hinh_bt)

                def _bao_tien_do(da_doc: int, tong_f: int, so_chot: int) -> None:
                    with khoa_tien_do:
                        muc = tien_do_video[p_vid.name]
                        muc["trang_thai"] = "🔄 Đang quét"
                        muc["da_doc"] = da_doc
                        if tong_f > 0:
                            muc["tong_frame"] = tong_f
                        muc["so_xe_chot"] = so_chot

                kq = quet_va_luu_mot_video_hud(
                    p_vid,
                    mo_hinh_xe=mo_hinh_xe_khoa,
                    mo_hinh_bien=mo_hinh_bien_khoa,
                    bo_svtr_onnx=bo_svtr_onnx,
                    thiet_bi=thiet_bi,
                    ds_ma_lop_xe=ds_ma_lop_xe,
                    nguong_conf_xe=nguong_conf_xe,
                    nguong_conf_bien=nguong_conf_bien,
                    buoc_frame=buoc_frame,
                    bat_chuan_hoa=bat_chuan_hoa,
                    phien_ban_mo_hinh=phien_ban_mo_hinh,
                    bo_theo_doi=bo_bt_rieng,
                    bao_tien_do=_bao_tien_do,
                    khoa_csdl=khoa_csdl,
                )
                with khoa_tien_do:
                    muc = tien_do_video[p_vid.name]
                    muc["trang_thai"] = "✅ Hoàn tất"
                    muc["so_xe_chot"] = kq["so_xe_chot"]
                    muc["thoi_gian_s"] = kq["thoi_gian_s"]
                return kq

            with ThreadPoolExecutor(max_workers=2, thread_name_prefix="quet-video-csdl") as pool:
                ds_tac_vu = {pool.submit(_chay_mot_video, p_vid): p_vid for p_vid in ds_can_quet}
                while True:
                    _cap_nhat_bang_trang_thai()
                    if all(f.done() for f in ds_tac_vu):
                        break
                    time.sleep(0.5)

                for tac_vu, p_vid in ds_tac_vu.items():
                    try:
                        ket_qua_tong.append(tac_vu.result())
                    except Exception as exc:
                        with khoa_tien_do:
                            tien_do_video[p_vid.name]["trang_thai"] = f"❌ Lỗi: {exc}"
                        ds_loi_video.append((p_vid.name, str(exc)))
        else:
            p_vid = ds_can_quet[0]

            def _bao_tien_do_don(da_doc: int, tong_f: int, so_chot: int) -> None:
                with khoa_tien_do:
                    muc = tien_do_video[p_vid.name]
                    muc["trang_thai"] = "🔄 Đang quét"
                    muc["da_doc"] = da_doc
                    if tong_f > 0:
                        muc["tong_frame"] = tong_f
                    muc["so_xe_chot"] = so_chot
                _cap_nhat_bang_trang_thai()

            try:
                kq = quet_va_luu_mot_video_hud(
                    p_vid,
                    mo_hinh_xe=mo_hinh_xe,
                    mo_hinh_bien=mo_hinh_bien,
                    bo_svtr_onnx=bo_svtr_onnx,
                    thiet_bi=thiet_bi,
                    ds_ma_lop_xe=ds_ma_lop_xe,
                    nguong_conf_xe=nguong_conf_xe,
                    nguong_conf_bien=nguong_conf_bien,
                    buoc_frame=buoc_frame,
                    bat_chuan_hoa=bat_chuan_hoa,
                    phien_ban_mo_hinh=phien_ban_mo_hinh,
                    bao_tien_do=_bao_tien_do_don,
                    khoa_csdl=khoa_csdl,
                )
                ket_qua_tong.append(kq)
            except Exception as exc:
                ds_loi_video.append((p_vid.name, str(exc)))

        thanh.empty()
        khung_trang_thai.empty()
        tong_xe = sum(k["so_da_luu"] for k in ket_qua_tong)
        if ket_qua_tong:
            st.success(f"✅ Đã quét xong **{len(ket_qua_tong)}** video và lưu **{tong_xe}** lượt xe (kèm ảnh lần đầu & lần cuối) vào CSDL!")
            st.dataframe(pd.DataFrame(ket_qua_tong), use_container_width=True, hide_index=True)
        for ten_v, err_v in ds_loi_video:
            st.error(f"Lỗi khi quét video `{ten_v}`: {err_v}")


def hien_thi_che_do_stream_rtsp(
    mo_hinh_xe: YOLO,
    mo_hinh_bien: YOLO,
    bo_svtr_onnx: tuple,
    thiet_bi: str,
    ds_ma_lop_xe: list[int],
    nguong_conf_xe: float,
    nguong_conf_bien: float,
    buoc_frame: int,
    bat_chuan_hoa: bool,
    phien_ban_mo_hinh: str,
) -> None:
    """Giao diện chạy luồng Stream RTSP / Camera trực tiếp: tự động chốt và lưu dần vào SQLite khi xe rời khung."""
    nguon_stream = st.text_input(
        "Nhập link RTSP / HTTP Stream hoặc số thứ tự Camera (VD: `0` cho Webcam):",
        value="0",
        key="link_stream_rtsp",
    ).strip()
    ten_kenh = st.text_input("Tên camera / Làn (lưu vào CSDL):", value="Camera_Ngoai_Duong", key="ten_kenh_rtsp").strip() or "Camera_RTSP"

    c_s1, c_s2 = st.columns(2)
    giay_timeout_roi_khung = c_s1.slider("Tự lưu DB sau khi xe rời khung hình (giây):", 1.0, 8.0, 2.5, 0.5)
    hien_thi_hinh_stream = c_s2.checkbox("Hiển thị hình ảnh trực tiếp (HUD)", value=True, key="hien_hud_stream")

    if "rtsp_dang_chay" not in st.session_state:
        st.session_state.rtsp_dang_chay = False

    b1, b2, _ = st.columns([1.4, 1.0, 3.6])
    if b1.button("📡 Bắt đầu Stream", type="primary", disabled=(not nguon_stream), use_container_width=True):
        st.session_state.rtsp_dang_chay = True
        st.session_state["rtsp_ds_da_luu"] = []
    if b2.button("⏹️ Dừng Stream", use_container_width=True):
        st.session_state.rtsp_dang_chay = False

    if st.session_state.rtsp_dang_chay and nguon_stream:
        nguon_mo = int(nguon_stream) if nguon_stream.isdigit() else nguon_stream
        cap = cv2.VideoCapture(nguon_mo)
        if not cap.isOpened():
            st.session_state.rtsp_dang_chay = False
            st.error(f"Không mở được luồng camera/RTSP: `{nguon_stream}`. Hãy kiểm tra IP, mật khẩu hoặc mạng nội bộ.")
            return

        fps_cam = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        if fps_cam <= 1.0 or fps_cam > 120.0:
            fps_cam = 25.0
        nguong_buoc_vang = max(5, int((giay_timeout_roi_khung * fps_cam) / max(1, buoc_frame)))

        bo_hud = BoTheoDoiVideoHUD(chieu_rong_hien=1280, chieu_rong_hud=300, so_the_hud=4)
        bo_hud.dat_lai(mo_hinh_xe)

        m1, m2, m3 = st.columns(3)
        the_xe, the_luu, the_tt = m1.empty(), m2.empty(), m3.empty()
        khung_hinh_st = st.empty() if hien_thi_hinh_stream else None
        bang_gan_day = st.empty()

        chi_so = 0
        so_lan_mat_khung = 0
        try:
            while st.session_state.rtsp_dang_chay:
                ok, frame = cap.read()
                if not ok or frame is None:
                    so_lan_mat_khung += 1
                    the_tt.warning(f"⚠️ Mất tín hiệu tạm thời ({so_lan_mat_khung}/15), đang thử kết nối lại...")
                    if so_lan_mat_khung >= 15:
                        cap.release()
                        time.sleep(1.5)
                        cap = cv2.VideoCapture(nguon_mo)
                        so_lan_mat_khung = 0
                        if not cap.isOpened():
                            st.error("Mất kết nối luồng Stream. Đã tự động dừng.")
                            st.session_state.rtsp_dang_chay = False
                            break
                    continue

                so_lan_mat_khung = 0
                chi_so += 1
                if chi_so % buoc_frame != 0:
                    continue

                kq_v = bo_hud.xu_ly_khung_video(
                    frame,
                    mo_hinh_xe=mo_hinh_xe,
                    mo_hinh_bien=mo_hinh_bien,
                    bo_svtr_onnx=bo_svtr_onnx,
                    thiet_bi=thiet_bi,
                    ds_ma_lop_xe=ds_ma_lop_xe,
                    nguong_conf_xe=nguong_conf_xe,
                    nguong_conf_bien=nguong_conf_bien,
                    bat_chuan_hoa=bat_chuan_hoa,
                    model_version=phien_ban_mo_hinh,
                    ve_hud=hien_thi_hinh_stream,
                    giay_moi_buoc=buoc_frame / max(1.0, float(fps_cam or 30.0)),
                )

                if bo_hud.buoc_hien_tai % 8 == 0:
                    ds_moi = bo_hud.thu_hoach_xe_roi_khung(
                        nguong_buoc_vang=nguong_buoc_vang,
                        buoc_frame=buoc_frame,
                        fps=fps_cam,
                    )
                    if ds_moi:
                        lo_luu = chuan_bi_ban_ghi_luu_video(
                            ds_moi,
                            source_type="rtsp",
                            video_name=ten_kenh,
                            video_path=str(nguon_stream),
                        )
                        try:
                            luu_nhieu_ket_qua_bien_so(lo_luu)
                        except sqlite3.Error as exc:
                            st.warning(f"Lỗi ghi CSDL: {exc}")
                        else:
                            for m in ds_moi:
                                st.session_state["rtsp_ds_da_luu"].append({
                                    "Biển số": m["bien_so"],
                                    "Màu biển": m["mau_bien"],
                                    "Loại xe": m["loai_xe"],
                                    "OCR (%)": m["ocr_phan_tram"],
                                    "Thời điểm vào": m.get("thoi_gian_thuc_dau") or "—",
                                    "Thời điểm ra": m.get("thoi_gian_thuc_cuoi") or "—",
                                })

                the_xe.metric("🚗 Xe đang theo dõi", f"{kq_v['so_xe_khung_hinh']} xe")
                the_luu.metric("💾 Đã tự lưu vào CSDL", f"{len(st.session_state['rtsp_ds_da_luu'])} lượt")
                the_tt.metric("⚡ Tốc độ AI", f"{kq_v['tong_ms']} ms/bước")

                if khung_hinh_st is not None and kq_v["anh_ve"] is not None:
                    khung_hinh_st.image(cv2.cvtColor(kq_v["anh_ve"], cv2.COLOR_BGR2RGB), use_container_width=True)
                if st.session_state["rtsp_ds_da_luu"]:
                    bang_gan_day.dataframe(
                        pd.DataFrame(st.session_state["rtsp_ds_da_luu"][-10:][::-1]),
                        use_container_width=True,
                        hide_index=True,
                    )
        finally:
            # Khi bấm Dừng, chốt nốt các xe đã đọc được biển đang còn trong khung hình
            ds_con_lai = bo_hud.thu_hoach_xe_roi_khung(
                nguong_buoc_vang=nguong_buoc_vang,
                buoc_frame=buoc_frame,
                fps=fps_cam,
                cho_phep_tat_ca=True,
            )
            if ds_con_lai:
                lo_cuoi = chuan_bi_ban_ghi_luu_video(
                    ds_con_lai,
                    source_type="rtsp",
                    video_name=ten_kenh,
                    video_path=str(nguon_stream),
                )
                luu_nhieu_ket_qua_bien_so(lo_cuoi)
                for m in ds_con_lai:
                    st.session_state["rtsp_ds_da_luu"].append({
                        "Biển số": m["bien_so"],
                        "Màu biển": m["mau_bien"],
                        "Loại xe": m["loai_xe"],
                        "OCR (%)": m["ocr_phan_tram"],
                        "Thời điểm vào": m.get("thoi_gian_thuc_dau") or "—",
                        "Thời điểm ra": m.get("thoi_gian_thuc_cuoi") or "—",
                    })
            cap.release()


def hien_thi_tab_tra_cuu_video(
    mo_hinh_xe: YOLO | None = None,
    mo_hinh_bien: YOLO | None = None,
    bo_svtr_onnx: tuple | None = None,
    thiet_bi: str = "cpu",
    ds_ma_lop_xe: list[int] | None = None,
    nguong_conf_xe: float = 0.35,
    nguong_conf_bien: float = 0.25,
    bat_chuan_hoa: bool = True,
    phien_ban_mo_hinh: str = "",
) -> None:
    """Giao diện Tra cứu Biển số xe trong tập Video / Stream theo khoảng thời gian."""
    st.subheader("🔍 Tra cứu Biển số xe trong Video / Stream")

    c1, c2, c3 = st.columns([1.4, 1.2, 1.0])
    bien_tim = c1.text_input("Biển số xe cần tìm (để trống để xem tất cả):", placeholder="VD: 30A-123.45 hoặc 50H12202").strip()
    ten_video_loc = c2.text_input("Lọc theo tên video / camera (tùy chọn):", placeholder="VD: cam_01 hoặc 10phut").strip()
    c3.write("")
    gan_dung = c3.checkbox("Tìm gần đúng (lệch 1 ký tự)", value=True)

    kieu_loc_tg = st.radio(
        "Lọc theo khoảng thời gian:",
        ("Không giới hạn thời gian", "Theo ngày giờ thực tế (metadata / RTSP)", "Theo mốc phút:giây trong nội dung video"),
        horizontal=True,
    )

    tu_ngay_gio = den_ngay_gio = None
    tu_giay_video = den_giay_video = None

    if kieu_loc_tg == "Theo ngày giờ thực tế (metadata / RTSP)":
        t1, t2, t3, t4 = st.columns(4)
        hom_nay = datetime.now().date()
        ngay_bd = t1.date_input("Từ ngày:", value=hom_nay - timedelta(days=7), key="tc_tu_ngay")
        gio_bd = t2.time_input("Từ giờ:", value=dt_time(0, 0), key="tc_tu_gio")
        ngay_kt = t3.date_input("Đến ngày:", value=hom_nay, key="tc_den_ngay")
        gio_kt = t4.time_input("Đến giờ:", value=dt_time(23, 59), key="tc_den_gio")
        tu_ngay_gio = datetime.combine(ngay_bd, gio_bd).strftime("%Y-%m-%d %H:%M:%S")
        den_ngay_gio = datetime.combine(ngay_kt, gio_kt).strftime("%Y-%m-%d %H:%M:%S")
    elif kieu_loc_tg == "Theo mốc phút:giây trong nội dung video":
        g1, g2 = st.columns(2)
        phut_bd = g1.number_input("Từ phút (trong video):", min_value=0.0, value=0.0, step=0.5)
        phut_kt = g2.number_input("Đến phút (trong video):", min_value=0.0, value=60.0, step=0.5)
        tu_giay_video = float(phut_bd) * 60.0
        den_giay_video = float(phut_kt) * 60.0

    ds_kq = tim_kiem_bien_so_trong_video(
        bien_so_tim=bien_tim,
        tu_ngay_gio=tu_ngay_gio,
        den_ngay_gio=den_ngay_gio,
        tu_giay_video=tu_giay_video,
        den_giay_video=den_giay_video,
        ten_video_loc=ten_video_loc,
        cho_phep_gan_dung=gan_dung,
    )

    if not ds_kq:
        st.info("Chưa tìm thấy kết quả phù hợp trong CSDL. Hãy chạy quét video/stream hoặc nới rộng điều kiện tìm kiếm.")
        return

    st.success(f"Tìm thấy **{len(ds_kq)}** lượt xe khớp trong CSDL:")

    def _dinh_dang_khoang_tg_ket_qua(dong: dict) -> str:
        if dong.get("event_first_at") and dong.get("event_last_at"):
            return f"{dong['event_first_at']} → {dong['event_last_at']}"
        if dong.get("first_seen_sec") is not None and dong.get("last_seen_sec") is not None:
            return f"{dinh_dang_giay_mmss(dong['first_seen_sec'])} → {dinh_dang_giay_mmss(dong['last_seen_sec'])} (trên video)"
        return str(dong.get("captured_at") or "—")

    df_hien = pd.DataFrame([
        {
            "ID": d["id"],
            "Nguồn": "📡 RTSP" if d.get("source_type") == "rtsp" else "🎬 Video",
            "Tên video / Camera": d.get("video_name") or "—",
            "Biển số": d.get("plate_normalized") or d.get("plate_raw") or "—",
            "Mức khớp": d.get("muc_do_khop", "—"),
            "Thời gian xuất hiện (Đầu → Cuối)": _dinh_dang_khoang_tg_ket_qua(d),
            "OCR (%)": round(float(d.get("ocr_confidence") or 0.0) * 100.0, 1),
        }
        for d in ds_kq
    ])
    st.dataframe(df_hien, use_container_width=True, hide_index=True)

    # Hiển thị chi tiết 2 ảnh (lần đầu & lần cuối) + crop của bản ghi được chọn
    lua_chon = {
        f"ID {d['id']} | {d.get('plate_normalized')} | {d.get('video_name') or '—'} | {_dinh_dang_khoang_tg_ket_qua(d)}": d
        for d in ds_kq
    }
    khoa_chon = st.selectbox("📸 Chọn lượt xe để xem ảnh chụp lần đầu & lần cuối:", list(lua_chon.keys()))
    muc = lua_chon[khoa_chon]

    st.markdown(
        f"**Tên video / Camera:** `{muc.get('video_name') or '—'}`  |  "
        f"**Biển số:** `{muc.get('plate_normalized')}`  |  "
        f"**Thời gian:** `{_dinh_dang_khoang_tg_ket_qua(muc)}`"
    )
    if muc.get("first_seen_sec") is not None:
        st.caption(
            f"⏱️ Mốc trên video: xuất hiện lần đầu tại **`{dinh_dang_giay_mmss(muc['first_seen_sec'])}`** "
            f"→ lần cuối tại **`{dinh_dang_giay_mmss(muc['last_seen_sec'])}`**"
        )

    col_dau, col_cuoi, col_crop = st.columns([1.4, 1.4, 0.8])
    duong_dau = muc.get("image_first_path") or muc.get("image_full_path")
    duong_cuoi = muc.get("image_last_path") or muc.get("image_full_path")
    duong_crop = muc.get("image_crop_path")

    with col_dau:
        p_dau = (THU_MUC_LUU_ANH / duong_dau) if duong_dau else None
        if p_dau is not None and p_dau.exists():
            anh_d = doc_anh_tu_bytes(p_dau.read_bytes())
            if anh_d is not None:
                st.image(cv2.cvtColor(anh_d, cv2.COLOR_BGR2RGB), caption="Ảnh xuất hiện lần đầu", use_container_width=True)
    with col_cuoi:
        p_cuoi = (THU_MUC_LUU_ANH / duong_cuoi) if duong_cuoi else None
        if p_cuoi is not None and p_cuoi.exists():
            anh_c = doc_anh_tu_bytes(p_cuoi.read_bytes())
            if anh_c is not None:
                st.image(cv2.cvtColor(anh_c, cv2.COLOR_BGR2RGB), caption="Ảnh xuất hiện lần cuối", use_container_width=True)
    with col_crop:
        p_crop = (THU_MUC_LUU_ANH / duong_crop) if duong_crop else None
        if p_crop is not None and p_crop.exists():
            anh_cr = doc_anh_tu_bytes(p_crop.read_bytes())
            if anh_cr is not None:
                st.image(cv2.cvtColor(anh_cr, cv2.COLOR_BGR2RGB), caption="Biển số crop", use_container_width=True)
