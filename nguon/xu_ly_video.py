"""Tìm biển số theo mốc phát và điều phối các video độc lập."""

from concurrent.futures import CancelledError, ThreadPoolExecutor
from contextlib import closing
from dataclasses import dataclass
import math
from pathlib import Path
import re
import threading

import cv2
from ultralytics.trackers.byte_tracker import BYTETracker
from ultralytics.utils import IterableSimpleNamespace, YAML
from ultralytics.utils.checks import check_yaml

from nguon.cau_hinh import LOP_PHUONG_TIEN_COCO
from nguon.tien_xu_ly import chuan_hoa_bien_so_vn
from nguon.xu_ly_video_hud import BoTheoDoiVideoHUD, _chuoi_chu_so_sach, doc_lo_video_da_luong


DUOI_VIDEO_HOP_LE = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
MocFrame = tuple[int, float]


def doc_moc_tim_video(gia_tri: str, nhan: str) -> int:
    if not re.fullmatch(r"[0-9]{2,}:[0-5][0-9]:[0-5][0-9]", gia_tri.strip()):
        raise ValueError(f"Mốc {nhan} phải có dạng HH:MM:SS.")
    gio, phut, giay = map(int, gia_tri.strip().split(":"))
    return gio * 3600 + phut * 60 + giay


def dinh_dang_moc_video(giay: float) -> str:
    gio, du = divmod(round(giay * 1000), 3_600_000)
    phut, du = divmod(du, 60_000)
    giay_nguyen, mili_giay = divmod(du, 1000)
    return f"{gio:02d}:{phut:02d}:{giay_nguyen:02d}.{mili_giay:03d}"


def chuan_hoa_bien_tim_kiem(gia_tri: str) -> str:
    return _chuoi_chu_so_sach(chuan_hoa_bien_so_vn(gia_tri))


def liet_ke_video(duong_dan: str) -> list[Path]:
    if not duong_dan:
        raise ValueError("Hãy nhập đường dẫn file hoặc thư mục video.")
    p = Path(duong_dan).expanduser().resolve()
    if p.is_dir():
        ds_video = sorted(f for f in p.rglob("*") if f.is_file() and f.suffix.lower() in DUOI_VIDEO_HOP_LE)
    elif p.is_file() and p.suffix.lower() in DUOI_VIDEO_HOP_LE:
        ds_video = [p]
    else:
        raise ValueError(f"Đường dẫn không phải file video hoặc thư mục hợp lệ: {p}")
    if not ds_video:
        raise ValueError("Không có file video được hỗ trợ trong thư mục.")
    return ds_video


@dataclass(frozen=True)
class KetQuaTimVideo:
    ten_video: str
    moc_dau: MocFrame
    anh_dau: bytes
    moc_cuoi: MocFrame
    anh_cuoi: bytes


class MoHinhTimVideo:
    """Bảo vệ predictor YOLO dùng chung khi các worker gọi predict đồng thời."""

    def __init__(self, mo_hinh):
        self._mo_hinh = mo_hinh
        self.ckpt_path = mo_hinh.ckpt_path
        self._khoa = threading.Lock()

    def predict(self, **tham_so):
        with self._khoa:
            return self._mo_hinh.predict(**tham_so)


def _kiem_tra_dung(su_kien_dung):
    if su_kien_dung.is_set():
        raise CancelledError()


def _doc_anh_nguon(cap, chi_so_can_doc, su_kien_dung):
    """Đọc lại theo thứ tự giải mã để lấy đúng frame, kể cả video có FPS biến thiên."""
    ds_anh = {}
    for chi_so in range(max(chi_so_can_doc) + 1):
        _kiem_tra_dung(su_kien_dung)
        if not cap.grab():
            raise OSError(f"Không đọc lại được frame nguồn {chi_so}.")
        if chi_so in chi_so_can_doc:
            ok, frame = cap.retrieve()
            if not ok or frame is None:
                raise OSError(f"Không giải mã lại được frame nguồn {chi_so}.")
            ok, anh = cv2.imencode(".png", frame)
            if not ok:
                raise OSError(f"Không mã hóa được ảnh của frame {chi_so}.")
            ds_anh[chi_so] = anh.tobytes()
    return ds_anh


def tim_bien_trong_video(
    duong_dan: Path, bien_tim: str, khoang_giay: tuple[int, int | None],
    xu_ly_frame, su_kien_dung: threading.Event, bao_tien_do,
) -> KetQuaTimVideo | None:
    cap = cv2.VideoCapture(str(duong_dan))
    try:
        if not cap.isOpened():
            raise OSError("Không mở được video.")
        so_frame_metadata = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        tong_frame = int(so_frame_metadata) if math.isfinite(so_frame_metadata) and so_frame_metadata >= 1 else None
        so_frame_da_quet = 0
        bao_tien_do(so_frame_da_quet, tong_frame, None)
        khoang_vet: dict[int, tuple[MocFrame, MocFrame]] = {}
        khoang_ocr: dict[int, tuple[MocFrame, MocFrame]] = {}
        bien_chot = {}
        ds_lo = doc_lo_video_da_luong(
            cap, buoc_frame=1, co_lo=4, su_kien_dung=su_kien_dung, khoang_giay=khoang_giay,
        )
        with closing(ds_lo):
            for _, lo in ds_lo:
                for moc, frame in lo:
                    _kiem_tra_dung(su_kien_dung)
                    quan_sat = xu_ly_frame(frame)
                    for ma_id, bien in quan_sat["bien_chot"].items():
                        dau, _ = khoang_vet.get(ma_id, (moc, moc))
                        khoang_vet[ma_id] = (dau, moc)
                        bien_chot[ma_id] = _chuoi_chu_so_sach(bien)
                    for ma_id, bien in quan_sat["bien_doc_trong_frame"].items():
                        if _chuoi_chu_so_sach(bien) == bien_tim:
                            dau, _ = khoang_ocr.get(ma_id, (moc, moc))
                            khoang_ocr[ma_id] = (dau, moc)
                so_frame_da_quet += len(lo)
                bao_tien_do(so_frame_da_quet, tong_frame, moc[1])
        _kiem_tra_dung(su_kien_dung)
    finally:
        cap.release()

    # Vết đã chốt dùng mọi lần thấy xe. Vết chưa chốt chỉ dùng frame có OCR khớp.
    khoang_khop = [khoang_vet[i] for i, bien in bien_chot.items() if bien == bien_tim]
    khoang_khop.extend(khoang for i, khoang in khoang_ocr.items() if not bien_chot.get(i))
    if not khoang_khop:
        return None
    moc_dau = min(dau for dau, _ in khoang_khop)
    moc_cuoi = max(cuoi for _, cuoi in khoang_khop)
    cap = cv2.VideoCapture(str(duong_dan))
    try:
        ds_anh = _doc_anh_nguon(cap, {moc_dau[0], moc_cuoi[0]}, su_kien_dung)
    finally:
        cap.release()
    _kiem_tra_dung(su_kien_dung)
    return KetQuaTimVideo(duong_dan.name, moc_dau, ds_anh[moc_dau[0]], moc_cuoi, ds_anh[moc_cuoi[0]])


def tao_bo_quan_sat_video(mo_hinh_xe, mo_hinh_bien, bo_svtr_onnx, thiet_bi, conf_xe, conf_bien, imgsz):
    bo_hud = BoTheoDoiVideoHUD()
    bo_theo_doi = BYTETracker(IterableSimpleNamespace(**YAML.load(check_yaml("bytetrack.yaml"))))

    def quan_sat(frame):
        kq = bo_hud.xu_ly_khung_video(
            frame, mo_hinh_xe, mo_hinh_bien, bo_svtr_onnx, thiet_bi, list(LOP_PHUONG_TIEN_COCO),
            nguong_conf_xe=conf_xe, nguong_conf_bien=conf_bien, bat_chuan_hoa=True,
            ve_hud=False, bo_theo_doi=bo_theo_doi, imgsz=imgsz,
        )
        return {
            "bien_chot": {i: bo_hud.ho_so_xe[i]["bien_chot"] for i in kq["id_xe_trong_frame"]},
            "bien_doc_trong_frame": kq["bien_doc_trong_frame"],
        }

    return quan_sat


class HangDoiTimVideo:
    """Mỗi worker giữ tracker riêng và chỉ cập nhật dữ liệu tiến độ/kết quả."""

    def __init__(self, ds_video, bien_tim, khoang_giay, so_video_dong_thoi, tao_bo_quan_sat):
        self.bien_tim = bien_tim
        self.khoang_giay = khoang_giay
        self.su_kien_dung = threading.Event()
        self._khoa = threading.Lock()
        self._tien_do = {}
        pool = ThreadPoolExecutor(max_workers=so_video_dong_thoi, thread_name_prefix="tim-video")
        try:
            self.tac_vu = {
                p: pool.submit(self._chay, p, tao_bo_quan_sat)
                for p in ds_video
            }
        finally:
            pool.shutdown(wait=False)

    def _chay(self, p, tao_bo_quan_sat):
        _kiem_tra_dung(self.su_kien_dung)

        def bao_tien_do(da_doc, tong_frame, giay):
            with self._khoa:
                self._tien_do[p] = (da_doc, tong_frame, giay)

        return tim_bien_trong_video(
            p, self.bien_tim, self.khoang_giay, tao_bo_quan_sat(), self.su_kien_dung, bao_tien_do,
        )

    def lay_tien_do(self):
        with self._khoa:
            return self._tien_do.copy()

    def dang_chay(self):
        return any(not f.done() for f in self.tac_vu.values())

    def dung(self):
        self.su_kien_dung.set()
        for f in self.tac_vu.values():
            f.cancel()
