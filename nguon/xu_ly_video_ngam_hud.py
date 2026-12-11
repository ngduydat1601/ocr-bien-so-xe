"""THỬ NGHIỆM: chạy ngầm bằng đúng pipeline của Video HUD (tìm xe yolo26n + ByteTrack + tìm biển trong từng xe),
không vẽ hình, đọc video theo lô bằng luồng đọc riêng như chế độ quét lô.

- Không sửa lớp nào có sẵn: gọi nguyên BoTheoDoiVideoHUD.xu_ly_khung_video(ve_hud=False) cho từng frame trong lô,
  nên kết quả phải giống hệt mốc HUD (moc_ht0.py). Trên web: lựa chọn "🧪 Thử nghiệm" ở Chế độ xử lý Video.
- Giao diện giống BoQuetVideoBatchTrucTiep (dat_lai, xu_ly_lo_khung_video, lay_danh_sach_chot_duy_nhat,
  lay_danh_sach_xe_chua_nhan_dien, buoc_hien_tai) để sau này nhánh chạy ngầm trên web đổi lớp được dễ dàng.
- Không ổn thì xóa file này, cùng dòng import và nhánh "🧪" trong web_don_gian.py.

Khác chế độ quét lô:
- ByteTrack phải chạy lần lượt từng frame, nên lô chỉ dùng để đọc video song song với AI, không gom lô cho mô hình.
- imgsz không dùng: lớp HUD ghi cứng 640 cho cả tìm xe và tìm biển.
- "bien_ms" trả về là tìm biển + đọc ký tự cộng chung (lớp HUD đo chung hai phần này); "ocr_ms" luôn là 0.
"""
from __future__ import annotations

from ultralytics import YOLO

from nguon.cau_hinh import LOP_PHUONG_TIEN_COCO, PHIEN_BAN_MO_HINH
from nguon.xu_ly_video_hud import BoTheoDoiVideoHUD


class BoQuetVideoNgamHUD:
    """Chạy ngầm theo lô bằng pipeline Video HUD (không vẽ)."""

    def __init__(
        self,
        mo_hinh_xe: YOLO,
        giay_moi_buoc: float,
        ds_ma_lop_xe: list[int] | None = None,
        nguong_conf_xe: float = 0.35,
    ):
        """giay_moi_buoc = buoc_frame / fps (lớp HUD dùng để đo độ dài đoạn video đứng hình)."""
        self.mo_hinh_xe = mo_hinh_xe
        self.giay_moi_buoc = float(giay_moi_buoc)
        self.ds_ma_lop_xe = list(ds_ma_lop_xe) if ds_ma_lop_xe is not None else list(LOP_PHUONG_TIEN_COCO.keys())
        self.nguong_conf_xe = float(nguong_conf_xe)
        self.bo_hud = BoTheoDoiVideoHUD()
        self.buoc_chot_lan_dau: dict[str, tuple[str, int]] = {}  # nhãn hồ sơ -> (biển chốt, bước chốt lần đầu)

    @property
    def buoc_hien_tai(self) -> int:
        return self.bo_hud.buoc_hien_tai

    def dat_lai(self) -> None:
        self.bo_hud.dat_lai(self.mo_hinh_xe)  # xóa hồ sơ và vết ByteTrack khi sang video mới
        self.buoc_chot_lan_dau.clear()

    def _ghi_chot_lan_dau(self) -> None:
        buoc = self.bo_hud.buoc_hien_tai
        for hs in self.bo_hud.ho_so_xe.values():
            if hs["bien_chot"] and hs["nhan"] not in self.buoc_chot_lan_dau:
                self.buoc_chot_lan_dau[hs["nhan"]] = (hs["bien_chot"], buoc)

    def xu_ly_lo_khung_video(
        self,
        ds_khung_bgr: list,
        mo_hinh_bien: YOLO,
        bo_svtr_onnx: tuple,
        thiet_bi: str,
        nguong_conf_bien: float = 0.25,
        imgsz: int = 640,  # không dùng, xem ghi chú đầu file
        bat_chuan_hoa: bool = True,
        model_version: str = PHIEN_BAN_MO_HINH,
    ) -> dict:
        xe_ms = bien_ocr_ms = 0.0
        so_buoc_dung_hinh = 0
        so_xe = 0
        for khung in ds_khung_bgr:
            kq = self.bo_hud.xu_ly_khung_video(
                khung,
                mo_hinh_xe=self.mo_hinh_xe,
                mo_hinh_bien=mo_hinh_bien,
                bo_svtr_onnx=bo_svtr_onnx,
                thiet_bi=thiet_bi,
                ds_ma_lop_xe=self.ds_ma_lop_xe,
                nguong_conf_xe=self.nguong_conf_xe,
                nguong_conf_bien=nguong_conf_bien,
                bat_chuan_hoa=bat_chuan_hoa,
                model_version=model_version,
                ve_hud=False,
                giay_moi_buoc=self.giay_moi_buoc,
            )
            xe_ms += float(kq["xe_ms"])
            bien_ocr_ms += float(kq["bien_ocr_ms"])
            so_buoc_dung_hinh += int(bool(kq["dung_hinh"]))
            so_xe += int(kq["so_xe_khung_hinh"])
            self._ghi_chot_lan_dau()

        so_khung = len(ds_khung_bgr)
        tong_ms = xe_ms + bien_ocr_ms
        return {
            "so_buoc": so_khung,
            "xe_ms": round(xe_ms, 1),
            "bien_ms": round(bien_ocr_ms, 1),
            "ocr_ms": 0.0,
            "tong_ms": round(tong_ms, 1),
            "tb_moi_buoc_ms": round(tong_ms / max(1, so_khung), 2),
            "so_buoc_dung_hinh": so_buoc_dung_hinh,
            "so_xe_trong_lo": so_xe,
            "tong_xe_da_chot_bien": sum(1 for v in self.bo_hud.ho_so_xe.values() if v["bien_chot"]),
            "trang_thai_anh_sang": self.bo_hud.anh_sang.trang_thai,
        }

    def lay_danh_sach_chot_duy_nhat(self, buoc_frame: int = 1, fps: float = 30.0) -> list[dict]:
        return self.bo_hud.lay_danh_sach_chot_duy_nhat(buoc_frame=buoc_frame, fps=fps)

    def lay_danh_sach_xe_chua_nhan_dien(self, buoc_frame: int = 1, fps: float = 30.0) -> list[dict]:
        return self.bo_hud.lay_danh_sach_xe_chua_nhan_dien(buoc_frame=buoc_frame, fps=fps)
