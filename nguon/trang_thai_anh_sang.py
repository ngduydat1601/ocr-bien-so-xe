"""Nhận biết trạng thái ánh sáng của cảnh video: ban ngày / đêm có màu / đêm hồng ngoại.

Chỉ ghi nhận (số giây ở từng trạng thái, các lần đổi trạng thái); chưa nối vào nhánh nhận diện nào,
nên không làm đổi kết quả đọc biển.
- Đêm hồng ngoại: khung đơn sắc (la_anh_don_sac) — đó là quyết định của chính camera.
- Đêm có màu: trung vị độ sáng vùng giữa của ảnh xám 160x80 (ảnh đã có từ bước phát hiện đứng hình)
  thấp hơn ngưỡng. Ngưỡng này là ngưỡng TẠM (xem cau_hinh.py).
- Trạng thái ban đầu quyết định theo vài giây đầu; sau đó phải giữ đủ lâu mới đổi, để đèn pha
  hay một đoạn cảnh tối ngắn không làm bật tắt liên tục.
"""

from collections import deque

import numpy as np

from nguon.cau_hinh import (
    ANH_SANG_DO_LECH_KHUNG_TRONG,
    ANH_SANG_GIAY_CUA_SO_TRUNG_VI,
    ANH_SANG_GIAY_GIU_DOI_HONG_NGOAI,
    ANH_SANG_GIAY_GIU_DOI_SANG_TOI,
    ANH_SANG_GIAY_KHOI_DAU,
    ANH_SANG_GIAY_KIEM_TRA_DON_SAC,
    ANH_SANG_GIAY_LAY_MAU,
    ANH_SANG_NGUONG_DEM_MAU,
)
from nguon.tien_xu_ly import la_anh_don_sac

NGAY = "NGAY"
DEM_MAU = "DEM_MAU"
DEM_IR = "DEM_IR"


class BoNhanBietAnhSang:
    def __init__(self) -> None:
        self.dat_lai()

    def dat_lai(self) -> None:
        self.trang_thai: str | None = None
        self.so_giay_theo_trang_thai: dict[str, float] = {NGAY: 0.0, DEM_MAU: 0.0, DEM_IR: 0.0}
        self.ds_doi_trang_thai: list[tuple[float, str]] = []  # (giây đã xét, trạng thái mới)
        self._giay = 0.0  # thời gian video đã xét (không tính frame đứng hình vì HUD không gọi ở các frame đó)
        self._giay_kiem_tra_don_sac = -1e9
        self._giay_lay_mau = -1e9
        self._la_don_sac = False
        self._quan_sat = NGAY
        self._do_sang: deque[tuple[float, float]] = deque()
        self._ung_vien: str | None = None
        self._giay_ung_vien = 0.0

    def cap_nhat(self, chu_ky_xam: np.ndarray, khung_bgr: np.ndarray, giay_moi_buoc: float) -> str:
        """chu_ky_xam: ảnh xám 160x80 của frame hiện tại (bước phát hiện đứng hình đã tạo).
        khung_bgr: khung dùng để kiểm tra đơn sắc (HUD truyền khung 1280 px)."""
        giay_moi_buoc = max(1e-3, float(giay_moi_buoc))
        self._giay += giay_moi_buoc

        # Đo thưa (mỗi ANH_SANG_GIAY_LAY_MAU giây); giữa hai lần đo dùng lại quan sát gần nhất. Mọi thời gian giữ tính bằng giây
        # nên kết quả không phụ thuộc số bước, còn chi phí trung bình mỗi bước giảm nhiều.
        if self._giay - self._giay_lay_mau >= ANH_SANG_GIAY_LAY_MAU:
            self._do_mot_lan(chu_ky_xam, khung_bgr)
        while self._do_sang and self._giay - self._do_sang[0][0] > ANH_SANG_GIAY_CUA_SO_TRUNG_VI:
            self._do_sang.popleft()
        if not self._do_sang:  # chưa có khung nào mang thông tin (hoặc cả cửa sổ là khung trống): giữ nguyên
            if self.trang_thai is not None:
                self.so_giay_theo_trang_thai[self.trang_thai] += giay_moi_buoc
            return self.trang_thai
        quan_sat = self._quan_sat

        if self.trang_thai is None or self._giay <= ANH_SANG_GIAY_KHOI_DAU:
            # Khởi đầu: theo sát quan sát trong vài giây đầu (video ngắn / stream mở lúc đêm không bị gắn ban ngày)
            self._dat_trang_thai(quan_sat)
        elif quan_sat == self.trang_thai:
            self._ung_vien = None
        else:
            if quan_sat != self._ung_vien:
                self._ung_vien = quan_sat
                self._giay_ung_vien = 0.0
            self._giay_ung_vien += giay_moi_buoc
            # Vào / ra hồng ngoại là camera tự chuyển => chỉ cần giữ ngắn; đổi ngày <-> đêm có màu phải giữ lâu
            giu = (
                ANH_SANG_GIAY_GIU_DOI_HONG_NGOAI
                if DEM_IR in (quan_sat, self.trang_thai)
                else ANH_SANG_GIAY_GIU_DOI_SANG_TOI
            )
            if self._giay_ung_vien >= giu:
                self._dat_trang_thai(quan_sat)

        self.so_giay_theo_trang_thai[self.trang_thai] += giay_moi_buoc
        return self.trang_thai

    def _do_mot_lan(self, chu_ky_xam: np.ndarray, khung_bgr: np.ndarray) -> None:
        # Khung trống (đen / xám đều: chuyển cảnh, mất tín hiệu) không mang thông tin ánh sáng.
        # la_anh_don_sac coi khung đen là đơn sắc => bỏ qua khung này, bước sau đo lại (ảnh hồng ngoại thật vẫn có biển, đèn sáng).
        # Lấy thưa một nửa theo mỗi chiều cho nhanh (ảnh 160x80 -> 80x40 điểm, đủ cho trung vị / độ lệch chuẩn)
        if float(np.std(chu_ky_xam[::2, ::2])) < ANH_SANG_DO_LECH_KHUNG_TRONG:
            return
        self._giay_lay_mau = self._giay
        if self._giay - self._giay_kiem_tra_don_sac >= ANH_SANG_GIAY_KIEM_TRA_DON_SAC:
            self._giay_kiem_tra_don_sac = self._giay
            # la_anh_don_sac tự lấy mẫu 1/4 mỗi chiều; truyền khung đã lấy thưa 1/2 để giảm chi phí (khoảng 3 ms -> dưới 1 ms)
            self._la_don_sac = bool(la_anh_don_sac(khung_bgr[::2, ::2]))
        # Vùng giữa: bỏ 10% trên / dưới (chữ ngày giờ, nắp capô)
        cao = chu_ky_xam.shape[0]
        self._do_sang.append((self._giay, float(np.median(chu_ky_xam[cao // 10 : cao - cao // 10 : 2, ::2]))))
        while self._do_sang and self._giay - self._do_sang[0][0] > ANH_SANG_GIAY_CUA_SO_TRUNG_VI:
            self._do_sang.popleft()
        do_sang = float(np.median([v for _, v in self._do_sang]))
        if self._la_don_sac:
            self._quan_sat = DEM_IR
        elif do_sang < ANH_SANG_NGUONG_DEM_MAU:
            self._quan_sat = DEM_MAU
        else:
            self._quan_sat = NGAY

    def _dat_trang_thai(self, moi: str) -> None:
        self._ung_vien = None
        self._giay_ung_vien = 0.0
        if moi != self.trang_thai:
            self.trang_thai = moi
            self.ds_doi_trang_thai.append((round(self._giay, 2), moi))
