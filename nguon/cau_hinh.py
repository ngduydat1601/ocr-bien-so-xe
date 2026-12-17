"""Cấu hình đường dẫn, từ điển OCR, bảng sửa ký tự và tham số mặc định của hệ thống LPR."""

from pathlib import Path


# Đường dẫn thư mục dự án
THU_MUC_GOC = Path(__file__).resolve().parent.parent
THU_MUC_MO_HINH = THU_MUC_GOC / "mo_hinh"

# Đường dẫn mô hình phát hiện & các mô hình OCR trên GPU
MO_HINH_PHUONG_TIEN = THU_MUC_MO_HINH / "yolo26n_4class.pt"
MO_HINH_DETECT = THU_MUC_MO_HINH / "litealpr_yolov8n_eff.pt"
MO_HINH_OCR = THU_MUC_MO_HINH / "ocr_plate_finetuned_v3.onnx"
MO_HINH_MAU_BIEN = THU_MUC_MO_HINH / "phan_loai_mau_bien.npz"
PHIEN_BAN_MO_HINH = "litealpr_yolov8n_eff.pt + ocr_plate_finetuned_v3.onnx"

# Nhãn lớp phương tiện chuẩn của model yolo26n_4class.pt (4 class)
LOP_PHUONG_TIEN_COCO = {
    0: "Xe máy",
    1: "Ô tô",
    2: "Xe tải",
    3: "Xe khách",
}

# Nhãn lớp phương tiện trên model yolo26n.pt gốc (COCO 80 class)
LOP_PHUONG_TIEN_GOC_COCO = {
    2: "Ô tô",
    3: "Xe máy",
    5: "Xe khách",
    7: "Xe tải",
}

NHAN_HIEN_THI_PHUONG_TIEN = {
    "yolo26n_4class.pt": "YOLO26n 4-class (yolo26n_4class.pt)",
    "yolo26n.pt": "YOLO26n Gốc COCO (yolo26n.pt)",
}


def lay_bang_lop_phuong_tien(ten_file: str) -> dict[int, str]:
    """Trả về bảng ánh xạ ID lớp -> tên xe phù hợp với model 4-class hoặc model COCO gốc."""
    return LOP_PHUONG_TIEN_COCO if "4class" in ten_file.lower() else LOP_PHUONG_TIEN_GOC_COCO

NHAN_HIEN_THI_DETECT = {
    "litealpr_yolov8n_eff.pt": "LiteALPR YOLOv8n-Eff (litealpr_yolov8n_eff.pt)",
    "litealpr_yolov8n_finetuned_v2.pt": "LiteALPR YOLOv8n Fine-tuned VN v2 (litealpr_yolov8n_finetuned_v2.pt)",
    "yolo_detect_hon_hop.pt": "YOLO Fine-tuned Ô tô + Xe máy (yolo_detect_hon_hop.pt)",
}

NHAN_HIEN_THI_OCR = {
    "ocr_plate_finetuned_v3.onnx": "FastPlateOCR Fine-tuned v3 (ocr_plate_finetuned_v3.onnx)",
    "svtr26_hon_hop.onnx": "SVTR26 Ô tô + Xe máy (svtr26_hon_hop.onnx)",
    "svtr26_oto.onnx": "SVTR26 Fine-tuned Ô tô (svtr26_oto.onnx)",
    "best.onnx": "SVTR26 Fine-tuned Xe máy (best.onnx)",
}

# Từ điển chính chủ của SVTR26-Tiny (index 0 là CTC blank)
TU_DIEN_LITEALPR = ["<blank>"] + list("0123456789ABCDĐEFGHIJKLMNOPQRSTUVWXYZ")
KICH_THUOC_SVTR_THEO_TY_LE = [[64, 64], [96, 48], [112, 40], [128, 32]]

# Từ điển và kích thước đầu vào của FastPlateOCR (64x128 RGB uint8, 10 slot)
TU_DIEN_FAST_PLATE = "0123456789ABCDEFGHIJKLMNOPQRSTUVXYZ-_"
KICH_THUOC_FAST_PLATE = (128, 64)

# Bảng ánh xạ sửa lỗi nhầm ký tự theo ngữ cảnh vị trí biển số Việt Nam
SANG_SO = {
    "O": "0", "D": "0", "Q": "0", "I": "1", "L": "1", "T": "1",
    "Z": "2", "A": "4", "S": "5", "G": "6", "B": "8",
}
SANG_CHU = {
    "0": "D", "2": "Z", "4": "A", "5": "S", "6": "G", "8": "B",
}
# Các chữ cái không dùng làm ký tự seri biển số Việt Nam
SERI_KHONG_HOP_LE = {"I", "O", "Q", "W"}
# Vị trí thứ 4 trên biển 8-9 ký tự có thể là chữ cái (xe máy 50cc/điện AB, MD... hoặc ô tô LD, RM...)
# nên chỉ sửa các ký tự không bao giờ cấp làm seri (I, O, Q) sang số (1, 0)
SUA_VI_TRI_3 = {"I": "1", "O": "0", "Q": "0"}

# Tham số xử lý mặc định
TY_LE_PADDING_CROP = 0.035
NGUONG_HOP_LE_FORMAT = 0.60

# Ghép vết Video quét lô: chặn nhánh "gộp chỉ theo vị trí" khi xe sau dừng đúng chỗ xe trước vừa rời
GOP_VET_LECH_KHAC_XE = 3     # chuỗi mới lệch >= 3 ký tự so với chuỗi mạnh của vết => coi là xe khác
GOP_VET_SO_LAN_MANH = 3      # vết được coi là "mạnh" khi chuỗi chính đã đọc >= 3 lần
GOP_VET_CONF_TACH = 0.90     # chỉ tách khi lần đọc mới đủ tự tin

# Phát hiện video đứng hình (luồng ghi / stream bị treo, lặp lại 1 frame nhiều giây rồi nhảy cóc)
NGUONG_FRAME_LAP = 0.10        # sai khác TB (ảnh xám 160x80) dưới mức này => frame lặp
NGUONG_NHAY_SAU_DUNG = 2.0     # frame đầu tiên sau đoạn lặp sai khác >= mức này => hình đã nhảy cóc
GIAY_DUNG_HINH_TOI_THIEU = 1.0 # đoạn lặp kéo dài >= số giây này mới coi là đứng hình
SO_BUOC_THEO_DOI_SAU_DUNG = 3     # số bước CÓ thay đổi sau đoạn đứng hình vẫn được phép xóa track
NGUONG_NHAY_TRE_SAU_DUNG = 8.0    # ngưỡng cho bước 2..N (cao hơn để không nhầm với xe vừa lăn bánh)
GIAY_CUA_SO_SAU_DUNG = 1.0        # cửa sổ tự đóng sau số giây này (tính cả frame lặp xen giữa)
GIAY_QUET_LAI_SAU_DUNG = 1.0      # sau mọi đoạn lặp >= GIAY_DUNG_HINH_TOI_THIEU, bỏ chu kỳ nghỉ trong khoảng giây này
SO_BUOC_CHO_TACH_HO_SO = 6        # tách hồ sơ khi 1 ID ByteTrack chuyển sang xe khác

# Bộ nhận biết trạng thái ánh sáng (nguon/trang_thai_anh_sang.py)
ANH_SANG_NGUONG_DEM_MAU = 58.0
ANH_SANG_GIAY_CUA_SO_TRUNG_VI = 10.0
ANH_SANG_GIAY_KHOI_DAU = 5.0
ANH_SANG_GIAY_GIU_DOI_SANG_TOI = 60.0
ANH_SANG_GIAY_GIU_DOI_HONG_NGOAI = 2.0
ANH_SANG_GIAY_LAY_MAU = 0.5
ANH_SANG_GIAY_KIEM_TRA_DON_SAC = 1.0
ANH_SANG_DO_LECH_KHUNG_TRONG = 2.0
