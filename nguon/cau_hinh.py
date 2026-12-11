"""Cấu hình đường dẫn, từ điển OCR, bảng sửa ký tự và tham số mặc định của hệ thống LPR."""

from pathlib import Path


# Đường dẫn thư mục dự án
THU_MUC_GOC = Path(__file__).resolve().parent.parent
THU_MUC_MO_HINH = THU_MUC_GOC / "mo_hinh"

# Đường dẫn mô hình phát hiện & các mô hình OCR trên GPU
MO_HINH_PHUONG_TIEN = THU_MUC_MO_HINH / "yolo26n.pt"
MO_HINH_DETECT = THU_MUC_MO_HINH / "litealpr_yolov8n_eff.pt"
MO_HINH_OCR = THU_MUC_MO_HINH / "ocr_plate_finetuned_v2.onnx"
MO_HINH_MAU_BIEN = THU_MUC_MO_HINH / "phan_loai_mau_bien.npz"
PHIEN_BAN_MO_HINH = "litealpr_yolov8n_eff.pt + ocr_plate_finetuned_v2.onnx"

# Nhãn lớp phương tiện chuẩn COCO cho theo dõi Video HUD (ByteTrack)
LOP_PHUONG_TIEN_COCO = {
    2: "Ô tô",
    7: "Xe tải",
    5: "Xe khách/Xe buýt",
    3: "Xe máy",
}

NHAN_HIEN_THI_DETECT = {
    "litealpr_yolov8n_eff.pt": "LiteALPR YOLOv8n-Eff (litealpr_yolov8n_eff.pt)",
    "litealpr_yolov8n_finetuned.pt": "LiteALPR YOLOv8n Fine-tuned VN (litealpr_yolov8n_finetuned.pt)",
    "yolo_detect_hon_hop.pt": "YOLO Fine-tuned Ô tô + Xe máy (yolo_detect_hon_hop.pt)",
    "yolo26n_bien_so.pt": "YOLO26n biển số (yolo26n_bien_so.pt)",
    "yolo11n_bien_so.pt": "YOLO11n biển số (yolo11n_bien_so.pt)",
    "yolo12n_bien_so.pt": "YOLO12n biển số (yolo12n_bien_so.pt)",
    "yolo11s_bien_so.pt": "YOLO11s biển số (yolo11s_bien_so.pt)",
    "yolov8s_bien_so.pt": "YOLOv8s biển số (yolov8s_bien_so.pt)",
}

# Các checkpoint này dùng FP32 để giữ tọa độ dự đoán ổn định trên CUDA.
TEN_DETECT_BIEN_FP32 = {
    "yolo26n_bien_so.pt", "yolo11n_bien_so.pt", "yolo12n_bien_so.pt", "yolo11s_bien_so.pt", "yolov8s_bien_so.pt",
}

NHAN_HIEN_THI_OCR = {
    "ocr_plate_finetuned_v2.onnx": "FastPlateOCR Fine-tuned v2 (ocr_plate_finetuned_v2.onnx)",
    "ocr_plate_finetuned.onnx": "FastPlateOCR Fine-tuned (ocr_plate_finetuned.onnx)",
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
TY_LE_PADDING_CROP = 0.08
NGUONG_HOP_LE_FORMAT = 0.60
