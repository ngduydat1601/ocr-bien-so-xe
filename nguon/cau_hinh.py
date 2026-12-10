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
    5: "Xe buýt",
    3: "Xe máy",
}

NHAN_HIEN_THI_DETECT = {
    "litealpr_yolov8n_eff.pt": "LiteALPR YOLOv8n-Eff (litealpr_yolov8n_eff.pt)",
    "litealpr_yolov8n_finetuned.pt": "LiteALPR YOLOv8n Fine-tuned VN (litealpr_yolov8n_finetuned.pt)",
    "yolo_detect_hon_hop.pt": "YOLO Fine-tuned Ô tô + Xe máy (yolo_detect_hon_hop.pt)",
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

# Ghép vết Video quét lô: chặn nhánh "gộp chỉ theo vị trí" khi xe sau dừng đúng chỗ xe trước vừa rời
GOP_VET_LECH_KHAC_XE = 3     # chuỗi mới lệch >= 3 ký tự so với chuỗi mạnh của vết => coi là xe khác
GOP_VET_SO_LAN_MANH = 3      # vết được coi là "mạnh" khi chuỗi chính đã đọc >= 3 lần
GOP_VET_CONF_TACH = 0.90     # chỉ tách khi lần đọc mới đủ tự tin

# Phát hiện video đứng hình (luồng ghi / stream bị treo, lặp lại 1 frame nhiều giây rồi nhảy cóc)
NGUONG_FRAME_LAP = 0.10        # sai khác TB (ảnh xám 160x80) dưới mức này => frame lặp
NGUONG_NHAY_SAU_DUNG = 2.0     # frame đầu tiên sau đoạn lặp sai khác >= mức này => hình đã nhảy cóc
GIAY_DUNG_HINH_TOI_THIEU = 1.0 # đoạn lặp kéo dài >= số giây này mới coi là đứng hình
# Cửa sổ theo dõi sau đứng hình: đoạn đứng hình có thể kết thúc bằng 1-2 frame chuyển tiếp (đổi nhẹ) rồi mới nhảy cóc thật.
# Đo trên 3 video ngày: nhảy trễ 29-49; cửa sổ không phải đứng hình cao nhất 3.77
SO_BUOC_THEO_DOI_SAU_DUNG = 3     # số bước CÓ thay đổi sau đoạn đứng hình vẫn được phép xóa track
NGUONG_NHAY_TRE_SAU_DUNG = 8.0    # ngưỡng cho bước 2..N (cao hơn để không nhầm với xe vừa lăn bánh)
GIAY_CUA_SO_SAU_DUNG = 1.0        # cửa sổ tự đóng sau số giây này (tính cả frame lặp xen giữa)
# Quét lại sau đứng hình: sau mọi đoạn lặp >= GIAY_DUNG_HINH_TOI_THIEU, cảnh có thể đã đổi => quét biển mọi ID (bỏ chu kỳ nghỉ)
GIAY_QUET_LAI_SAU_DUNG = 1.0
# Tách hồ sơ khi 1 ID ByteTrack chuyển sang xe khác (dùng chung GOP_VET_LECH_KHAC_XE, GOP_VET_CONF_TACH)
SO_BUOC_CHO_TACH_HO_SO = 6        # chuỗi lạ phải được đọc lại trong vòng số bước này mới tách

# Bộ nhận biết trạng thái ánh sáng (nguon/trang_thai_anh_sang.py): hiện chỉ ghi nhận, chưa nối vào nhánh nhận diện nào
# TẠM, chờ video trạm ban đêm: ngưỡng đêm có màu chọn từ video trạm ban ngày (14h nắng) và camera hành trình ban đêm.
# Đo 10/12/2026 (trung vị trượt 10 s): ngày thấp nhất 57.5 (p1 63.5, đã bỏ frame đứng hình); đêm camera hành trình p95 57, cao nhất 68.5.
# Hai nhóm chồng lấn; thời gian giữ 60 s làm mọi video ngày luôn ở ban ngày và mọi video đêm ở đêm có màu với ngưỡng 50-62.
ANH_SANG_NGUONG_DEM_MAU = 58.0           # trung vị độ sáng vùng giữa (ảnh xám 160x80, trung vị trượt) dưới mức này => đêm có màu
ANH_SANG_GIAY_CUA_SO_TRUNG_VI = 10.0     # lấy trung vị độ sáng trong số giây gần nhất (che đi xe tối màu che khung, đèn pha)
ANH_SANG_GIAY_KHOI_DAU = 5.0             # trong số giây đầu, trạng thái theo sát quan sát (video ngắn / stream mở lúc đêm)
ANH_SANG_GIAY_GIU_DOI_SANG_TOI = 60.0    # sau khởi đầu, đổi ngày <-> đêm có màu phải giữ đủ số giây này
ANH_SANG_GIAY_GIU_DOI_HONG_NGOAI = 2.0   # vào / ra đêm hồng ngoại (camera tự chuyển, kéo dài nhiều phút) chỉ cần giữ ngắn
ANH_SANG_GIAY_LAY_MAU = 0.5              # đo độ sáng / khung trống mỗi số giây này (giữa hai lần đo dùng lại quan sát cũ)
ANH_SANG_GIAY_KIEM_TRA_DON_SAC = 1.0    # kiểm tra ảnh đơn sắc (la_anh_don_sac) mỗi số giây này (giữ 2 s => ít nhất 2 lần kiểm tra)
ANH_SANG_DO_LECH_KHUNG_TRONG = 2.0       # ảnh xám 160x80 có độ lệch chuẩn dưới mức này => khung trống (đen / xám đều), bỏ qua
