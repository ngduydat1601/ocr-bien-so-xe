"""Khởi tạo và chạy suy luận 2 mô hình AI: YOLO Detector (litealpr_yolov8n_eff.pt) và SVTR26 ONNX (best.onnx)."""

from collections import defaultdict
import os
from pathlib import Path

import cv2
import numpy as np
import torch

# Đăng ký thư mục DLL CUDA/cuDNN có sẵn của PyTorch trên Windows cho onnxruntime-gpu
_THU_MUC_TORCH_LIB = Path(torch.__file__).resolve().parent / "lib"
if _THU_MUC_TORCH_LIB.exists():
    os.environ["PATH"] = str(_THU_MUC_TORCH_LIB) + os.pathsep + os.environ.get("PATH", "")
    if hasattr(os, "add_dll_directory"):
        os.add_dll_directory(str(_THU_MUC_TORCH_LIB))

import onnxruntime as ort
import logging

from PIL import Image
from torchvision import transforms as T
from torchvision.transforms import functional as F
from ultralytics import YOLO
from ultralytics.utils import LOGGER

from nguon.cau_hinh import (
    KICH_THUOC_FAST_PLATE,
    KICH_THUOC_SVTR_THEO_TY_LE,
    TEN_DETECT_BIEN_FP32,
    TU_DIEN_FAST_PLATE,
    TU_DIEN_LITEALPR,
)

LOGGER.setLevel(logging.ERROR)


_CHUAN_HOA_TENSOR = T.Compose([T.ToTensor(), T.Normalize(0.5, 0.5)])


def nap_mo_hinh_yolo(duong_dan: str) -> YOLO:
    """Nạp mô hình YOLO phát hiện biển số (litealpr_yolov8n_eff.pt)."""
    return YOLO(duong_dan, task="detect")


def dung_fp16_yolo(mo_hinh: YOLO, thiet_bi: str) -> bool:
    ten_model = Path(getattr(mo_hinh, "ckpt_path", None) or "").name
    return thiet_bi != "cpu" and ten_model not in TEN_DETECT_BIEN_FP32


def nap_svtr26_onnx(duong_dan_onnx: str) -> tuple[ort.InferenceSession, str]:
    """Nạp mô hình SVTR26-Tiny ONNX đọc ký tự biển số Việt Nam."""
    san_co = ort.get_available_providers()
    providers = []
    if "CUDAExecutionProvider" in san_co:
        providers.append(("CUDAExecutionProvider", {"cudnn_conv_algo_search": "HEURISTIC"}))
    if "CPUExecutionProvider" in san_co:
        providers.append("CPUExecutionProvider")
    tuy_chon = ort.SessionOptions()
    tuy_chon.intra_op_num_threads = 2
    sess = ort.InferenceSession(duong_dan_onnx, sess_options=tuy_chon, providers=providers or ["CPUExecutionProvider"])
    return sess, sess.get_inputs()[0].name


def _tien_xu_ly_svtr26(anh_crop: np.ndarray) -> tuple[tuple[int, int], np.ndarray]:
    """Chuyển ảnh BGR crop sang tensor chuẩn hóa (3, H, W) theo tỷ lệ khung biển số."""
    img = Image.fromarray(cv2.cvtColor(anh_crop, cv2.COLOR_BGR2RGB))
    w, h = img.size
    ratio = max(1, min(4, int(round(float(w) / max(1.0, float(h))))))
    img_w, img_h = KICH_THUOC_SVTR_THEO_TY_LE[ratio - 1]
    resized = F.resize(img, (img_h, img_w), interpolation=T.InterpolationMode.BICUBIC)
    return (img_w, img_h), _CHUAN_HOA_TENSOR(resized).numpy()


def _giai_ma_ctc(probs: np.ndarray) -> tuple[str, float]:
    """Giải mã CTC cho 1 ma trận xác suất (T, C)."""
    if float(np.max(probs)) > 1.05 or float(np.min(probs)) < -0.05:
        exp_l = np.exp(probs - np.max(probs, axis=-1, keepdims=True))
        probs = exp_l / np.sum(exp_l, axis=-1, keepdims=True)

    indices = np.argmax(probs, axis=-1)
    max_probs = np.max(probs, axis=-1)

    ky_tu, diem = [], []
    truoc = -1
    for idx, sc in zip(indices, max_probs):
        if idx != 0 and idx != truoc and idx < len(TU_DIEN_LITEALPR):
            ky_tu.append(TU_DIEN_LITEALPR[idx])
            diem.append(float(sc))
        truoc = idx
    return "".join(ky_tu), (float(np.mean(diem)) if diem else 0.0)


def la_model_fast_plate(sess: ort.InferenceSession) -> bool:
    """Nhận diện tự động model ONNX kiến trúc FastPlateOCR (đầu vào NHWC uint8 64x128x3)."""
    dau_vao = sess.get_inputs()[0]
    return (
        dau_vao.type == "tensor(uint8)"
        and len(dau_vao.shape) == 4
        and dau_vao.shape[1] == KICH_THUOC_FAST_PLATE[1]
        and dau_vao.shape[2] == KICH_THUOC_FAST_PLATE[0]
    )


def _tien_xu_ly_fast_plate(anh_crop: np.ndarray) -> np.ndarray:
    """Chuyển ảnh BGR crop sang RGB uint8 kích thước (64, 128, 3) cho FastPlateOCR."""
    rgb = cv2.cvtColor(anh_crop, cv2.COLOR_BGR2RGB)
    return cv2.resize(rgb, KICH_THUOC_FAST_PLATE, interpolation=cv2.INTER_LINEAR)


def _giai_ma_fast_plate(preds_2d: np.ndarray) -> tuple[str, float]:
    """Giải mã đầu ra (10, 37) của FastPlateOCR thành chuỗi ký tự và độ tin cậy trung bình."""
    if float(np.max(preds_2d)) > 1.05 or float(np.min(preds_2d)) < -0.05:
        exp_l = np.exp(preds_2d - np.max(preds_2d, axis=-1, keepdims=True))
        preds_2d = exp_l / np.sum(exp_l, axis=-1, keepdims=True)
    indices = np.argmax(preds_2d, axis=-1)
    max_probs = np.max(preds_2d, axis=-1)
    ky_tu, diem = [], []
    for idx, sc in zip(indices, max_probs):
        ch = TU_DIEN_FAST_PLATE[int(idx)]
        if ch != "_":
            ky_tu.append(ch)
            diem.append(float(sc))
    return "".join(ky_tu), (float(np.mean(diem)) if diem else 0.0)


def doc_ky_tu_bang_svtr26(
    anh_crop: np.ndarray,
    sess: ort.InferenceSession,
    input_name: str,
) -> tuple[str, float]:
    """Chạy suy luận OCR ONNX cho 1 ảnh crop đơn lẻ (tự tương thích SVTR26 và FastPlateOCR)."""
    if la_model_fast_plate(sess):
        khung_rgb = _tien_xu_ly_fast_plate(anh_crop)
        preds = sess.run(None, {input_name: khung_rgb[np.newaxis, ...]})[0]
        return _giai_ma_fast_plate(preds[0])
    _, tensor_3d = _tien_xu_ly_svtr26(anh_crop)
    preds = sess.run(None, {input_name: tensor_3d[np.newaxis, ...]})[0]
    return _giai_ma_ctc(preds[0])


def doc_lo_ky_tu_svtr26(
    ds_anh_crop: list[np.ndarray],
    sess: ort.InferenceSession,
    input_name: str,
) -> list[tuple[str, float]]:
    """Chạy suy luận OCR ONNX theo lô (tự tương thích SVTR26 và FastPlateOCR)."""
    if not ds_anh_crop:
        return []

    ket_qua: list[tuple[str, float]] = [("", 0.0)] * len(ds_anh_crop)
    if la_model_fast_plate(sess):
        for vi_tri_lo in range(0, len(ds_anh_crop), 32):
            manh = ds_anh_crop[vi_tri_lo : vi_tri_lo + 32]
            batch_anh = np.stack([_tien_xu_ly_fast_plate(c) for c in manh], axis=0)
            preds = sess.run(None, {input_name: batch_anh})[0]
            for j, pred_don in enumerate(preds):
                ket_qua[vi_tri_lo + j] = _giai_ma_fast_plate(pred_don)
        return ket_qua

    nhom_theo_co: dict[tuple[int, int], list[tuple[int, np.ndarray]]] = defaultdict(list)

    for vi_tri, crop in enumerate(ds_anh_crop):
        kich_co, tensor_3d = _tien_xu_ly_svtr26(crop)
        nhom_theo_co[kich_co].append((vi_tri, tensor_3d))

    for danh_sach in nhom_theo_co.values():
        for vi_tri_lo in range(0, len(danh_sach), 32):
            manh = danh_sach[vi_tri_lo : vi_tri_lo + 32]
            batch_tensor = np.stack([muc[1] for muc in manh], axis=0)
            preds = sess.run(None, {input_name: batch_tensor})[0]
            for (vi_tri, _), pred_don in zip(manh, preds):
                ket_qua[vi_tri] = _giai_ma_ctc(pred_don)

    return ket_qua
