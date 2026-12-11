"""Đóng gói bộ dữ liệu detect_bien_so_v2.zip theo tỷ lệ Replay cân bằng.

Thành phần:
- Train (~5.660 ảnh): 3.600 ô tô/nền trống (giữ toàn bộ 827 ảnh nền trống)
  + ~1.810 xe máy (GroupSplit 75% từ test_xemay_lp_detection, nhãn gốc LP_detection)
  + 250 ảnh hầm xe dulieubiensoxe (chỉ gắn nhãn biển trên thân xe, bỏ ô góc dưới phải).
- Val (~780 ảnh): 500 ô tô/nền trống + ~240 xe máy (10%) + 40 hầm xe.
- Test độc lập (~746 ảnh): 381 ô tô gốc + ~365 xe máy (15%, 0 rò rỉ biển số).
"""

import json
import random
import zipfile
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

THU_MUC_GOC = Path(__file__).resolve().parent
ZIP_GOC = THU_MUC_GOC / "du_lieu" / "detect_bien_so.zip"
THU_MUC_XEMAY = THU_MUC_GOC / "ảnh test" / "test_xemay_lp_detection"
THU_MUC_LP_DETECTION = THU_MUC_GOC / "LP_detection"
THU_MUC_DULIEU_HAM_XE = THU_MUC_GOC / "ảnh test" / "dulieubiensoxe"
THU_MUC_TEST_HAM_XE = THU_MUC_GOC / "ảnh test" / "test_ham_xe_da_duyet"
MO_HINH_EFF = THU_MUC_GOC / "mo_hinh" / "litealpr_yolov8n_eff.pt"

ZIP_DAU_RA = THU_MUC_GOC / "du_lieu" / "detect_bien_so_v2.zip"
TEP_DS_TEST_XEMAY = THU_MUC_GOC / "du_lieu" / "danh_sach_test_xemay_doc_lap_v2.txt"

SO_OTO_TRAIN = 3600
SO_OTO_VAL = 500
SO_OTO_VAL_BG = 50
SO_HAM_XE_TRAIN = 250
SO_HAM_XE_VAL = 40
SEED = 42


def _tach_bien_so_tu_ten(ten_stem: str) -> str:
    """Lấy tiền tố biển số trước dấu '_' để chia GroupSplit không rò rỉ."""
    return ten_stem.split("_", 1)[0].upper()


def _chia_nhom_theo_bien(
    ds_duong_dan: list[Path],
    ty_le_train: float,
    ty_le_val: float,
    bo_ngau_nhien: random.Random,
) -> tuple[list[Path], list[Path], list[Path]]:
    """Chia danh sách ảnh thành train/val/test theo nhóm biển số (không trùng biển giữa các tập)."""
    nhom_theo_bien: dict[str, list[Path]] = defaultdict(list)
    for p in sorted(ds_duong_dan):
        nhom_theo_bien[_tach_bien_so_tu_ten(p.stem)].append(p)

    ds_bien = list(nhom_theo_bien.keys())
    bo_ngau_nhien.shuffle(ds_bien)

    tong_anh = len(ds_duong_dan)
    muc_tieu_train = int(round(tong_anh * ty_le_train))
    muc_tieu_val = int(round(tong_anh * ty_le_val))

    ds_train, ds_val, ds_test = [], [], []
    for bien in ds_bien:
        nhom = nhom_theo_bien[bien]
        if len(ds_train) < muc_tieu_train:
            ds_train.extend(nhom)
        elif len(ds_val) < muc_tieu_val:
            ds_val.extend(nhom)
        else:
            ds_test.extend(nhom)
    return ds_train, ds_val, ds_test


def _doc_anh_unicode(duong_dan: Path) -> np.ndarray | None:
    """Đọc ảnh hỗ trợ đường dẫn có dấu tiếng Việt trên Windows."""
    mang = np.fromfile(str(duong_dan), dtype=np.uint8)
    if mang.size == 0:
        return None
    return cv2.imdecode(mang, cv2.IMREAD_COLOR)


def _ma_hoa_jpg_thu_gon(anh_bgr: np.ndarray, rong_toi_da: int = 1280) -> bytes:
    """Thu gọn ảnh quá lớn (ví dụ 2688x1520 -> 1280x724) giữ nguyên tỷ lệ khung hình."""
    h, w = anh_bgr.shape[:2]
    if w > rong_toi_da:
        ty_le = rong_toi_da / float(w)
        anh_bgr = cv2.resize(anh_bgr, (rong_toi_da, int(round(h * ty_le))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", anh_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    assert ok, "Lỗi nén ảnh JPEG"
    return buf.tobytes()


def _tao_nhan_ham_xe_sach(
    bo_ngau_nhien: random.Random,
    so_train: int,
    so_val: int,
) -> tuple[list[tuple[Path, str]], list[tuple[Path, str]]]:
    """Lấy ảnh hầm xe sạch (không trùng test_ham_xe_da_duyet), chỉ giữ bbox biển thật trên thân xe."""
    bien_test_ham_xe = {
        _tach_bien_so_tu_ten(p.stem)
        for p in THU_MUC_TEST_HAM_XE.glob("*.jpg")
    }
    nhom_ung_vien: dict[str, list[Path]] = defaultdict(list)
    for p in sorted(THU_MUC_DULIEU_HAM_XE.glob("*.jpg")):
        bien = _tach_bien_so_tu_ten(p.stem)
        if bien not in bien_test_ham_xe:
            nhom_ung_vien[bien].append(p)

    # Mỗi biển chọn tối đa 1 ảnh để tăng đa dạng góc chụp và không bị lặp
    ds_ung_vien = [nhom[0] for nhom in nhom_ung_vien.values()]
    bo_ngau_nhien.shuffle(ds_ung_vien)

    mo_hinh_eff = YOLO(str(MO_HINH_EFF), task="detect")
    muc_tieu_tong = so_train + so_val
    ket_qua_sach: list[tuple[Path, str]] = []

    kich_thuoc_lo = 16
    for i in range(0, len(ds_ung_vien), kich_thuoc_lo):
        if len(ket_qua_sach) >= muc_tieu_tong:
            break
        lo_duong_dan = ds_ung_vien[i : i + kich_thuoc_lo]
        lo_anh = []
        lo_hop_le = []
        for p in lo_duong_dan:
            anh = _doc_anh_unicode(p)
            if anh is not None:
                lo_anh.append(anh)
                lo_hop_le.append(p)
        if not lo_anh:
            continue

        ds_du_doan = mo_hinh_eff.predict(lo_anh, imgsz=640, conf=0.25, device="cuda", verbose=False)
        for p, anh, kq in zip(lo_hop_le, lo_anh, ds_du_doan):
            if len(ket_qua_sach) >= muc_tieu_tong:
                break
            h, w = anh.shape[:2]
            box_tren_xe = []
            for box in kq.boxes:
                conf = float(box.conf[0])
                x1, y1, x2, y2 = [float(v) for v in box.xyxy[0]]
                cx = ((x1 + x2) * 0.5) / w
                cy = ((y1 + y2) * 0.5) / h
                bw = (x2 - x1) / w
                bh = (y2 - y1) / h
                # Loại hoàn toàn ô thumbnail ghép trên khung đen góc dưới bên phải
                if cx > 0.70 and cy > 0.60:
                    continue
                if conf >= 0.55 and bw > 0.02 and bh > 0.02:
                    box_tren_xe.append((conf, cx, cy, bw, bh))

            # Chỉ nhận ảnh sạch có đúng 1 biển thật rõ ràng trên thân xe
            if len(box_tren_xe) == 1:
                _, cx, cy, bw, bh = box_tren_xe[0]
                dong_nhan = f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n"
                ket_qua_sach.append((p, dong_nhan))

    assert len(ket_qua_sach) >= muc_tieu_tong, (
        f"Không đủ ảnh hầm xe sạch: chỉ có {len(ket_qua_sach)}/{muc_tieu_tong}"
    )
    return ket_qua_sach[:so_train], ket_qua_sach[so_train : so_train + so_val]


def main() -> None:
    bo_ngau_nhien = random.Random(SEED)

    # 1. Nạp bản đồ nhãn .txt gốc của LP_detection cho tập xe máy
    ban_do_nhan_xm = {p.stem: p for p in THU_MUC_LP_DETECTION.rglob("*.txt")}
    ds_anh_xm = sorted(THU_MUC_XEMAY.glob("*.jpg"))
    for p in ds_anh_xm:
        hau_to = p.stem.split("_", 1)[1] if "_" in p.stem else p.stem
        assert hau_to in ban_do_nhan_xm, f"Thiếu nhãn LP_detection cho {p.name}"

    xm_train, xm_val, xm_test = _chia_nhom_theo_bien(ds_anh_xm, 0.75, 0.10, bo_ngau_nhien)

    # Kiểm tra chắc chắn 0 rò rỉ biển số giữa train / val / test xe máy
    tap_bien_xm_tr = {_tach_bien_so_tu_ten(p.stem) for p in xm_train}
    tap_bien_xm_va = {_tach_bien_so_tu_ten(p.stem) for p in xm_val}
    tap_bien_xm_te = {_tach_bien_so_tu_ten(p.stem) for p in xm_test}
    assert tap_bien_xm_tr.isdisjoint(tap_bien_xm_va), "Rò rỉ biển số giữa train và val xe máy!"
    assert tap_bien_xm_tr.isdisjoint(tap_bien_xm_te), "Rò rỉ biển số giữa train và test xe máy!"
    assert tap_bien_xm_va.isdisjoint(tap_bien_xm_te), "Rò rỉ biển số giữa val và test xe máy!"

    # 2. Tạo nhãn sạch cho 250 train + 40 val ảnh hầm xe (chỉ gắn biển trên thân xe, bỏ ô góc phải)
    print("Đang lọc và tạo nhãn biển thật trên thân xe cho 290 ảnh hầm xe...")
    ham_train, ham_val = _tao_nhan_ham_xe_sach(bo_ngau_nhien, SO_HAM_XE_TRAIN, SO_HAM_XE_VAL)
    print(f"Đã tạo xong nhãn hầm xe: train={len(ham_train)}, val={len(ham_val)}")

    # 3. Đọc và lấy mẫu Replay cân bằng từ detect_bien_so.zip (ô tô/đêm/nền trống)
    with zipfile.ZipFile(ZIP_GOC, "r") as z_goc:
        ds_ten = set(z_goc.namelist())

        def _lay_ds_oto(tap: str) -> tuple[list[str], list[str]]:
            ds_bg, ds_co_bien = [], []
            tien_to = f"images/{tap}/"
            for ten in sorted(ds_ten):
                if ten.startswith(tien_to) and ten.endswith(".jpg"):
                    stem = Path(ten).stem
                    ten_lbl = f"labels/{tap}/{stem}.txt"
                    if ten_lbl not in ds_ten:
                        continue
                    if len(z_goc.read(ten_lbl).strip()) == 0:
                        ds_bg.append(stem)
                    else:
                        ds_co_bien.append(stem)
            return ds_bg, ds_co_bien

        tr_bg, tr_bien = _lay_ds_oto("train")
        va_bg, va_bien = _lay_ds_oto("val")
        te_bg, te_bien = _lay_ds_oto("test")

        # Train ô tô: giữ 100% ảnh nền trống (827) + lấy mẫu 2.773 ảnh có biển -> đủ 3.600
        bo_ngau_nhien.shuffle(tr_bien)
        so_tr_bien = SO_OTO_TRAIN - len(tr_bg)
        oto_train_stems = sorted(tr_bg + tr_bien[:so_tr_bien])

        # Val ô tô: 50 ảnh nền trống + 450 ảnh có biển -> đủ 500
        bo_ngau_nhien.shuffle(va_bg)
        bo_ngau_nhien.shuffle(va_bien)
        oto_val_stems = sorted(va_bg[:SO_OTO_VAL_BG] + va_bien[: SO_OTO_VAL - SO_OTO_VAL_BG])

        # Test ô tô: giữ nguyên 100% (381 ảnh)
        oto_test_stems = sorted(te_bg + te_bien)

        # 4. Đóng gói detect_bien_so_v2.zip
        ZIP_DAU_RA.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(ZIP_DAU_RA, "w", compression=zipfile.ZIP_STORED) as z_moi:
            # Ghi data.yaml mẫu
            noi_dung_yaml = "\n".join([
                "path: /content/detect_bien_so_v2",
                "train: images/train",
                "val: images/val",
                "test: images/test",
                "names:",
                "  0: license_plate",
                "",
            ])
            z_moi.writestr("data.yaml", noi_dung_yaml)

            # 4a. Ghi dữ liệu ô tô Replay (train / val / test)
            for tap, ds_stems in [
                ("train", oto_train_stems),
                ("val", oto_val_stems),
                ("test", oto_test_stems),
            ]:
                for stem in ds_stems:
                    z_moi.writestr(f"images/{tap}/oto_{stem}.jpg", z_goc.read(f"images/{tap}/{stem}.jpg"))
                    z_moi.writestr(f"labels/{tap}/oto_{stem}.txt", z_goc.read(f"labels/{tap}/{stem}.txt"))

            # 4b. Ghi dữ liệu xe máy (train / val / test) với nhãn gốc LP_detection
            for tap, ds_p in [("train", xm_train), ("val", xm_val), ("test", xm_test)]:
                for p in ds_p:
                    hau_to = p.stem.split("_", 1)[1] if "_" in p.stem else p.stem
                    nhan_bytes = ban_do_nhan_xm[hau_to].read_bytes()
                    z_moi.writestr(f"images/{tap}/xm_{p.stem}.jpg", p.read_bytes())
                    z_moi.writestr(f"labels/{tap}/xm_{p.stem}.txt", nhan_bytes)

            # 4c. Ghi dữ liệu hầm xe (train / val) đã lọc sạch chỉ còn nhãn biển trên thân xe
            for tap, ds_ham in [("train", ham_train), ("val", ham_val)]:
                for p, dong_nhan in ds_ham:
                    anh = _doc_anh_unicode(p)
                    assert anh is not None
                    z_moi.writestr(f"images/{tap}/hamxe_{p.stem}.jpg", _ma_hoa_jpg_thu_gon(anh, 1280))
                    z_moi.writestr(f"labels/{tap}/hamxe_{p.stem}.txt", dong_nhan.encode("utf-8"))

            bao_cao = {
                "seed": SEED,
                "train": {
                    "oto_co_bien": so_tr_bien,
                    "oto_nen_trong": len(tr_bg),
                    "oto_tong": len(oto_train_stems),
                    "xemay": len(xm_train),
                    "ham_xe": len(ham_train),
                    "tong": len(oto_train_stems) + len(xm_train) + len(ham_train),
                },
                "val": {
                    "oto_co_bien": SO_OTO_VAL - SO_OTO_VAL_BG,
                    "oto_nen_trong": SO_OTO_VAL_BG,
                    "oto_tong": len(oto_val_stems),
                    "xemay": len(xm_val),
                    "ham_xe": len(ham_val),
                    "tong": len(oto_val_stems) + len(xm_val) + len(ham_val),
                },
                "test": {
                    "oto_tong": len(oto_test_stems),
                    "xemay_doc_lap": len(xm_test),
                    "tong": len(oto_test_stems) + len(xm_test),
                },
                "kiem_tra_ro_ri_bien_xemay": "PASS (0 bien trung giua train/val/test)",
                "kiem_tra_ro_ri_ham_xe": "PASS (0 bien trung voi test_ham_xe_da_duyet)",
            }
            z_moi.writestr("bao_cao_chuan_bi_detect_v2.json", json.dumps(bao_cao, ensure_ascii=False, indent=2))

    # 5. Lưu danh sách tên file test xe máy độc lập để benchmark sạch sau khi train
    TEP_DS_TEST_XEMAY.write_text("\n".join(p.name for p in sorted(xm_test)) + "\n", encoding="utf-8")

    dung_luong_mb = ZIP_DAU_RA.stat().st_size / (1024 * 1024)
    print(f"\nĐÃ ĐÓNG GÓI THÀNH CÔNG: {ZIP_DAU_RA} ({dung_luong_mb:.1f} MB)")
    print(json.dumps(bao_cao, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
