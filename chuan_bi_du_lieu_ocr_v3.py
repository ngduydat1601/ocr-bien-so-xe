"""Chuẩn bị bộ dữ liệu huấn luyện FastPlateOCR v3 (`du_lieu/ocr_bien_so_v3.zip`).

Kết hợp:
  1. Toàn bộ 9.607 mẫu ô tô sạch từ `du_lieu/ocr_bien_so/split_train.csv`.
  2. Hard Example Mining bằng `ocr_plate_finetuned_v2.onnx`: lặp 2x các ca ô tô đọc sai 1–2 ký tự
     hoặc đọc đúng nhưng `ocr_conf < 0.85` (bỏ qua lặp các ca lệch >= 3 ký tự để tránh nhãn nhiễu).
  3. Trộn thêm ảnh xe máy sạch từ `du_lieu/tap_finetune_hon_hop/` (không trùng biển với mọi tập test/val),
     tăng trọng số (2x–4x) cho ca khó và chữ cái hiếm (`X`, `Y`, ...), đẩy tổng mẫu xe máy lên ~3.200–3.600.
  4. Xuất `split_train.csv`, `split_val.csv`, `split_val_oto.csv`, `split_val_xemay.csv`, `split_test.csv`,
     `bao_cao_chuan_bi_ocr_v3.json` và nén thành `du_lieu/ocr_bien_so_v3.zip`.
"""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import random
import shutil
import time
import zipfile

from nguon.cau_hinh import THU_MUC_GOC, THU_MUC_MO_HINH, TU_DIEN_FAST_PLATE
from nguon.mo_hinh_ai import doc_lo_ky_tu_svtr26, nap_svtr26_onnx
from nguon.tien_xu_ly import doc_anh_unicode, trich_nhan_tu_ten_file
from nguon.xuat_bao_cao import lam_sach_bien_so

DUOI_ANH_HOP_LE = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
BANG_CHU_CAI_HOP_LE = set(TU_DIEN_FAST_PLATE) - {"_"}
KY_TU_HIEM_XE_MAY = {"Y", "P", "S", "T", "U", "V", "Z"}

THU_MUC_OCR_V2 = THU_MUC_GOC / "du_lieu" / "ocr_bien_so"
THU_MUC_HON_HOP = THU_MUC_GOC / "du_lieu" / "tap_finetune_hon_hop"
THU_MUC_ANH_TEST = THU_MUC_GOC / "ảnh test"
MO_HINH_OCR_V2 = THU_MUC_MO_HINH / "ocr_plate_finetuned_v2.onnx"

THU_MUC_XUAT_MAC_DINH = THU_MUC_GOC / "du_lieu" / "ocr_bien_so_v3"
FILE_ZIP_MAC_DINH = THU_MUC_GOC / "du_lieu" / "ocr_bien_so_v3.zip"


def _lam_sach_nhan_fast_plate(chuoi: str | None) -> str | None:
    """Chuẩn hóa nhãn biển số (6–10 ký tự thuộc từ điển FastPlateOCR, không chứa '_')."""
    if not chuoi:
        return None
    nhan = lam_sach_bien_so(chuoi.replace("Đ", "D").replace("đ", "D"))
    if not (6 <= len(nhan) <= 10):
        return None
    if not all(ch in BANG_CHU_CAI_HOP_LE for ch in nhan):
        return None
    return nhan


def _khoang_cach_edit(chuoi_a: str, chuoi_b: str) -> int:
    """Tính khoảng cách chỉnh sửa Levenshtein giữa 2 chuỗi ký tự."""
    if chuoi_a == chuoi_b:
        return 0
    if not chuoi_a:
        return len(chuoi_b)
    if not chuoi_b:
        return len(chuoi_a)
    hang_truoc = list(range(len(chuoi_b) + 1))
    for i, ch_a in enumerate(chuoi_a, start=1):
        hang_nay = [i]
        for j, ch_b in enumerate(chuoi_b, start=1):
            chi_phi = 0 if ch_a == ch_b else 1
            hang_nay.append(min(hang_nay[-1] + 1, hang_truoc[j] + 1, hang_truoc[j - 1] + chi_phi))
        hang_truoc = hang_nay
    return hang_truoc[-1]


def _doc_csv_ocr(duong_dan_csv: Path) -> list[tuple[str, str]]:
    """Đọc các dòng `(image_path, plate_text)` từ tệp CSV FastPlateOCR."""
    ds: list[tuple[str, str]] = []
    with duong_dan_csv.open("r", encoding="utf-8", newline="") as f:
        for dong in csv.DictReader(f):
            duong_anh = (dong.get("image_path") or "").strip().replace("\\", "/")
            nhan = _lam_sach_nhan_fast_plate(dong.get("plate_text"))
            if duong_anh and nhan:
                ds.append((duong_anh, nhan))
    return ds


def _ghi_csv_ocr(duong_dan_csv: Path, ds_dong: list[tuple[str, str]]) -> None:
    """Ghi danh sách `(image_path, plate_text)` ra tệp CSV chuẩn FastPlateOCR."""
    duong_dan_csv.parent.mkdir(parents=True, exist_ok=True)
    with duong_dan_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image_path", "plate_text"])
        writer.writerows(ds_dong)


def _tap_bien_thu_muc_test(thu_muc: Path) -> set[str]:
    """Thu thập toàn bộ biển số sạch từ tên tệp ảnh trong 1 thư mục test độc lập."""
    tap_bien: set[str] = set()
    if not thu_muc.exists():
        return tap_bien
    for p in thu_muc.iterdir():
        if p.is_file() and p.suffix.lower() in DUOI_ANH_HOP_LE:
            nhan = trich_nhan_tu_ten_file(p.name)
            if nhan:
                tap_bien.add(lam_sach_bien_so(nhan))
    return tap_bien


def _doc_nhan_xe_may_hon_hop(ten_tap: str) -> list[tuple[Path, str]]:
    """Đọc các mẫu xe máy (`xm_*`) hợp lệ từ `du_lieu/tap_finetune_hon_hop/<ten_tap>`."""
    tep_nhan = THU_MUC_HON_HOP / ten_tap
    if not tep_nhan.exists():
        return []
    ket_qua: list[tuple[Path, str]] = []
    for dong in tep_nhan.read_text(encoding="utf-8").splitlines():
        dong = dong.strip()
        if not dong:
            continue
        phan = dong.split("\t") if "\t" in dong else dong.split(None, 1)
        if len(phan) < 2:
            continue
        duong_tuong_doi, nhan_tho = phan[0].strip(), phan[1].strip()
        if not Path(duong_tuong_doi).name.startswith("xm_"):
            continue
        nhan = _lam_sach_nhan_fast_plate(nhan_tho)
        anh_nguon = THU_MUC_HON_HOP / duong_tuong_doi
        if nhan and anh_nguon.exists():
            ket_qua.append((anh_nguon, nhan))
    return ket_qua


def _danh_gia_v2_theo_lo(
    thu_muc_goc_anh: Path,
    ds_dong: list[tuple[str, str]],
    bo_ocr_v2: tuple,
    kich_thuoc_lo: int = 64,
) -> list[tuple[str, float, int]]:
    """Chạy `ocr_plate_finetuned_v2.onnx` theo lô để tìm Hard Examples (edit 1–2 hoặc conf < 0.85)."""
    sess, in_name = bo_ocr_v2
    ket_qua: list[tuple[str, float, int]] = []
    for bat_dau in range(0, len(ds_dong), kich_thuoc_lo):
        manh = ds_dong[bat_dau : bat_dau + kich_thuoc_lo]
        ds_anh = []
        ds_nhan = []
        vi_tri_hop_le = []
        ket_qua_manh: list[tuple[str, float, int]] = [("", 0.0, 99)] * len(manh)
        for idx, (rel_path, nhan_that) in enumerate(manh):
            anh = doc_anh_unicode(thu_muc_goc_anh / rel_path)
            if anh is None or anh.size == 0:
                continue
            ds_anh.append(anh)
            ds_nhan.append(nhan_that)
            vi_tri_hop_le.append(idx)
        if ds_anh:
            preds = doc_lo_ky_tu_svtr26(ds_anh, sess, in_name)
            for idx_goc, nhan_that, (raw_text, ocr_conf) in zip(vi_tri_hop_le, ds_nhan, preds):
                pred_sach = lam_sach_bien_so(raw_text)
                edit = _khoang_cach_edit(pred_sach, nhan_that)
                ket_qua_manh[idx_goc] = (pred_sach, float(ocr_conf), edit)
        ket_qua.extend(ket_qua_manh)
    return ket_qua


def _nen_thu_muc_thanh_zip(thu_muc_nguon: Path, tep_zip_dich: Path) -> dict:
    """Nén toàn bộ thư mục dữ liệu v3 (không tạo thư mục lồng thừa)."""
    if tep_zip_dich.exists():
        tep_zip_dich.unlink()
    tep_zip_dich.parent.mkdir(parents=True, exist_ok=True)
    so_tep = 0
    with zipfile.ZipFile(tep_zip_dich, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for p in sorted(thu_muc_nguon.rglob("*")):
            if p.is_file():
                zf.write(p, p.relative_to(thu_muc_nguon).as_posix())
                so_tep += 1
    return {
        "duong_dan": str(tep_zip_dich),
        "so_tep": so_tep,
        "dung_luong_mb": round(tep_zip_dich.stat().st_size / (1024 * 1024), 2),
    }


def chuan_bi_du_lieu_ocr_v3(
    thu_muc_xuat: Path = THU_MUC_XUAT_MAC_DINH,
    tep_zip: Path = FILE_ZIP_MAC_DINH,
    seed: int = 42,
) -> dict:
    """Thực thi trọn quy trình tạo dataset v3 và xuất báo cáo JSON chi tiết."""
    t0 = time.perf_counter()
    assert (THU_MUC_OCR_V2 / "split_train.csv").exists(), f"Thiếu dữ liệu v2 tại {THU_MUC_OCR_V2}"
    assert MO_HINH_OCR_V2.exists(), f"Thiếu model v2 tại {MO_HINH_OCR_V2}"

    if thu_muc_xuat.exists():
        shutil.rmtree(thu_muc_xuat)
    for sub in ("images/train", "images/val", "images/test"):
        (thu_muc_xuat / sub).mkdir(parents=True, exist_ok=True)

    # 1. Copy nguyên cấu hình YAML & ảnh ô tô từ du_lieu/ocr_bien_so (giữ nguyên dữ liệu v2 không đụng chạm)
    shutil.copytree(THU_MUC_OCR_V2 / "cau_hinh", thu_muc_xuat / "cau_hinh", dirs_exist_ok=True)
    ds_train_oto_goc = _doc_csv_ocr(THU_MUC_OCR_V2 / "split_train.csv")
    ds_val_oto = _doc_csv_ocr(THU_MUC_OCR_V2 / "split_val.csv")
    ds_test_500 = _doc_csv_ocr(THU_MUC_OCR_V2 / "split_test.csv")

    for rel_path, _ in ds_train_oto_goc + ds_val_oto + ds_test_500:
        src = THU_MUC_OCR_V2 / rel_path
        dst = thu_muc_xuat / rel_path
        assert src.exists(), f"Thiếu ảnh nguồn v2: {src}"
        if not dst.exists():
            shutil.copy2(src, dst)

    # 2. Tập biển số cấm để đảm bảo 0% rò rỉ dữ liệu xe máy sang các tập test/val
    tap_cam_test = (
        _tap_bien_thu_muc_test(THU_MUC_ANH_TEST / "test_xemay_lp_detection")
        | _tap_bien_thu_muc_test(THU_MUC_ANH_TEST / "test_oto_lp_detection")
        | _tap_bien_thu_muc_test(THU_MUC_ANH_TEST / "test_oto_2026_08_01_da_duyet")
        | {nhan for _, nhan in ds_test_500}
    )
    tap_bien_val_oto = {nhan for _, nhan in ds_val_oto}
    tap_bien_train_oto = {nhan for _, nhan in ds_train_oto_goc}

    # 3. Chuẩn bị xe máy val (lọc bỏ nếu trùng test hoặc trùng tập train/val ô tô)
    ds_val_xm: list[tuple[str, str]] = []
    tap_bo_val_xm = tap_cam_test | tap_bien_val_oto | tap_bien_train_oto
    val_xm_bo_trung = 0
    for anh_src, nhan in _doc_nhan_xe_may_hon_hop("val_labels.txt"):
        if nhan in tap_bo_val_xm:
            val_xm_bo_trung += 1
            continue
        ten_luu = f"xm_val_{anh_src.name}" if not anh_src.name.startswith("xm_") else f"val_{anh_src.name}"
        rel_dst = f"images/val/{ten_luu}"
        shutil.copy2(anh_src, thu_muc_xuat / rel_dst)
        ds_val_xm.append((rel_dst, nhan))
    tap_bien_val_xm = {nhan for _, nhan in ds_val_xm}

    # 4. Chuẩn bị xe máy train (gộp train_labels + test_xemay_labels từ tap_finetune_hon_hop, lọc rò rỉ)
    ds_train_xm_goc: list[tuple[str, str]] = []
    tap_bo_train_xm = tap_cam_test | tap_bien_val_oto | tap_bien_val_xm
    train_xm_bo_trung = 0
    for ten_tep_nhan in ("train_labels.txt", "test_xemay_labels.txt"):
        tien_to = "t_" if ten_tep_nhan.startswith("train") else "txm_"
        for anh_src, nhan in _doc_nhan_xe_may_hon_hop(ten_tep_nhan):
            if nhan in tap_bo_train_xm:
                train_xm_bo_trung += 1
                continue
            ten_luu = f"{tien_to}{anh_src.name}"
            rel_dst = f"images/train/{ten_luu}"
            shutil.copy2(anh_src, thu_muc_xuat / rel_dst)
            ds_train_xm_goc.append((rel_dst, nhan))

    # 5. Chạy Hard Example Mining bằng ocr_plate_finetuned_v2.onnx
    print(f"Đang chấm Hard Examples bằng {MO_HINH_OCR_V2.name}...", flush=True)
    bo_ocr_v2 = nap_svtr26_onnx(str(MO_HINH_OCR_V2))
    kq_oto = _danh_gia_v2_theo_lo(thu_muc_xuat, ds_train_oto_goc, bo_ocr_v2)
    kq_xm = _danh_gia_v2_theo_lo(thu_muc_xuat, ds_train_xm_goc, bo_ocr_v2)

    ds_train_cuoi: list[tuple[str, str]] = []
    tk_oto = Counter()
    for (rel_path, nhan), (_, conf, edit) in zip(ds_train_oto_goc, kq_oto):
        ds_train_cuoi.append((rel_path, nhan))
        if 1 <= edit <= 2:
            ds_train_cuoi.append((rel_path, nhan))
            tk_oto["oto_nhan_ban_sai_1_2"] += 1
        elif edit == 0 and conf < 0.85:
            ds_train_cuoi.append((rel_path, nhan))
            tk_oto["oto_nhan_ban_conf_thap"] += 1
        elif edit >= 3:
            tk_oto["oto_bo_qua_nhan_ban_edit_lon"] += 1
        else:
            tk_oto["oto_dat_chuan_1x"] += 1

    tk_xm = Counter()
    so_dong_xm = 0
    for (rel_path, nhan), (_, conf, edit) in zip(ds_train_xm_goc, kq_xm):
        la_hard = (1 <= edit <= 2) or (edit == 0 and conf < 0.85)
        co_x = "X" in nhan
        co_ky_tu_hiem = any(ch in KY_TU_HIEM_XE_MAY for ch in nhan)
        if co_x:
            so_lan = 4
            tk_xm["xm_chua_X_4x"] += 1
        elif la_hard or co_ky_tu_hiem:
            so_lan = 3
            tk_xm["xm_hard_hoac_hiem_3x"] += 1
        else:
            so_lan = 2
            tk_xm["xm_co_ban_2x"] += 1
        ds_train_cuoi.extend([(rel_path, nhan)] * so_lan)
        so_dong_xm += so_lan

    # 6. Xáo trộn đều tập train và xuất toàn bộ CSV
    rng = random.Random(seed)
    rng.shuffle(ds_train_cuoi)
    ds_val_gop = ds_val_oto + ds_val_xm

    _ghi_csv_ocr(thu_muc_xuat / "split_train.csv", ds_train_cuoi)
    _ghi_csv_ocr(thu_muc_xuat / "split_val.csv", ds_val_gop)
    _ghi_csv_ocr(thu_muc_xuat / "split_val_oto.csv", ds_val_oto)
    _ghi_csv_ocr(thu_muc_xuat / "split_val_xemay.csv", ds_val_xm)
    _ghi_csv_ocr(thu_muc_xuat / "split_test.csv", ds_test_500)

    # 7. Kiểm tra ràng buộc toàn vẹn & chống rò rỉ dữ liệu tuyệt đối
    bien_train_cuoi = {nhan for _, nhan in ds_train_cuoi}
    bien_val_cuoi = {nhan for _, nhan in ds_val_gop}
    bien_train_xm = {nhan for _, nhan in ds_train_xm_goc}
    assert len(bien_train_cuoi & bien_val_cuoi) == 0, "Phát hiện rò rỉ biển số giữa train và val!"
    assert len(bien_train_xm & tap_cam_test) == 0, "Phát hiện rò rỉ biển số xe máy vào tập test độc lập!"
    for rel_path, _ in ds_train_cuoi + ds_val_gop + ds_test_500:
        assert (thu_muc_xuat / rel_path).exists(), f"Đường dẫn ảnh không tồn tại: {rel_path}"

    tan_suat_ky_tu = Counter("".join(nhan for _, nhan in ds_train_cuoi))
    thong_tin_zip = _nen_thu_muc_thanh_zip(thu_muc_xuat, tep_zip)

    bao_cao = {
        "tong_ket": {
            "train_tong_dong": len(ds_train_cuoi),
            "train_anh_oto_goc": len(ds_train_oto_goc),
            "train_dong_oto": len(ds_train_cuoi) - so_dong_xm,
            "train_anh_xm_goc": len(ds_train_xm_goc),
            "train_dong_xm": so_dong_xm,
            "ty_le_xm_trong_train_pct": round(so_dong_xm / max(1, len(ds_train_cuoi)) * 100.0, 2),
            "val_tong": len(ds_val_gop),
            "val_oto": len(ds_val_oto),
            "val_xemay": len(ds_val_xm),
            "test_500": len(ds_test_500),
            "trung_bien_train_val": len(bien_train_cuoi & bien_val_cuoi),
            "trung_bien_xm_train_test": len(bien_train_xm & tap_cam_test),
        },
        "hard_example_mining": {
            **dict(tk_oto),
            **dict(tk_xm),
            "val_xm_bo_do_trung": val_xm_bo_trung,
            "train_xm_bo_do_trung": train_xm_bo_trung,
        },
        "tan_suat_chu_hiem_train": {ch: tan_suat_ky_tu[ch] for ch in ("X", "Y", "Z", "P", "S", "T", "U", "V")},
        "zip": thong_tin_zip,
        "thoi_gian_giay": round(time.perf_counter() - t0, 2),
    }
    (thu_muc_xuat / "bao_cao_chuan_bi_ocr_v3.json").write_text(
        json.dumps(bao_cao, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return bao_cao


def main() -> None:
    parser = argparse.ArgumentParser(description="Đóng gói dữ liệu FastPlateOCR v3 kèm Hard Example Mining và xe máy.")
    parser.add_argument("--thu-muc-xuat", type=Path, default=THU_MUC_XUAT_MAC_DINH)
    parser.add_argument("--tep-zip", type=Path, default=FILE_ZIP_MAC_DINH)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    bao_cao = chuan_bi_du_lieu_ocr_v3(args.thu_muc_xuat, args.tep_zip, args.seed)
    print(json.dumps(bao_cao, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
