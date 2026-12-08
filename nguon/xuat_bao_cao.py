"""Đọc file đáp án (.xlsx / .csv), đối chiếu độ chính xác và xuất từng file Excel riêng biệt (2 Sheet/file)."""

from datetime import datetime
from pathlib import Path
import re

import pandas as pd

from nguon.cau_hinh import THU_MUC_GOC

THU_MUC_BAO_CAO = THU_MUC_GOC / "du_lieu" / "ket_qua_kiem_tra"

CAC_COT_BIEN_DAP_AN = ("PLATE_NUMBER", "BIEN_SO_THAT", "BIEN_SO", "PLATE", "LABEL")
CAC_COT_TICKET = ("TICKET_ID", "MA_VE", "ID")
CAC_COT_TEN_FILE = ("TEN_FILE", "FILE_NAME", "FILENAME", "IMAGE_PATH", "ANH")
CAC_COT_THOI_GIAN = ("TIME_STAMP_IN", "TIMESTAMP", "THOI_GIAN", "TIME")
TIEN_TO_BO_QUA = ("KETQUA_", "BAO_CAO_", "TONG_HOP_", "DOI_CHIEU_", "~$")


def lam_sach_bien_so(chuoi: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", str(chuoi or "").upper())


def _chuan_hoa_bien_dap_an(chuoi: str) -> str:
    """Làm sạch biển đáp án và tước ký hiệu màu biển (V/T/X) gõ dư ở cuối biển 8 ký tự (VD: 50H00795V -> 50H00795)."""
    sach = lam_sach_bien_so(chuoi)
    if re.match(r"^[0-9]{2}[A-Z][0-9]{5}[VTX]$", sach):
        return sach[:-1]
    return sach


def _lam_sach_ten_file(ten: str) -> str:
    sach = re.sub(r'[\\/*?:"<>|]+', "_", (ten or "KetQua").strip())
    return re.sub(r"\s+", "_", sach).strip("_") or "KetQua"


def _dinh_dang_thoi_gian(so_giay: float) -> str:
    so_giay = max(0.0, float(so_giay))
    if so_giay >= 60.0:
        phut = int(so_giay // 60)
        giay_le = so_giay - phut * 60
        return f"{phut} phút {giay_le:.2f} giây ({so_giay:.2f}s)"
    return f"{so_giay:.2f} giây"


def _tim_cot_khop(map_cot_hoa: dict[str, str], danh_sach_ung_vien: tuple[str, ...]) -> str | None:
    for ung_vien in danh_sach_ung_vien:
        if ung_vien in map_cot_hoa:
            return map_cot_hoa[ung_vien]
    return None


def tim_file_dap_an_tu_dong(duong_dan_nguon: Path) -> Path | None:
    """Tự động dò tìm file đáp án (.xlsx hoặc .csv) nằm cùng thư mục với bộ ảnh hoặc video."""
    thu_muc = duong_dan_nguon if duong_dan_nguon.is_dir() else duong_dan_nguon.parent
    if not thu_muc.exists():
        return None

    cac_thu_muc_quet = [thu_muc]
    if thu_muc.parent.exists() and thu_muc.parent != thu_muc:
        cac_thu_muc_quet.append(thu_muc.parent)

    for tm in cac_thu_muc_quet:
        ung_vien = sorted(
            p for p in tm.iterdir()
            if p.is_file()
            and p.suffix.lower() in {".xlsx", ".csv"}
            and not p.name.lower().endswith((".bak.xlsx", ".bak.csv"))
            and not any(p.name.upper().startswith(tt) for tt in TIEN_TO_BO_QUA)
        )
        for p in ung_vien:
            try:
                df_thu = (
                    pd.read_excel(p, nrows=3, dtype=str)
                    if p.suffix.lower() == ".xlsx"
                    else pd.read_csv(p, nrows=3, dtype=str)
                )
                map_hoa = {str(c).strip().upper(): str(c) for c in df_thu.columns}
                if _tim_cot_khop(map_hoa, CAC_COT_BIEN_DAP_AN) is not None:
                    return p
            except Exception:
                continue
    return None


def doc_bang_dap_an(duong_dan_dap_an: Path | str | None) -> dict | None:
    """Đọc file đáp án (.xlsx / .csv) của bộ Ảnh (50/500/5000/8375) hoặc Video (10p/30p)."""
    if not duong_dan_dap_an:
        return None
    p = Path(str(duong_dan_dap_an).strip().strip('"').strip("'"))
    if not p.exists() or not p.is_file():
        return None

    df = pd.read_excel(p, dtype=str) if p.suffix.lower() == ".xlsx" else pd.read_csv(p, dtype=str)
    if df.empty:
        return None

    map_hoa = {str(c).strip().upper(): str(c) for c in df.columns}
    cot_bien = _tim_cot_khop(map_hoa, CAC_COT_BIEN_DAP_AN)
    if cot_bien is None:
        return None

    cot_ticket = _tim_cot_khop(map_hoa, CAC_COT_TICKET)
    cot_ten_file = _tim_cot_khop(map_hoa, CAC_COT_TEN_FILE)
    cot_thoi_gian = _tim_cot_khop(map_hoa, CAC_COT_THOI_GIAN)

    theo_ticket: dict[str, str] = {}
    theo_ten_file: dict[str, str] = {}
    danh_sach_dong: list[dict] = []

    for _, hang in df.iterrows():
        bien_goc = str(hang.get(cot_bien, "") or "").strip()
        bien_sach = _chuan_hoa_bien_dap_an(bien_goc)
        if not bien_sach or bien_sach == "NAN":
            continue

        tid = str(hang.get(cot_ticket, "") or "").strip() if cot_ticket else ""
        if tid.upper() == "NAN":
            tid = ""
        if tid:
            theo_ticket[tid] = bien_sach

        ten_f = Path(str(hang.get(cot_ten_file, "") or "").strip()).name if cot_ten_file else ""
        if ten_f.upper() == "NAN":
            ten_f = ""
        if ten_f:
            theo_ten_file[ten_f] = bien_sach

        tg = str(hang.get(cot_thoi_gian, "") or "").strip() if cot_thoi_gian else ""
        if tg.upper() == "NAN":
            tg = ""

        danh_sach_dong.append({
            "stt": len(danh_sach_dong) + 1,
            "ticket_id": tid,
            "ten_file": ten_f,
            "bien_dap_an": bien_sach,
            "thoi_gian": tg,
        })

    return {
        "duong_dan": str(p),
        "ten_file_dap_an": p.name,
        "so_dong": len(danh_sach_dong),
        "so_bien_duy_nhat": len({d["bien_dap_an"] for d in danh_sach_dong}),
        "theo_ticket": theo_ticket,
        "theo_ten_file": theo_ten_file,
        "danh_sach_dong": danh_sach_dong,
    }


def tra_nhan_dap_an_anh(duong_dan_anh: Path, bang_dap_an: dict | None, nhan_tu_ten_file: str | None = None) -> tuple[str | None, str]:
    """Trả về (biển_đáp_án_sạch, ticket_id) cho 1 file ảnh."""
    phan_dau = duong_dan_anh.stem.split("_")[0].strip()
    if bang_dap_an is not None:
        if duong_dan_anh.name in bang_dap_an["theo_ten_file"]:
            return bang_dap_an["theo_ten_file"][duong_dan_anh.name], phan_dau
        if phan_dau in bang_dap_an["theo_ticket"]:
            return bang_dap_an["theo_ticket"][phan_dau], phan_dau
        if duong_dan_anh.stem in bang_dap_an["theo_ticket"]:
            return bang_dap_an["theo_ticket"][duong_dan_anh.stem], duong_dan_anh.stem
    return nhan_tu_ten_file, phan_dau


def _lech_toi_da_2_ky_tu(sach_a: str, sach_b: str) -> int:
    if sach_a == sach_b:
        return 0
    if abs(len(sach_a) - len(sach_b)) > 2:
        return 99
    m, n = len(sach_a), len(sach_b)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        truoc = dp[0]
        dp[0] = i
        for j in range(1, n + 1):
            tam = dp[j]
            chi_phi = 0 if sach_a[i - 1] == sach_b[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, truoc + chi_phi)
            truoc = tam
    return dp[n]


def doi_chieu_video_voi_dap_an(ds_chot: list[dict], bang_dap_an: dict | None) -> tuple[dict, pd.DataFrame]:
    """Đối chiếu danh sách biển số chốt từ Video với file đáp án (10_PHUT / 30_PHUT) và sinh bảng chi tiết."""
    if bang_dap_an is None or not bang_dap_an["danh_sach_dong"]:
        if not ds_chot:
            df_rong = pd.DataFrame(columns=[
                "STT", "Mã theo dõi (#ID)", "Loại phương tiện", "Biển số chốt",
                "Biển viết liền", "Màu biển", "Trạng thái", "Det (%)", "OCR (%)", "Số lần xác nhận", "Thời gian AI (ms)",
            ])
            return {"co_dap_an": False}, df_rong

        df_khong_gt = pd.DataFrame([
            {
                "STT": idx_v,
                "Mã theo dõi (#ID)": m["nhan_id"],
                "Loại phương tiện": m["loai_xe"],
                "Biển số chốt": m["bien_so"],
                "Biển viết liền": lam_sach_bien_so(m["bien_so"]),
                "Màu biển": m.get("mau_bien", "—"),
                "Trạng thái": m["du_lieu_db"]["format_status"],
                "Det (%)": round(m["du_lieu_db"]["det_confidence"] * 100.0, 1),
                "OCR (%)": m["ocr_phan_tram"],
                "Số lần xác nhận": m["so_lan_xac_nhan"],
                "Thời gian AI (ms)": m["du_lieu_db"]["total_latency_ms"],
            }
            for idx_v, m in enumerate(ds_chot, 1)
        ])
        return {"co_dap_an": False}, df_khong_gt

    map_ai: dict[str, dict] = {}
    for m in ds_chot:
        s_ai = lam_sach_bien_so(m["bien_so"])
        if s_ai and (s_ai not in map_ai or m["ocr_phan_tram"] > map_ai[s_ai]["ocr_phan_tram"]):
            map_ai[s_ai] = m

    ds_dong_chuan: list[dict] = []
    da_thay_gt: set[str] = set()
    for dong in bang_dap_an["danh_sach_dong"]:
        b_gt = dong["bien_dap_an"]
        if b_gt in da_thay_gt:
            continue
        da_thay_gt.add(b_gt)
        ds_dong_chuan.append(dong)

    ai_da_ghep: set[str] = set()
    cac_hang_xuat: list[dict] = []
    so_dung = 0
    so_lech_ky_tu = 0
    so_bo_sot = 0

    ket_qua_tam: list[tuple[dict, dict | None, str]] = []
    for dong_gt in ds_dong_chuan:
        b_gt = dong_gt["bien_dap_an"]
        if b_gt in map_ai:
            ai_da_ghep.add(b_gt)
            so_dung += 1
            ket_qua_tam.append((dong_gt, map_ai[b_gt], "✅ ĐÚNG"))
        else:
            ket_qua_tam.append((dong_gt, None, ""))

    for idx_kq, (dong_gt, m_khop, _) in enumerate(ket_qua_tam):
        if m_khop is not None:
            continue
        b_gt = dong_gt["bien_dap_an"]
        ung_vien_gan = None
        kc_min = 3
        for s_ai, m_ai in map_ai.items():
            if s_ai in ai_da_ghep:
                continue
            kc = _lech_toi_da_2_ky_tu(b_gt, s_ai)
            if kc <= 2 and kc < kc_min:
                kc_min = kc
                ung_vien_gan = (s_ai, m_ai)
        if ung_vien_gan is not None:
            s_ai, m_ai = ung_vien_gan
            ai_da_ghep.add(s_ai)
            so_lech_ky_tu += 1
            ket_qua_tam[idx_kq] = (dong_gt, m_ai, f"❌ SAI {kc_min} KÝ TỰ")
        else:
            so_bo_sot += 1
            ket_qua_tam[idx_kq] = (dong_gt, None, "❌ BỎ SÓT")

    for stt_h, (dong_gt, m_ai, ket_luan) in enumerate(ket_qua_tam, 1):
        cac_hang_xuat.append({
            "STT": stt_h,
            "TICKET_ID": dong_gt["ticket_id"] or "—",
            "Thời điểm qua trạm": dong_gt["thoi_gian"] or "—",
            "Biển đáp án": dong_gt["bien_dap_an"],
            "Biển AI nhận diện": m_ai["bien_so"] if m_ai else "",
            "Biển AI (viết liền)": lam_sach_bien_so(m_ai["bien_so"]) if m_ai else "",
            "Màu biển": m_ai.get("mau_bien", "—") if m_ai else "",
            "Đối chiếu": ket_luan,
            "Det (%)": round(m_ai["du_lieu_db"]["det_confidence"] * 100.0, 1) if m_ai else 0.0,
            "OCR (%)": m_ai["ocr_phan_tram"] if m_ai else 0.0,
            "Số lần xác nhận": m_ai["so_lan_xac_nhan"] if m_ai else 0,
        })

    so_ngoai = 0
    for s_ai, m_ai in map_ai.items():
        if s_ai in ai_da_ghep:
            continue
        so_ngoai += 1
        cac_hang_xuat.append({
            "STT": len(cac_hang_xuat) + 1,
            "TICKET_ID": "—",
            "Thời điểm qua trạm": "—",
            "Biển đáp án": "—",
            "Biển AI nhận diện": m_ai["bien_so"],
            "Biển AI (viết liền)": s_ai,
            "Màu biển": m_ai.get("mau_bien", "—"),
            "Đối chiếu": "➕ NGOÀI ĐÁP ÁN",
            "Det (%)": round(m_ai["du_lieu_db"]["det_confidence"] * 100.0, 1),
            "OCR (%)": m_ai["ocr_phan_tram"],
            "Số lần xác nhận": m_ai["so_lan_xac_nhan"],
        })

    tong_gt = max(1, len(ds_dong_chuan))
    thong_ke = {
        "co_dap_an": True,
        "ten_file_dap_an": bang_dap_an["ten_file_dap_an"],
        "tong_dap_an": len(ds_dong_chuan),
        "so_dung": so_dung,
        "so_lech_ky_tu": so_lech_ky_tu,
        "so_bo_sot": so_bo_sot,
        "so_ngoai_dap_an": so_ngoai,
        "do_chinh_xac_pct": round(so_dung * 100.0 / tong_gt, 2),
        "ty_le_bat_duoc_xe_pct": round((so_dung + so_lech_ky_tu) * 100.0 / tong_gt, 2),
        "precision_ai_pct": round(so_dung * 100.0 / max(1, len(map_ai)), 2),
    }
    return thong_ke, pd.DataFrame(cac_hang_xuat)


def xac_dinh_thu_muc_con_bao_cao(ten_file: str) -> str:
    """Phân loại tên file kết quả vào đúng thư mục con: 50, 500, 5000, 8375, 10p, 30p hoặc tong_hop_khac."""
    goc = Path(ten_file).stem.lower()
    if goc.startswith(("bao_cao_", "tong_hop_", "so_sanh_", "phan_tich_", "danh_sach_", "nhat_ky_")):
        return "tong_hop_khac"
    if "5000" in goc and "8375" in goc:
        return "tong_hop_khac"
    if re.search(r"(?:^|[_\-\.])(10phut|10_phut|10p)(?:$|[_\-\.])", goc) or "10phut" in goc or "10_phut" in goc:
        return "10p"
    if re.search(r"(?:^|[_\-\.])(30phut|30_phut|30p)(?:$|[_\-\.])", goc) or "30phut" in goc or "30_phut" in goc:
        return "30p"
    for muc in ("5000", "8375", "500", "50"):
        if re.search(rf"(?:^|[_\-\.]){muc}(?:$|[_\-\.])", goc):
            return muc
    return "tong_hop_khac"


def xuat_file_ket_qua_rieng(
    ten_file_goc: str,
    ten_sheet_chi_tiet: str,
    bang_thong_tin_chung: list[tuple[str, object]],
    df_chi_tiet: pd.DataFrame,
) -> Path:
    """Xuất 1 file Excel (.xlsx) ĐỘC LẬP cho riêng 1 folder ảnh hoặc 1 video gồm đúng 2 Sheet:
    - Sheet 1 (`THONG_TIN_CHUNG`): Thời gian tổng, Độ chính xác chung và thông số tổng hợp của lần chạy đó.
    - Sheet 2 (`ten_sheet_chi_tiet`): Chi tiết từng ảnh hoặc từng biển số của lần chạy đó.
    """
    ten_sach = _lam_sach_ten_file(ten_file_goc)
    thu_muc_dich = THU_MUC_BAO_CAO / xac_dinh_thu_muc_con_bao_cao(ten_sach)
    thu_muc_dich.mkdir(parents=True, exist_ok=True)
    duong_dan_xlsx = thu_muc_dich / f"{ten_sach}.xlsx"

    cac_dong_chung = list(bang_thong_tin_chung) + [
        ("Thời điểm xuất báo cáo", datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
    ]
    df_chung = pd.DataFrame(cac_dong_chung, columns=["Chỉ tiêu đánh giá", "Kết quả"])

    cac_cap_sheet = [
        ("THONG_TIN_CHUNG", df_chung),
        (ten_sheet_chi_tiet[:31], df_chi_tiet),
    ]
    with pd.ExcelWriter(duong_dan_xlsx, engine="openpyxl") as writer:
        for ten_sh, df_ghi in cac_cap_sheet:
            df_ghi.to_excel(writer, sheet_name=ten_sh, index=False)
            ws = writer.sheets[ten_sh]
            for idx_cot, ten_cot in enumerate(df_ghi.columns, 1):
                do_dai_max = len(str(ten_cot))
                if not df_ghi.empty:
                    mau_cot = df_ghi.iloc[:200, idx_cot - 1].fillna("").map(lambda v: len(str(v))).max()
                    do_dai_max = max(do_dai_max, int(mau_cot or 0))
                chu_cai_cot = ws.cell(row=1, column=idx_cot).column_letter
                ws.column_dimensions[chu_cai_cot].width = min(50, do_dai_max + 4)

    return duong_dan_xlsx
