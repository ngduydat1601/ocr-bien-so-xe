"""Điểm cắm (Interface) cho tầng Lưu trữ Ảnh & Cơ sở dữ liệu (Database).

Hỗ trợ lưu cả ảnh toàn cảnh tốt nhất, ảnh crop, ảnh xuất hiện lần đầu & lần cuối,
mốc thời gian trong video / metadata và truy vấn tìm kiếm BSX theo khoảng thời gian.
"""

import json
import re
import sqlite3
import struct
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path

import cv2
import numpy as np


THU_MUC_GOC = Path(__file__).resolve().parent
THU_MUC_LUU_ANH = THU_MUC_GOC / "du_lieu" / "anh_luu"
DUONG_DAN_CSDL = THU_MUC_GOC / "du_lieu" / "lich_su_bien_so.sqlite3"

_COT_MO_RONG = [
    ("source_type", "VARCHAR(20) DEFAULT 'image'"),
    ("video_name", "VARCHAR(255)"),
    ("video_path", "TEXT"),
    ("time_source", "VARCHAR(20)"),
    ("first_seen_sec", "REAL"),
    ("last_seen_sec", "REAL"),
    ("event_first_at", "VARCHAR(30)"),
    ("event_last_at", "VARCHAR(30)"),
    ("image_first_path", "TEXT"),
    ("image_last_path", "TEXT"),
]


def _ket_noi_csdl() -> sqlite3.Connection:
    """Tạo CSDL, bảng, cột mở rộng và index nếu chưa có; bên gọi chịu trách nhiệm đóng kết nối."""
    DUONG_DAN_CSDL.parent.mkdir(parents=True, exist_ok=True)
    ket_noi = sqlite3.connect(DUONG_DAN_CSDL, timeout=30)
    try:
        with ket_noi:
            ket_noi.execute("""
                CREATE TABLE IF NOT EXISTS lich_su_bien_so (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    captured_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    plate_raw VARCHAR(20),
                    plate_normalized VARCHAR(20),
                    format_status VARCHAR(15),
                    det_confidence REAL,
                    ocr_confidence REAL,
                    det_latency_ms REAL,
                    ocr_latency_ms REAL,
                    total_latency_ms REAL,
                    model_version VARCHAR(100),
                    plate_bbox TEXT,
                    image_full_path TEXT,
                    image_crop_path TEXT,
                    is_correct BOOLEAN
                )
            """)
            cac_cot_hien_co = {
                dong[1]
                for dong in ket_noi.execute("PRAGMA table_info(lich_su_bien_so)").fetchall()
            }
            for ten_cot, kieu_cot in _COT_MO_RONG:
                if ten_cot not in cac_cot_hien_co:
                    ket_noi.execute(f"ALTER TABLE lich_su_bien_so ADD COLUMN {ten_cot} {kieu_cot}")

            ket_noi.execute("""
                CREATE INDEX IF NOT EXISTS idx_plate_time
                ON lich_su_bien_so (plate_normalized, captured_at)
            """)
            ket_noi.execute("""
                CREATE INDEX IF NOT EXISTS idx_video_plate
                ON lich_su_bien_so (video_name, plate_normalized)
            """)
            # Trạng thái quét thư mục: quet_xong_luc NULL = đang quét hoặc quét dở (các dòng có id > id_bat_dau là dòng dở)
            ket_noi.execute("""
                CREATE TABLE IF NOT EXISTS video_da_quet (
                    video_path TEXT PRIMARY KEY,
                    video_name TEXT,
                    kich_thuoc INTEGER,
                    thoi_gian_sua REAL,
                    so_luot INTEGER,
                    id_bat_dau INTEGER,
                    bat_dau_luc TEXT,
                    quet_xong_luc TEXT
                )
            """)
        return ket_noi
    except Exception:
        ket_noi.close()
        raise


def doc_creation_time_video(duong_dan: str | Path) -> datetime | None:
    """Đọc thời điểm quay gốc (`creation_time`) từ atom `mvhd` trong file MP4/MOV (trả None nếu không có)."""
    tep = Path(duong_dan)
    if not tep.exists() or not tep.is_file():
        return None
    if tep.suffix.lower() not in {".mp4", ".mov", ".m4v", ".3gp"}:
        return None

    moc_1904 = datetime(1904, 1, 1, tzinfo=timezone.utc)
    try:
        with tep.open("rb") as f:
            kich_thuoc_tep = tep.stat().st_size

            def _tim_atom(vi_tri_bd: int, vi_tri_kt: int, ten_muc_tieu: bytes) -> tuple[int, int] | None:
                pos = vi_tri_bd
                while pos + 8 <= vi_tri_kt:
                    f.seek(pos)
                    header = f.read(8)
                    if len(header) < 8:
                        break
                    size, ten = struct.unpack(">I4s", header)
                    header_len = 8
                    if size == 1:
                        ext = f.read(8)
                        if len(ext) < 8:
                            break
                        size = struct.unpack(">Q", ext)[0]
                        header_len = 16
                    elif size == 0:
                        size = vi_tri_kt - pos
                    if size < header_len or pos + size > vi_tri_kt:
                        break
                    if ten == ten_muc_tieu:
                        return pos + header_len, pos + size
                    pos += size
                return None

            moov = _tim_atom(0, kich_thuoc_tep, b"moov")
            if moov is None:
                return None
            mvhd = _tim_atom(moov[0], moov[1], b"mvhd")
            if mvhd is None:
                return None
            f.seek(mvhd[0])
            du_lieu_mvhd = f.read(20)
            if len(du_lieu_mvhd) < 12:
                return None
            version = du_lieu_mvhd[0]
            if version == 0:
                creation_sec = struct.unpack(">I", du_lieu_mvhd[4:8])[0]
            elif version == 1 and len(du_lieu_mvhd) >= 12:
                creation_sec = struct.unpack(">Q", du_lieu_mvhd[4:12])[0]
            else:
                return None

            if creation_sec <= 0:
                return None
            dt_utc = moc_1904 + timedelta(seconds=int(creation_sec))
            dt_local = dt_utc.astimezone().replace(tzinfo=None)
            if dt_local.year < 2000 or dt_local.year > 2100:
                return None
            return dt_local
    except OSError:
        return None


def _luu_anh_jpeg(thu_muc: Path, ten_file: str, anh_bgr: np.ndarray | None, chat_luong: int = 85) -> str | None:
    """Nén và ghi ảnh JPEG ra ổ đĩa, trả về tên file nếu thành công."""
    if anh_bgr is None or anh_bgr.size == 0:
        return None
    thu_muc.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".jpg", anh_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), chat_luong])
    if not ok:
        return None
    (thu_muc / ten_file).write_bytes(buf.tobytes())
    return ten_file


def luu_anh_ra_o_dia(
    anh_goc: np.ndarray,
    anh_crop: np.ndarray,
    plate_normalized: str,
    thoi_diem: datetime | None = None,
    anh_lan_dau: np.ndarray | None = None,
    anh_lan_cuoi: np.ndarray | None = None,
) -> tuple[str, str, str | None, str | None]:
    """Lưu ảnh toàn cảnh (full), crop, ảnh lần đầu và ảnh lần cuối theo cấu trúc YYYY/MM/DD/."""
    now = thoi_diem or datetime.now()
    ngay_rel = now.strftime("%Y/%m/%d")
    dau_thoi_gian = now.strftime("%Y%m%d_%H%M%S_%f")
    bien_an_toan = re.sub(r"[^A-Z0-9]", "", (plate_normalized or "UNKNOWN").upper()) or "UNKNOWN"

    thu_muc_full = THU_MUC_LUU_ANH / ngay_rel / "full"
    thu_muc_crop = THU_MUC_LUU_ANH / ngay_rel / "crop"

    ten_full = f"{dau_thoi_gian}_{bien_an_toan}.jpg"
    ten_crop = f"{dau_thoi_gian}_{bien_an_toan}_crop.jpg"
    _luu_anh_jpeg(thu_muc_full, ten_full, anh_goc, chat_luong=85)
    _luu_anh_jpeg(thu_muc_crop, ten_crop, anh_crop, chat_luong=95)

    image_first_path = None
    if anh_lan_dau is not None and anh_lan_dau.size > 0:
        ten_dau = f"{dau_thoi_gian}_{bien_an_toan}_first.jpg"
        if _luu_anh_jpeg(THU_MUC_LUU_ANH / ngay_rel / "first", ten_dau, anh_lan_dau, chat_luong=85):
            image_first_path = f"{ngay_rel}/first/{ten_dau}"

    image_last_path = None
    if anh_lan_cuoi is not None and anh_lan_cuoi.size > 0:
        ten_cuoi = f"{dau_thoi_gian}_{bien_an_toan}_last.jpg"
        if _luu_anh_jpeg(THU_MUC_LUU_ANH / ngay_rel / "last", ten_cuoi, anh_lan_cuoi, chat_luong=85):
            image_last_path = f"{ngay_rel}/last/{ten_cuoi}"

    image_full_path = f"{ngay_rel}/full/{ten_full}"
    image_crop_path = f"{ngay_rel}/crop/{ten_crop}"
    return image_full_path, image_crop_path, image_first_path, image_last_path


def chuan_bi_ban_ghi_day_du(
    du_lieu_db: dict,
    anh_goc: np.ndarray,
    anh_crop: np.ndarray,
    anh_lan_dau: np.ndarray | None = None,
    anh_lan_cuoi: np.ndarray | None = None,
) -> dict:
    """Bổ sung đủ các trường theo schema Database (tự lưu ảnh ra ổ đĩa lấy đường dẫn tương đối)."""
    thoi_diem = datetime.now()
    image_full_path, image_crop_path, image_first_path, image_last_path = luu_anh_ra_o_dia(
        anh_goc,
        anh_crop,
        du_lieu_db.get("plate_normalized", ""),
        thoi_diem=thoi_diem,
        anh_lan_dau=anh_lan_dau,
        anh_lan_cuoi=anh_lan_cuoi,
    )

    ban_ghi = {
        "id": None,
        "captured_at": thoi_diem.strftime("%Y-%m-%d %H:%M:%S"),
        "source_type": du_lieu_db.get("source_type", "image"),
        "video_name": du_lieu_db.get("video_name"),
        "video_path": du_lieu_db.get("video_path"),
        "time_source": du_lieu_db.get("time_source"),
        "first_seen_sec": du_lieu_db.get("first_seen_sec"),
        "last_seen_sec": du_lieu_db.get("last_seen_sec"),
        "event_first_at": du_lieu_db.get("event_first_at"),
        "event_last_at": du_lieu_db.get("event_last_at"),
        **du_lieu_db,
        "image_full_path": image_full_path,
        "image_crop_path": image_crop_path,
        "image_first_path": image_first_path,
        "image_last_path": image_last_path,
        "is_correct": None,
    }
    return ban_ghi


_SQL_INSERT = """
    INSERT INTO lich_su_bien_so (
        captured_at, plate_raw, plate_normalized, format_status,
        det_confidence, ocr_confidence, det_latency_ms, ocr_latency_ms,
        total_latency_ms, model_version, plate_bbox,
        image_full_path, image_crop_path, is_correct,
        source_type, video_name, video_path, time_source,
        first_seen_sec, last_seen_sec, event_first_at, event_last_at,
        image_first_path, image_last_path
    ) VALUES (
        :captured_at, :plate_raw, :plate_normalized, :format_status,
        :det_confidence, :ocr_confidence, :det_latency_ms, :ocr_latency_ms,
        :total_latency_ms, :model_version, :plate_bbox,
        :image_full_path, :image_crop_path, :is_correct,
        :source_type, :video_name, :video_path, :time_source,
        :first_seen_sec, :last_seen_sec, :event_first_at, :event_last_at,
        :image_first_path, :image_last_path
    )
"""


def luu_ket_qua_bien_so(
    du_lieu_db: dict,
    anh_goc: np.ndarray,
    anh_crop: np.ndarray,
    anh_lan_dau: np.ndarray | None = None,
    anh_lan_cuoi: np.ndarray | None = None,
) -> int | None:
    """Lưu 1 bản ghi biển số (hỗ trợ cả ảnh đơn lẫn bản ghi video/stream kèm ảnh đầu & cuối)."""
    ban_ghi = chuan_bi_ban_ghi_day_du(
        du_lieu_db, anh_goc, anh_crop, anh_lan_dau=anh_lan_dau, anh_lan_cuoi=anh_lan_cuoi
    )
    ban_ghi["plate_bbox"] = json.dumps(ban_ghi["plate_bbox"], ensure_ascii=False)
    with closing(_ket_noi_csdl()) as ket_noi, ket_noi:
        con_tro = ket_noi.execute(_SQL_INSERT, ban_ghi)
        return con_tro.lastrowid


def luu_nhieu_ket_qua_bien_so(
    danh_sach_muc: list[tuple],
) -> list[int]:
    """Lưu hàng loạt bản ghi biển số trong cùng 1 giao dịch SQLite.

    Mỗi phần tử trong `danh_sach_muc` có thể là:
    - Bộ 3: `(du_lieu_db, anh_goc, anh_crop)`
    - Bộ 5: `(du_lieu_db, anh_goc, anh_crop, anh_lan_dau, anh_lan_cuoi)`
    """
    if not danh_sach_muc:
        return []

    cac_ban_ghi = []
    for muc in danh_sach_muc:
        du_lieu_db, anh_goc, anh_crop = muc[0], muc[1], muc[2]
        anh_dau = muc[3] if len(muc) > 3 else None
        anh_cuoi = muc[4] if len(muc) > 4 else None
        ban_ghi = chuan_bi_ban_ghi_day_du(
            du_lieu_db, anh_goc, anh_crop, anh_lan_dau=anh_dau, anh_lan_cuoi=anh_cuoi
        )
        ban_ghi["plate_bbox"] = json.dumps(ban_ghi["plate_bbox"], ensure_ascii=False)
        cac_ban_ghi.append(ban_ghi)

    ds_id: list[int] = []
    with closing(_ket_noi_csdl()) as ket_noi, ket_noi:
        for ban_ghi in cac_ban_ghi:
            con_tro = ket_noi.execute(_SQL_INSERT, ban_ghi)
            if con_tro.lastrowid is not None:
                ds_id.append(int(con_tro.lastrowid))
    return ds_id


def lay_danh_sach_video_da_luu() -> set[str]:
    """Trả về tập đường dẫn video coi như đã quét xong: đã đánh dấu quét xong (kể cả video không có lượt nào),
    hoặc có dòng trong CSDL mà quét thư mục chưa từng bắt đầu (dòng lưu từ web, dữ liệu trước khi có bảng video_da_quet).
    Video quét dở (bắt đầu mà chưa xong) không có trong tập này, nên được quét lại."""
    with closing(_ket_noi_csdl()) as ket_noi:
        rows = ket_noi.execute(
            "SELECT DISTINCT video_path FROM lich_su_bien_so WHERE video_path IS NOT NULL"
        ).fetchall()
        trang_thai = dict(ket_noi.execute("SELECT video_path, quet_xong_luc FROM video_da_quet").fetchall())
    co_dong = {str(r[0]) for r in rows if r[0]}
    return {p for p in co_dong if p not in trang_thai} | {p for p, xong in trang_thai.items() if xong}


def bat_dau_quet_video(duong_dan_video: str | Path) -> int:
    """Gọi trước khi quét thư mục một video. Nếu lần trước video này quét dở thì xóa các dòng dở (và ảnh của chúng),
    rồi đánh dấu đang quét. Trả về số dòng dở đã xóa."""
    duong_dan = str(duong_dan_video)
    with closing(_ket_noi_csdl()) as ket_noi, ket_noi:
        cu = ket_noi.execute(
            "SELECT id_bat_dau FROM video_da_quet WHERE video_path = ? AND quet_xong_luc IS NULL", (duong_dan,)
        ).fetchone()
        ds_anh = []
        if cu is not None:
            dong_do = ket_noi.execute(
                "SELECT image_full_path, image_crop_path, image_first_path, image_last_path FROM lich_su_bien_so "
                "WHERE video_path = ? AND id > ?",
                (duong_dan, cu[0]),
            ).fetchall()
            ds_anh = [p for dong in dong_do for p in dong if p]
            ket_noi.execute("DELETE FROM lich_su_bien_so WHERE video_path = ? AND id > ?", (duong_dan, cu[0]))
        id_bat_dau = ket_noi.execute("SELECT COALESCE(MAX(id), 0) FROM lich_su_bien_so").fetchone()[0]
        ket_noi.execute(
            "INSERT OR REPLACE INTO video_da_quet (video_path, video_name, id_bat_dau, bat_dau_luc) VALUES (?, ?, ?, ?)",
            (duong_dan, Path(duong_dan).name, id_bat_dau, datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
        )
    for p in ds_anh:  # xóa ảnh sau khi giao dịch xóa dòng đã ghi xong
        (THU_MUC_LUU_ANH / p).unlink(missing_ok=True)
    return len(dong_do) if cu is not None else 0


def danh_dau_video_quet_xong(duong_dan_video: str | Path, so_luot: int) -> None:
    """Gọi sau khi đã ghi hết lượt của video: video này sẽ được bỏ qua ở lần quét sau."""
    tep = Path(duong_dan_video)
    try:
        thong_tin = tep.stat()
        kich_thuoc, thoi_gian_sua = int(thong_tin.st_size), float(thong_tin.st_mtime)
    except OSError:
        kich_thuoc = thoi_gian_sua = None
    with closing(_ket_noi_csdl()) as ket_noi, ket_noi:
        ket_noi.execute(
            "UPDATE video_da_quet SET kich_thuoc = ?, thoi_gian_sua = ?, so_luot = ?, quet_xong_luc = ? WHERE video_path = ?",
            (kich_thuoc, thoi_gian_sua, int(so_luot), datetime.now().strftime("%Y-%m-%d %H:%M:%S"), str(duong_dan_video)),
        )


def _khoang_cach_levenshtein_toi_da_1(a: str, b: str) -> bool:
    """Kiểm tra 2 chuỗi biển số có giống nhau hoặc chỉ lệch tối đa 1 ký tự hay không."""
    if a == b:
        return True
    if abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        return sum(1 for x, y in zip(a, b) if x != y) <= 1
    ngan, dai = (a, b) if len(a) < len(b) else (b, a)
    i = j = sai = 0
    while i < len(ngan) and j < len(dai):
        if ngan[i] == dai[j]:
            i += 1
            j += 1
        else:
            sai += 1
            if sai > 1:
                return False
            j += 1
    return True


def tim_kiem_bien_so_trong_video(
    bien_so_tim: str = "",
    tu_ngay_gio: str | None = None,
    den_ngay_gio: str | None = None,
    tu_giay_video: float | None = None,
    den_giay_video: float | None = None,
    ten_video_loc: str = "",
    cho_phep_gan_dung: bool = True,
    gioi_han: int = 200,
) -> list[dict]:
    """Tra cứu biển số xe trong lịch sử Video/Stream theo khoảng thời gian, trả về tên video + ảnh đầu/cuối + thời gian."""
    bien_sach_tim = re.sub(r"[^A-Z0-9]", "", (bien_so_tim or "").upper().replace("Đ", "D"))

    def _muc_khop(plate_normalized: str | None) -> str | None:
        bien_db = re.sub(r"[^A-Z0-9]", "", (plate_normalized or "").upper())
        if bien_sach_tim in bien_db:
            return "Chính xác" if bien_sach_tim == bien_db else "Chứa chuỗi"
        if cho_phep_gan_dung and len(bien_sach_tim) >= 5 and _khoang_cach_levenshtein_toi_da_1(bien_sach_tim, bien_db):
            return "Gần đúng (lệch 1 ký tự)"
        return None

    with closing(_ket_noi_csdl()) as ket_noi:
        ket_noi.row_factory = sqlite3.Row
        dieu_kien = ["source_type IN ('video', 'rtsp')"]
        tham_so: list = []
        cot_khop = ""
        if bien_sach_tim:
            # Lọc biển ngay trong SQL để LIMIT áp dụng sau khi lọc (trước đây lấy 2000 dòng mới nhất rồi mới lọc => bỏ sót biển cũ)
            ket_noi.create_function("muc_khop", 1, _muc_khop, deterministic=True)
            dieu_kien.append("muc_khop(plate_normalized) IS NOT NULL")
            cot_khop = ", muc_khop(plate_normalized) AS muc_do_khop"

        if ten_video_loc.strip():
            dieu_kien.append("LOWER(COALESCE(video_name, '')) LIKE ?")
            tham_so.append(f"%{ten_video_loc.strip().lower()}%")

        if tu_ngay_gio and den_ngay_gio:
            dieu_kien.append(
                "((event_last_at IS NOT NULL AND event_first_at IS NOT NULL AND event_last_at >= ? AND event_first_at <= ?) "
                "OR (event_first_at IS NULL AND captured_at >= ? AND captured_at <= ?))"
            )
            tham_so.extend([tu_ngay_gio, den_ngay_gio, tu_ngay_gio, den_ngay_gio])

        if tu_giay_video is not None and den_giay_video is not None:
            dieu_kien.append(
                "(last_seen_sec IS NOT NULL AND first_seen_sec IS NOT NULL AND last_seen_sec >= ? AND first_seen_sec <= ?)"
            )
            tham_so.extend([float(tu_giay_video), float(den_giay_video)])

        sql = f"""
            SELECT id, captured_at, plate_raw, plate_normalized, format_status,
                   det_confidence, ocr_confidence, source_type, video_name, video_path,
                   time_source, first_seen_sec, last_seen_sec, event_first_at, event_last_at,
                   image_full_path, image_crop_path, image_first_path, image_last_path{cot_khop}
            FROM lich_su_bien_so
            WHERE {' AND '.join(dieu_kien)}
            ORDER BY id DESC
            LIMIT ?
        """
        return [dict(r) for r in ket_noi.execute(sql, [*tham_so, int(gioi_han)]).fetchall()]
