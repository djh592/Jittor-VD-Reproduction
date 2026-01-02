import csv
import json
import os
import re
from typing import Any, Dict, Iterator, Optional, TextIO, Tuple


_ID_SAFE_RE = re.compile(r"[^0-9A-Za-z_.-]+")


def sanitize_id(value: Any) -> str:
    s = "" if value is None else str(value)
    s = s.strip()
    if s == "":
        return "row"
    s = _ID_SAFE_RE.sub("_", s)
    s = s.strip("_")
    return s or "row"


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def row_get(row: Dict[str, Any], key: str, default: Any = None) -> Any:
    if row is None:
        return default
    v = row.get(str(key).strip().lower())
    if v is None:
        return default
    if isinstance(v, str):
        v = v.strip()
        return default if v == "" else v
    return v


def try_int(v: Any, default: Optional[int] = None) -> Optional[int]:
    if v is None:
        return default
    try:
        return int(str(v).strip())
    except Exception:
        return default


def try_float(v: Any, default: Optional[float] = None) -> Optional[float]:
    if v is None:
        return default
    try:
        return float(str(v).strip())
    except Exception:
        return default


def iter_csv_rows(
    csv_path: str,
    *,
    start_row: int = 0,
    max_rows: Optional[int] = None,
    encoding: str = "utf-8",
) -> Iterator[Tuple[int, Dict[str, Any]]]:
    with open(csv_path, "r", newline="", encoding=encoding) as f:
        reader = csv.DictReader(f)
        for row_num, row in enumerate(reader):
            if row_num < int(start_row):
                continue
            if max_rows is not None and (row_num - int(start_row)) >= int(max_rows):
                break
            norm: Dict[str, Any] = {}
            for k, v in (row or {}).items():
                kk = (k or "").strip().lower()
                if kk == "":
                    continue
                if isinstance(v, str):
                    norm[kk] = v.strip()
                else:
                    norm[kk] = v
            yield row_num, norm


def compute_seed(
    *,
    row: Dict[str, Any],
    base_seed: int,
    idx_value: Any,
    row_num: int,
) -> int:
    seed = try_int(row_get(row, "seed"), None)
    if seed is not None:
        return int(seed)

    idx_int = try_int(idx_value, None)
    if idx_int is not None:
        return int(base_seed) + int(idx_int)

    return int(base_seed) + int(row_num)


def open_manifest(out_dir: str, *, append: bool = False, filename: str = "manifest.jsonl") -> TextIO:
    ensure_dir(out_dir)
    mode = "a" if append else "w"
    return open(os.path.join(out_dir, filename), mode, encoding="utf-8")


def write_jsonl_line(fp: TextIO, obj: Any) -> None:
    fp.write(json.dumps(obj, ensure_ascii=False) + "\n")
    fp.flush()
