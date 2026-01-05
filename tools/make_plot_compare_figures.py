#!/usr/bin/env python
"""Create paper-style comparison figures: Torch (app.py) vs Jittor pipeline.

Inputs
- plot_compare/torch/<task>/case_XX/...
- plot_compare/jittor/<task>/case_XX/...

Outputs
- plot_compare/figures/<task>/case_XX_outK.png (image tasks)
- plot_compare/figures/<task>/case_XX.png (text tasks)

Design goals
- Paper-like layout: big visuals, minimal text
- One comparison per output index (e.g. output_0, output_1)
- Include only the essential conditioning (prompt / input image thumbnails)
"""

from __future__ import annotations

import argparse
import json
import re
import textwrap
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from PIL import Image, ImageDraw, ImageFont


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = REPO_ROOT / "plot_compare"


TASK_TITLES = {
    "t2i": "Text-to-Image",
    "i2i": "Image-Variation",
    "i2t": "Image-to-Text",
    "t2t": "Text-Variation",
    "dcg": "Dual-Context",
    "tcg": "Triple-Context",
    "mcg": "Multi-Context",
}


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _find_font(paths: Sequence[str], size: int) -> ImageFont.FreeTypeFont:
    for p in paths:
        try:
            return ImageFont.truetype(p, size=size)
        except Exception:
            continue
    return ImageFont.load_default()


def _fonts() -> Tuple[ImageFont.ImageFont, ImageFont.ImageFont, ImageFont.ImageFont]:
    # DejaVu is common on Linux.
    sans_paths = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansCondensed.ttf",
    ]
    mono_paths = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    ]
    title = _find_font(sans_paths, 28)
    body = _find_font(sans_paths, 18)
    mono = _find_font(mono_paths, 16)
    return title, body, mono


def _wrap(text: str, width: int) -> List[str]:
    # width is in characters, not pixels (good enough for report captions).
    return textwrap.wrap(text, width=max(10, width), break_long_words=False, replace_whitespace=False)


def _short(text: str, max_chars: int = 120) -> str:
    s = str(text).replace("\n", " ").strip()
    if len(s) <= max_chars:
        return s
    return s[: max(0, max_chars - 1)] + "…"


def _extract_text_condition(case: CaseInfo) -> str:
    """Return the paper-facing text condition (prompt / text context) if present."""
    t = case.task
    args = case.raw_args
    try:
        if t == "t2i":
            prompt, _seed = args
            return str(prompt)
        if t == "t2t":
            text, _seed = args
            return str(text)
        if t == "dcg":
            _imgctx, _fcs_lvl, textctx, _textstrength, _seed = args
            return str(textctx)
        if t == "tcg":
            # args: img0, None, w0, f0, False, img1, None, w1, f1, False, text, tstrength, seed
            text = args[10]
            return str(text) if text is not None else ""
        if t == "mcg":
            # args: 4*(img, None, w, f, False) + text + tstrength + seed
            text = args[20]
            return str(text) if text is not None else ""
    except Exception:
        return ""
    return ""


def _draw_kv_text(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    key: str,
    value: str,
    *,
    key_font: ImageFont.ImageFont,
    value_font: ImageFont.ImageFont,
    max_width_chars: int,
) -> int:
    """Draw `key: value` with wrapping; returns new y."""
    draw.text((x, y), f"{key}: ", fill=(0, 0, 0), font=key_font)
    vx = x + 70
    lines = _wrap(_short(value, 500), max_width_chars) or [""]
    for i, line in enumerate(lines):
        draw.text((vx, y + i * 22), line, fill=(20, 20, 20), font=value_font)
    return y + len(lines) * 22


def _open_rgb(path: Path) -> Image.Image:
    return Image.open(str(path)).convert("RGB")


def _fit(im: Image.Image, max_w: int, max_h: int) -> Image.Image:
    w, h = im.size
    scale = min(max_w / max(1, w), max_h / max(1, h))
    nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
    return im.resize((nw, nh), Image.Resampling.LANCZOS)


def _paste_center(dst: Image.Image, im: Image.Image, x: int, y: int, w: int, h: int) -> None:
    fitted = _fit(im, w, h)
    ox = x + (w - fitted.size[0]) // 2
    oy = y + (h - fitted.size[1]) // 2
    dst.paste(fitted, (ox, oy))


@dataclass(frozen=True)
class CaseInfo:
    task: str
    case_idx: int
    mode: str
    raw_args: list


def _discover_cases(root: Path) -> List[CaseInfo]:
    torch_root = root / "torch"
    cases: List[CaseInfo] = []

    for task_dir in sorted([p for p in torch_root.iterdir() if p.is_dir()]):
        task = task_dir.name
        for case_dir in sorted([p for p in task_dir.iterdir() if p.is_dir() and p.name.startswith("case_")]):
            cj = case_dir / "case.json"
            if not cj.exists():
                continue
            data = _load_json(cj)
            case_idx = int(case_dir.name.split("_")[-1])
            cases.append(CaseInfo(task=task, case_idx=case_idx, mode=str(data.get("mode")), raw_args=data.get("raw_args")))

    return sorted(cases, key=lambda c: (c.task, c.case_idx))


def _describe_compact(case: CaseInfo) -> str:
    """One-line, report-friendly conditioning summary."""
    t = case.task
    args = case.raw_args
    if t == "t2i":
        prompt, seed = args
        return f"Prompt: {_short(prompt, 140)}   (seed={seed})"
    elif t == "i2i":
        img, fid_lvl, fcs_lvl, clr_adj, seed = args
        return f"Input: {Path(img).name}   fid={fid_lvl}, fcs={fcs_lvl}, clr={clr_adj}, seed={seed}"
    elif t == "i2t":
        img, seed = args
        return f"Input: {Path(img).name}   (seed={seed})"
    elif t == "t2t":
        text, seed = args
        return f"Text: {_short(text, 140)}   (seed={seed})"
    elif t == "dcg":
        imgctx, fcs_lvl, textctx, textstrength, seed = args
        return (
            f"Img: {Path(imgctx).name}   Text: {_short(textctx, 90)}"
            f"   fcs={fcs_lvl}, t={textstrength}, seed={seed}"
        )
    elif t == "tcg":
        # args: img0, None, w0, f0, False, img1, None, w1, f1, False, text, tstrength, seed
        img0, _imgm0, w0, f0, _m0, img1, _imgm1, w1, f1, _m1, text, tstrength, seed = args
        txt = _short(text if (text and str(text).strip()) else "<empty>", 90)
        return (
            f"I0:{Path(img0).name} (w={w0}, f={f0})  I1:{Path(img1).name} (w={w1}, f={f1})"
            f"  Text:{txt} (t={tstrength})  seed={seed}"
        )
    elif t == "mcg":
        # args: 4*(img, None, w, f, False) + text + tstrength + seed
        imgs = [args[0], args[5], args[10], args[15]]
        ws = [args[2], args[7], args[12], args[17]]
        fs = [args[3], args[8], args[13], args[18]]
        text, tstrength, seed = args[20], args[21], args[22]
        used = []
        for i in range(4):
            if imgs[i] is None:
                continue
            if isinstance(imgs[i], str) and imgs[i].strip() == "":
                continue
            used.append(f"I{i}:{Path(imgs[i]).name}(w={ws[i]},f={fs[i]})")
        txt = _short(text if (text and str(text).strip()) else "<empty>", 90)
        return f"{'  '.join(used)}  Text:{txt} (t={tstrength})  seed={seed}"

    return f"Args: {_short(str(args), 160)}"


def _collect_inputs(case_dir: Path) -> List[Path]:
    in_dir = case_dir / "inputs"
    if not in_dir.exists():
        return []
    return sorted([p for p in in_dir.iterdir() if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg"}])


def _collect_output_images(case_dir: Path) -> List[Path]:
    out_dir = case_dir / "outputs"
    if not out_dir.exists():
        return []
    imgs = sorted([p for p in out_dir.iterdir() if p.is_file() and p.name.startswith("output_") and p.suffix.lower() == ".png"])
    return imgs


def _collect_output_by_index(case_dir: Path, index: int) -> Optional[Path]:
    out_dir = case_dir / "outputs"
    p = out_dir / f"output_{index}.png"
    return p if p.exists() else None


def _collect_output_text(case_dir: Path) -> Optional[str]:
    out_dir = case_dir / "outputs"
    txt = out_dir / "output.txt"
    if txt.exists():
        return txt.read_text(encoding="utf-8")
    return None


def _draw_text_box(draw: ImageDraw.ImageDraw, xywh: Tuple[int, int, int, int], text: str, font: ImageFont.ImageFont) -> None:
    x, y, w, h = xywh
    # No border/frame; just text.
    wrap_w = max(20, int(w / 10))
    lines = []
    for para in str(text).splitlines() or [""]:
        lines.extend(_wrap(para, wrap_w) or [""])

    ty = y + 10
    for line in lines:
        if ty > y + h - 24:
            break
        draw.text((x + 10, ty), line, fill=(20, 20, 20), font=font)
        ty += 22


_IMG_EXT_RE = re.compile(r"\.(?:png|jpe?g|webp|bmp|gif)\b", flags=re.IGNORECASE)
# Matches paths like `a/b/c.jpg` or tokenized forms like `a / b / c.jpg`.
_PATH_LIKE_RE = re.compile(
    r"(?i)(?:[A-Za-z0-9_.-]+\s*/\s*)+[A-Za-z0-9_.-]+\.(?:png|jpe?g|webp|bmp|gif)"
)


def _sanitize_output_text(case: CaseInfo, text: str) -> str:
    """Remove any leaked file paths from model outputs (notably i2t TSV-like lines)."""
    raw = str(text or "")
    if not raw.strip():
        return ""

    lines: List[str] = []
    for line in raw.splitlines():
        s = line.strip("\n")
        # i2t jittor outputs can be `image_path<TAB>caption`.
        if case.task == "i2t" and "\t" in s:
            left, right = s.split("\t", 1)
            if "/" in left and _IMG_EXT_RE.search(left):
                s = right.strip()
        # Remove any remaining path-like tokens anywhere.
        s = _PATH_LIKE_RE.sub("", s)
        # Normalize whitespace.
        s = re.sub(r"\s{2,}", " ", s).strip()
        if s:
            lines.append(s)

    return "\n".join(lines)


def render_case_text(root: Path, case: CaseInfo, out_path: Path) -> None:
    _title_font, body_font, mono_font = _fonts()

    torch_case = root / "torch" / case.task / f"case_{case.case_idx:02d}"
    jt_case = root / "jittor" / case.task / f"case_{case.case_idx:02d}"

    # Prefer torch inputs (same canonical case definition)
    inputs = _collect_inputs(torch_case)
    if not inputs:
        inputs = _collect_inputs(jt_case)

    torch_txt = _sanitize_output_text(case, _collect_output_text(torch_case) or "")
    jt_txt = _sanitize_output_text(case, _collect_output_text(jt_case) or "")

    W = 1200
    M = 28
    G = 20
    col_w = (W - 2 * M - G) // 2
    label_h = 28
    H = 560
    canvas = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)

    # Header: image(s) + text condition (prompt/context)
    y = M
    if inputs:
        draw.text((M, y), "image:", fill=(0, 0, 0), font=body_font)
        x = M + 70
        thumb = 140
        for p in inputs:
            im = _open_rgb(p)
            _paste_center(canvas, im, x, y - 6, thumb, thumb)
            x += thumb + 10
        y += thumb + 10

    text_cond = _extract_text_condition(case)
    if text_cond and text_cond.strip():
        y = _draw_kv_text(
            draw,
            M,
            y,
            "text",
            text_cond,
            key_font=body_font,
            value_font=body_font,
            max_width_chars=120,
        ) + 10
    else:
        y += 10
    left_x = M
    right_x = M + col_w + G

    box_h = H - y - M - label_h
    _draw_text_box(draw, (left_x, y, col_w, box_h), torch_txt, font=mono_font)
    _draw_text_box(draw, (right_x, y, col_w, box_h), jt_txt, font=mono_font)

    # Labels under each panel
    label_y = y + box_h + 6
    torch_label = "Torch"
    jittor_label = "Jittor"
    tw = draw.textlength(torch_label, font=body_font)
    jw = draw.textlength(jittor_label, font=body_font)
    draw.text((left_x + (col_w - tw) / 2, label_y), torch_label, fill=(0, 0, 0), font=body_font)
    draw.text((right_x + (col_w - jw) / 2, label_y), jittor_label, fill=(0, 0, 0), font=body_font)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(str(out_path))


def render_case_image(root: Path, case: CaseInfo, out_path: Path, output_index: int) -> None:
    _title_font, body_font, mono_font = _fonts()

    torch_case = root / "torch" / case.task / f"case_{case.case_idx:02d}"
    jt_case = root / "jittor" / case.task / f"case_{case.case_idx:02d}"

    inputs = _collect_inputs(torch_case)
    if not inputs:
        inputs = _collect_inputs(jt_case)

    torch_out = _collect_output_by_index(torch_case, output_index)
    jt_out = _collect_output_by_index(jt_case, output_index)

    # Paper style: header (image/text), then a 2-col big output row.
    W = 1200
    M = 28
    G = 20
    col_w = (W - 2 * M - G) // 2
    out_h = 520
    label_h = 28

    thumb = 140
    header_h = 0
    if inputs:
        header_h += thumb + 10
    text_cond = _extract_text_condition(case)
    if text_cond and text_cond.strip():
        header_h += 22 * min(3, max(1, len(_wrap(_short(text_cond, 500), 120)))) + 10
    header_h = max(header_h, 10)

    H = M + header_h + out_h + label_h + M
    canvas = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)

    y = M
    if inputs:
        draw.text((M, y), "image:", fill=(0, 0, 0), font=body_font)
        x = M + 70
        for p in inputs:
            im = _open_rgb(p)
            _paste_center(canvas, im, x, y - 6, thumb, thumb)
            x += thumb + 10
        y += thumb + 10

    if text_cond and text_cond.strip():
        y = _draw_kv_text(
            draw,
            M,
            y,
            "text",
            text_cond,
            key_font=body_font,
            value_font=body_font,
            max_width_chars=120,
        ) + 10

    # Output row starts immediately after header
    out_y = y

    left_x = M
    right_x = M + col_w + G

    def paste_big(base_x: int, p: Optional[Path]) -> None:
        if p and p.exists():
            im = _open_rgb(p)
            _paste_center(canvas, im, base_x, out_y, col_w, out_h)
        else:
            draw.text((base_x + 16, out_y + 16), "<missing>", fill=(160, 0, 0), font=mono_font)

    paste_big(left_x, torch_out)
    paste_big(right_x, jt_out)

    # Labels under each image
    label_y = out_y + out_h + 6
    torch_label = "Torch"
    jittor_label = "Jittor"
    tw = draw.textlength(torch_label, font=body_font)
    jw = draw.textlength(jittor_label, font=body_font)
    draw.text((left_x + (col_w - tw) / 2, label_y), torch_label, fill=(0, 0, 0), font=body_font)
    draw.text((right_x + (col_w - jw) / 2, label_y), jittor_label, fill=(0, 0, 0), font=body_font)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(str(out_path))


def main() -> None:
    parser = argparse.ArgumentParser(description="Render plot_compare figures (Torch vs Jittor) per task/case")
    parser.add_argument("--root", default=str(DEFAULT_ROOT), help="Root folder containing torch/ and jittor/")
    parser.add_argument("--out", default=None, help="Output directory (default: <root>/figures)")
    parser.add_argument("--tasks", nargs="+", default=None, help="Subset tasks (e.g. t2i i2i i2t)")

    args = parser.parse_args()

    root = Path(args.root)
    out_dir = Path(args.out) if args.out else (root / "figures")

    cases = _discover_cases(root)
    if args.tasks:
        wanted = set([t.strip() for t in args.tasks])
        cases = [c for c in cases if c.task in wanted]

    for c in cases:
        torch_case = root / "torch" / c.task / f"case_{c.case_idx:02d}"
        jt_case = root / "jittor" / c.task / f"case_{c.case_idx:02d}"

        is_text = (_collect_output_text(torch_case) is not None) or (_collect_output_text(jt_case) is not None)
        if is_text:
            out_path = out_dir / c.task / f"case_{c.case_idx:02d}.png"
            render_case_text(root, c, out_path)
            continue

        # Image task: render one figure per output index present in either side.
        indices = set()
        for p in _collect_output_images(torch_case):
            try:
                indices.add(int(p.stem.split("_")[-1]))
            except Exception:
                pass
        for p in _collect_output_images(jt_case):
            try:
                indices.add(int(p.stem.split("_")[-1]))
            except Exception:
                pass
        if not indices:
            indices = {0}
        for k in sorted(indices):
            out_path = out_dir / c.task / f"case_{c.case_idx:02d}_out{k}.png"
            render_case_image(root, c, out_path, output_index=k)

    print("Done. Figures:", out_dir)


if __name__ == "__main__":
    main()
