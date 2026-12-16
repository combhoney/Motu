import random
import re
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

from src.config import BACKGROUNDS_DIR, FONTS_DIR

THUMB_W = 1920
THUMB_H = 1080
MAX_THUMB_BYTES = 1_000_000  # সর্বোচ্চ ১ এমবি (১,০০০,০০০ বাইট)
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
FONT_EXTENSIONS = {".ttf", ".otf"}

# লাইন ১: ডার্ক রেড | লাইন ২: গাঢ় কালো
DARK_RED_COLOR = (145, 0, 12, 255)
DEEP_BLACK_COLOR = (12, 12, 14, 255)


def list_thumbnail_backgrounds() -> list[Path]:
    if not BACKGROUNDS_DIR.exists():
        return []
    return sorted(
        [
            p
            for p in BACKGROUNDS_DIR.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS and p.stat().st_size > 1024
        ]
    )


def list_thumbnail_fonts() -> list[Path]:
    if not FONTS_DIR.exists():
        return []
    return sorted(
        [
            p
            for p in FONTS_DIR.iterdir()
            if p.is_file() and p.suffix.lower() in FONT_EXTENSIONS and p.stat().st_size > 4096
        ]
    )


def _prepare_bg_16_9(bg_path: Path) -> Image.Image:
    """
    ১. EXIF ওরিয়েন্টেশন ঠিক করে।
    ২. ভার্টিকেল (height > width) হলে প্রথমে ৯০° রোটেট করে হরাইজন্টাল করে।
    ৩. আগে থেকেই 16:9 থাকলে ক্রপ না করে সরাসরি রিসাইজ করে;
       না হলে দুই সাইড বা উপর-নিচ সমানভাবে ক্রপ করে ঠিক 16:9 (1920x1080) তৈরি করে।
    """
    img = Image.open(bg_path)
    img = ImageOps.exif_transpose(img).convert("RGB")
    w, h = img.size

    if h > w:
        img = img.rotate(90, expand=True)
        w, h = img.size
        print(f"[Thumbnail] ভার্টিকেল ব্যাকগ্রাউন্ড রোটেট করা হয়েছে: {bg_path.name} -> {w}x{h}", flush=True)

    target_ratio = 16.0 / 9.0
    cur_ratio = w / float(h)

    if abs(cur_ratio - target_ratio) > 0.01:
        if cur_ratio > target_ratio:
            new_w = int(round(h * target_ratio))
            x0 = max(0, (w - new_w) // 2)
            img = img.crop((x0, 0, x0 + new_w, h))
        else:
            new_h = int(round(w / target_ratio))
            y0 = max(0, (h - new_h) // 2)
            img = img.crop((0, y0, w, y0 + new_h))

    if img.size != (THUMB_W, THUMB_H):
        img = img.resize((THUMB_W, THUMB_H), Image.Resampling.LANCZOS)

    return img.convert("RGBA")


def _font_family_key(font_path: Path) -> str:
    stem = font_path.stem.lower()
    stem = re.sub(
        r"[-_ ]?(trial|freeversion|demo|personal\s*use|copy|regular|extrabold|bold|black|heavy|medium|light|cold|warm|italic)",
        "",
        stem,
    )
    cleaned = re.sub(r"[^a-z0-9]", "", stem)
    return cleaned or font_path.stem.lower()


def _font_supports_text(font_path: Path, text: str) -> bool:
    try:
        font = ImageFont.truetype(str(font_path), size=48)
        for ch in set(text):
            if ch.isspace():
                continue
            mask = font.getmask(ch)
            if mask.size[0] <= 0 or mask.size[1] <= 0:
                return False
        return True
    except Exception:
        return False


def _pick_two_distinct_fonts(line1: str, line2: str) -> tuple[Path, Path]:
    all_fonts = list_thumbnail_fonts()
    if not all_fonts:
        raise FileNotFoundError(f"'{FONTS_DIR}' ফোল্ডারে কোনো .ttf বা .otf ফন্ট পাওয়া যায়নি!")

    family_buckets: dict[str, list[Path]] = {}
    for fp in all_fonts:
        key = _font_family_key(fp)
        family_buckets.setdefault(key, []).append(fp)

    distinct_candidates: list[tuple[str, Path]] = []
    for key, paths in family_buckets.items():
        ttf_first = sorted(paths, key=lambda p: (0 if p.suffix.lower() == ".ttf" else 1, p.name))
        distinct_candidates.append((key, ttf_first[0]))

    random.shuffle(distinct_candidates)

    font1: Path | None = None
    font1_key: str | None = None
    for key, fp in distinct_candidates:
        if _font_supports_text(fp, line1):
            font1 = fp
            font1_key = key
            break

    font2: Path | None = None
    for key, fp in distinct_candidates:
        if key != font1_key and _font_supports_text(fp, line2):
            font2 = fp
            break

    if font1 is None:
        font1 = distinct_candidates[0][1]
    if font2 is None:
        others = [fp for _, fp in distinct_candidates if fp != font1]
        font2 = others[0] if others else font1

    return font1, font2


def _split_two_lines(slogan: str) -> tuple[str, str]:
    words = [w.strip() for w in slogan.upper().split() if w.strip()]
    if not words:
        return "SILENCE", "IS POWER"
    if len(words) == 1:
        return words[0], ""
    if len(words) == 2:
        return words[0], words[1]

    best_idx = 1
    best_diff = 10**9
    for i in range(1, len(words)):
        l1 = " ".join(words[:i])
        l2 = " ".join(words[i:])
        diff = abs(len(l1) - len(l2))
        if diff < best_diff:
            best_diff = diff
            best_idx = i
    return " ".join(words[:best_idx]), " ".join(words[best_idx:])


def _fit_font_to_box(font_path: Path, text: str, max_w: int, max_h: int, start_size: int = 560) -> ImageFont.FreeTypeFont:
    probe = ImageDraw.Draw(Image.new("L", (THUMB_W, THUMB_H), 0))
    for sz in range(start_size, 48, -6):
        font = ImageFont.truetype(str(font_path), size=sz)
        bb = probe.textbbox((0, 0), text, font=font)
        tw = bb[2] - bb[0]
        th = bb[3] - bb[1]
        if tw <= max_w and th <= max_h:
            return font
    return ImageFont.truetype(str(font_path), size=48)


def _save_jpeg_under_limit(img_rgb: Image.Image, output_jpg: Path, max_bytes: int = MAX_THUMB_BYTES) -> tuple[int, int]:
    """
    সর্বোচ্চ সম্ভাব্য কোয়ালিটিতে JPEG সেভ করে যেন ফাইল সাইজ অবশ্যই max_bytes (1 MB)-এর নিচে থাকে।
    """
    attempts = [
        (94, 0),
        (90, 0),
        (86, 0),
        (82, 0),
        (84, 2),
        (78, 2),
        (72, 2),
        (65, 2),
        (58, 2),
        (50, 2),
    ]
    used_q = 94
    for q, sub in attempts:
        used_q = q
        img_rgb.save(str(output_jpg), format="JPEG", quality=q, optimize=True, subsampling=sub)
        if output_jpg.stat().st_size <= max_bytes:
            return output_jpg.stat().st_size, used_q

    # বিরল ক্ষেত্রে নয়েজ অনেক বেশি হলে হালকা ডাউনস্কেল (1600x900) করে ১ এমবি নিশ্চিত করা
    fallback_img = img_rgb.resize((1600, 900), Image.Resampling.LANCZOS)
    for q in (82, 74, 65):
        used_q = q
        fallback_img.save(str(output_jpg), format="JPEG", quality=q, optimize=True, subsampling=2)
        if output_jpg.stat().st_size <= max_bytes:
            break
    return output_jpg.stat().st_size, used_q


def create_modern_thumbnail(
    slogan: str,
    output_jpg: Path,
    video_path: Path | None = None,
    seek_sec: float = 0.0,
) -> Path:
    output_jpg.parent.mkdir(parents=True, exist_ok=True)

    bg_files = list_thumbnail_backgrounds()
    if not bg_files:
        raise FileNotFoundError(f"'{BACKGROUNDS_DIR}' ফোল্ডারে কোনো ব্যাকগ্রাউন্ড ছবি পাওয়া যায়নি!")

    chosen_bg = random.choice(bg_files)
    canvas = _prepare_bg_16_9(chosen_bg)

    line1, line2 = _split_two_lines(slogan)
    font1_path, font2_path = _pick_two_distinct_fonts(line1, line2 or line1)

    max_line_w = int(THUMB_W * 0.88)
    max_total_h = int(THUMB_H * 0.80)

    draw = ImageDraw.Draw(canvas)

    if line2:
        line_gap = int(THUMB_H * 0.055)
        max_line_h = (max_total_h - line_gap) // 2

        font1 = _fit_font_to_box(font1_path, line1, max_line_w, max_line_h)
        font2 = _fit_font_to_box(font2_path, line2, max_line_w, max_line_h)

        bb1 = draw.textbbox((0, 0), line1, font=font1)
        bb2 = draw.textbbox((0, 0), line2, font=font2)
        w1, h1 = bb1[2] - bb1[0], bb1[3] - bb1[1]
        w2, h2 = bb2[2] - bb2[0], bb2[3] - bb2[1]

        total_h = h1 + line_gap + h2
        start_y = (THUMB_H - total_h) // 2

        x1 = (THUMB_W - w1) // 2 - bb1[0]
        y1 = start_y - bb1[1]
        x2 = (THUMB_W - w2) // 2 - bb2[0]
        y2 = start_y + h1 + line_gap - bb2[1]

        draw.text((x1, y1), line1, font=font1, fill=DARK_RED_COLOR)
        draw.text((x2, y2), line2, font=font2, fill=DEEP_BLACK_COLOR)
    else:
        font1 = _fit_font_to_box(font1_path, line1, max_line_w, max_total_h)
        bb1 = draw.textbbox((0, 0), line1, font=font1)
        w1, h1 = bb1[2] - bb1[0], bb1[3] - bb1[1]
        x1 = (THUMB_W - w1) // 2 - bb1[0]
        y1 = (THUMB_H - h1) // 2 - bb1[1]
        draw.text((x1, y1), line1, font=font1, fill=DARK_RED_COLOR)

    final_rgb = canvas.convert("RGB")
    size_bytes, final_q = _save_jpeg_under_limit(final_rgb, output_jpg, MAX_THUMB_BYTES)
    size_kb = size_bytes / 1024.0

    print(
        f"[Thumbnail] তৈরি হয়েছে ({THUMB_W}x{THUMB_H}, Q={final_q}, {size_kb:.1f} KB) -> "
        f"BG: '{chosen_bg.name}' | Line1(DarkRed): '{line1}' [{font1_path.name}] | "
        f"Line2(Black): '{line2}' [{font2_path.name}]",
        flush=True,
    )
    return output_jpg
