import re
from pathlib import Path
from typing import Any  # noqa: F401  (ikke lenger brukt, kan fjernes)

import czifile
import numpy as np
import tifffile
from PIL import Image, ImageDraw, ImageFont
from preprocessing_layer import paths


Image.MAX_IMAGE_PIXELS = None


# ----------------------------------------------------------------------
# Konvertering og beskjæring av H&E
# ----------------------------------------------------------------------
def czi_to_png(czi_path: str | Path, png_path: str | Path) -> None:
    with czifile.CziFile(str(czi_path)) as czi:
        arr = czi.asarray()
        axes = getattr(arr, "axes", None)

    if axes:
        slicer = [slice(None) if ax in ("Y", "X", "C") else 0 for ax in axes]
        img = np.squeeze(arr[tuple(slicer)])
    elif arr.ndim == 3 and arr.shape[-1] in (3, 4):
        # Allerede (H, W, C)
        img = arr
    else:
        img = np.squeeze(arr)

    # Skaler til 8-bit (0-255) hvis bildet ikke allerede er uint8
    if img.dtype != np.uint8:
        img_min, img_max = img.min(), img.max()
        if img_max > img_min:
            img_8bit = ((img - img_min) / (img_max - img_min) * 255).astype(np.uint8)
        else:
            img_8bit = np.zeros(img.shape, dtype=np.uint8)
    else:
        img_8bit = img

    Image.fromarray(img_8bit).save(png_path)
    print(f"Lagret PNG til: {png_path} med shape {img_8bit.shape}")


def crop_png_image(
    img_path: str | Path,
    output_path: str | Path,
    x_start: int,
    y_start: int,
    crop_width: int,
    crop_height: int,
) -> None:
    with Image.open(img_path) as img:
        img_w, img_h = img.size

        # Sørg for at crop-boksen holder seg innenfor bildets dimensjoner
        x0 = max(0, min(x_start, img_w - 1))
        y0 = max(0, min(y_start, img_h - 1))
        x1 = max(x0 + 1, min(x0 + crop_width, img_w))
        y1 = max(y0 + 1, min(y0 + crop_height, img_h))

        crop_box = (x0, y0, x1, y1)
        cropped_img = img.crop(crop_box)
        cropped_img.save(output_path)

    print(
        f"Ferdig! Lagret {output_path} med dimensjoner "
        f"{cropped_img.size[0]}x{cropped_img.size[1]} px (boks: {crop_box})."
    )


def _to_uint8(arr: np.ndarray) -> np.ndarray:
    a = arr.astype(np.float32)
    lo, hi = np.percentile(a[::max(1, a.shape[0] // 500), ::max(1, a.shape[1] // 500)], (1, 99.5))
    if hi <= lo:
        hi = lo + 1
    return (np.clip((a - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)


# ----------------------------------------------------------------------
# Transformasjon H&E -> CODEX
# ----------------------------------------------------------------------
def transform_from_scale_and_landmark(
    scale: float,
    he_point: tuple[float, float],
    codex_point: tuple[float, float],
) -> tuple[float, float, float]:
    """Kjent skala + ett landemerke -> (scale, tx, ty)."""
    tx = codex_point[0] - scale * he_point[0]
    ty = codex_point[1] - scale * he_point[1]
    return scale, tx, ty


def transform_from_scale_and_offset(
    scale: float,
    offset_x: float = 0.0,
    offset_y: float = 0.0,
) -> tuple[float, float, float]:
    """
    scale    = CODEX-px per H&E-px (under 1 hvis CODEX har lavere oppløsning,
               f.eks. 0.25 / 0.377 = 0.66).
    offset_* = hvor CODEX-bildets øvre venstre hjørne ligger i H&E-piksler.
    """
    return scale, -scale * offset_x, -scale * offset_y


def he_box_to_codex_box(
    he_box: tuple[int, int, int, int],
    transform: tuple[float, float, float],
) -> tuple[int, int, int, int]:
    """
    he_box = (x0, y0, x1, y1) i H&E-piksler (samme format som PIL sin crop-boks).
    Returnerer (x0, y0, x1, y1) i CODEX-piksler.
    """
    scale, tx, ty = transform
    x0, y0, x1, y1 = he_box
    return (
        int(round(scale * x0 + tx)),
        int(round(scale * y0 + ty)),
        int(round(scale * x1 + tx)),
        int(round(scale * y1 + ty)),
    )


# ----------------------------------------------------------------------
# Visuell kontroll
# ----------------------------------------------------------------------
def _resize_keep_dtype(arr: np.ndarray, size_wh: tuple[int, int]) -> np.ndarray:
    """Skalerer et 2D-array til (bredde, høyde) med bilineær interpolasjon og beholder dtype."""
    img = Image.fromarray(arr.astype(np.float32), mode="F")
    out = np.asarray(img.resize(size_wh, Image.BILINEAR))
    if np.issubdtype(arr.dtype, np.integer):
        info = np.iinfo(arr.dtype)
        out = np.clip(np.rint(out), info.min, info.max)
    return out.astype(arr.dtype)


def _save_comparison(he_crop_path: str | Path, codex_crop: np.ndarray, out_file: Path, side: int = 800) -> None:
    """H&E-utsnitt og CODEX-utsnitt side om side, begge skalert til samme høyde."""
    he = Image.open(he_crop_path).convert("RGB")
    cx = Image.fromarray(_to_uint8(codex_crop)).convert("RGB")
    f_he = side / he.height
    f_cx = side / cx.height
    he = he.resize((max(1, int(he.width * f_he)), side), Image.BILINEAR)
    cx = cx.resize((max(1, int(cx.width * f_cx)), side), Image.BILINEAR)
    canvas = Image.new("RGB", (he.width + cx.width + 10, side), "white")
    canvas.paste(he, (0, 0))
    canvas.paste(cx, (he.width + 10, 0))
    canvas.save(out_file)
    print(f"  Lagret sammenligning: {out_file}")


def _save_overview(c_arr: np.ndarray, box: tuple[int, int, int, int], out_file: Path, max_side: int = 1200) -> None:
    """Nedskalert CODEX-bilde med den beskårne boksen tegnet inn i rødt."""
    H, W = c_arr.shape
    step = max(1, int(round(max(H, W) / max_side)))
    small = Image.fromarray(_to_uint8(c_arr[::step, ::step])).convert("RGB")
    x0, y0, x1, y1 = box
    ImageDraw.Draw(small).rectangle(
        [x0 / step, y0 / step, x1 / step, y1 / step], outline="red", width=3
    )
    small.save(out_file)
    print(f"  Lagret oversikt: {out_file}")


def save_he_overview(
    he_path: str | Path,
    he_box: tuple[int, int, int, int],
    out_file: Path,
    max_side: int = 1200,
) -> None:
    """Nedskalert H&E-bilde med he_box tegnet inn i rødt."""
    with Image.open(he_path) as im:
        W, H = im.size
        scale = max_side / max(W, H)
        small_w = max(1, int(round(W * scale)))
        small_h = max(1, int(round(H * scale)))
        small = im.resize((small_w, small_h), Image.Resampling.BILINEAR).convert("RGB")

    sx = small_w / W
    sy = small_h / H
    x0, y0, x1, y1 = he_box

    ImageDraw.Draw(small).rectangle(
        [x0 * sx, y0 * sy, x1 * sx, y1 * sy],
        outline="red",
        width=3,
    )
    small.save(out_file)
    print(f"  Lagret H&E-oversikt: {out_file}")


# ----------------------------------------------------------------------
# Lesing av CODEX-filer
# ----------------------------------------------------------------------
def read_codex_2d(c_path: str | Path) -> np.ndarray:
    """Leser et CODEX-bilde som 2D-array (H, W). Tar første plan hvis flere."""
    with tifffile.TiffFile(c_path) as tif:
        arr = tif.asarray()
    arr = np.squeeze(arr)
    while arr.ndim > 2:
        print(f"  ADVARSEL: {Path(c_path).name} har shape {arr.shape}; bruker første plan.")
        arr = arr[0]
    return arr


def get_um_per_px(c_path: str | Path) -> float | None:
    """Prøver å lese µm/piksel fra TIFF-metadata (OME-XML eller oppløsningstagger)."""
    with tifffile.TiffFile(c_path) as tif:
        # 1) OME-XML
        if tif.ome_metadata:
            m = re.search(r'PhysicalSizeX="([\d.eE+-]+)"', tif.ome_metadata)
            if m:
                return float(m.group(1))

        # 2) Standard TIFF-tagger
        page = tif.pages[0]
        xres = page.tags.get("XResolution")
        unit = page.tags.get("ResolutionUnit")
        if xres is not None:
            num, den = xres.value
            if num and den:
                px_per_unit = num / den
                unit_val = unit.value if unit is not None else 2
                # 2 = tomme (25400 µm), 3 = cm (10000 µm)
                um_per_unit = {2: 25400.0, 3: 10000.0}.get(int(unit_val))
                if um_per_unit and px_per_unit > 0:
                    return um_per_unit / px_per_unit
    return None


def print_codex_info(codex_paths: dict[str, str]) -> None:
    """Skriver ut størrelse og oppløsning for hver CODEX-fil."""
    for marker, p in codex_paths.items():
        with tifffile.TiffFile(p) as tif:
            shape = tif.pages[0].shape
            dtype = tif.pages[0].dtype
        um = get_um_per_px(p)
        um_txt = f"{um:.4f} µm/px" if um else "ukjent (ikke i metadata)"
        print(f"{marker}: shape={shape} (H, W), dtype={dtype}, oppløsning={um_txt}")


# ----------------------------------------------------------------------
# Beskjæring av CODEX
# ----------------------------------------------------------------------
def crop_codex_images(
    codex_paths: dict[str, str],
    he_box: tuple[int, int, int, int],
    scale: float | None = None,
    offset_x: float = 0.0,
    offset_y: float = 0.0,
    transform: tuple[float, float, float] | None = None,
    resize_to_he_size: bool = False,
    allow_clip: bool = False,
    he_crop_path: str | Path | None = None,
    preview_marker: str = "DAPI",
    compare_markers: list[str] | set[str] | None = None,
) -> None:
    paths.ensure_dirs()

    if transform is None:
        if scale is None:
            raise ValueError("Oppgi enten scale (+ offset_x/offset_y) eller transform.")
        transform = transform_from_scale_and_offset(scale, offset_x, offset_y)
    print(f"Skala H&E -> CODEX: {transform[0]:.5f} (CODEX-px per H&E-px)")

    cx0, cy0, cx1, cy1 = he_box_to_codex_box(he_box, transform)
    print(f"H&E-boks {he_box} -> CODEX-boks ({cx0}, {cy0}, {cx1}, {cy1})")

    allowed_compare = set(compare_markers) if compare_markers is not None else None
    collected_panels: list[tuple[str, Image.Image]] = []

    for marker, c_path in codex_paths.items():
        c_arr = read_codex_2d(c_path)
        H, W = c_arr.shape
        print(f"{marker}: CODEX-størrelse {W}x{H} (bredde x høyde)")

        x0, y0, x1, y1 = cx0, cy0, cx1, cy1
        inside = x0 >= 0 and y0 >= 0 and x1 <= W and y1 <= H
        if not inside:
            if not allow_clip:
                raise ValueError(
                    f"CODEX-boksen ({x0}, {y0}, {x1}, {y1}) ligger helt eller delvis "
                    f"utenfor CODEX-bildet ({W}x{H}). Sjekk skala/offset, eller "
                    "velg et H&E-utsnitt som ligger innenfor ROI-en."
                )
            x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
            if x1 <= x0 or y1 <= y0:
                raise ValueError("CODEX-boksen ligger helt utenfor CODEX-bildet.")
            print(f"  ADVARSEL: boksen klippet til ({x0}, {y0}, {x1}, {y1}).")

        c_crop = c_arr[y0:y1, x0:x1]
        suffix = ""
        if resize_to_he_size:
            he_w = he_box[2] - he_box[0]
            he_h = he_box[3] - he_box[1]
            c_crop = _resize_keep_dtype(c_crop, (he_w, he_h))
            suffix = "_resized"

        out_file = paths.TILES_MIF / f"codex_{marker}_x{x0}_y{y0}_{x1 - x0}x{y1 - y0}{suffix}.tif"
        tifffile.imwrite(str(out_file), c_crop)
        print(f"  Lagret {out_file} | shape={c_crop.shape} | dtype={c_crop.dtype}")

        if marker == preview_marker:
            _save_overview(c_arr, (x0, y0, x1, y1), paths.OVERVIEW_DIR / "codex_overview_box.png")

        if he_crop_path and (allowed_compare is None or marker in allowed_compare):
            cx_rgb = Image.fromarray(_to_uint8(c_crop)).convert("RGB")
            collected_panels.append((marker, cx_rgb))

        del c_arr

    if he_crop_path and collected_panels:
        _save_multi_comparison(
            he_crop_path=he_crop_path,
            marker_panels=collected_panels,
            out_file=paths.TMP_DIR / "compare_he_vs_codex.png",
        )






def _load_label_font(size: int = 28) -> ImageFont.ImageFont:
    """Prøver å laste en tydelig systemfont, med trygg fallback til standardfont."""
    candidates = [
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/Arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ]
    for font_path in candidates:
        if Path(font_path).exists():
            try:
                return ImageFont.truetype(font_path, size=size)
            except OSError:
                pass
    return ImageFont.load_default()


def _make_panel(img_rgb: Image.Image, label: str, side: int, font: ImageFont.ImageFont, header_h: int = 46) -> Image.Image:
    """Skalerer et RGB-bilde til høyde `side` og legger på en navnestripe på toppen."""
    scale_h = side / max(1, img_rgb.height)
    w = max(1, int(round(img_rgb.width * scale_h)))
    resized = img_rgb.resize((w, side), Image.Resampling.BILINEAR)

    panel_w = max(w, 120)
    panel = Image.new("RGB", (panel_w, side + header_h), (255, 255, 255))
    draw = ImageDraw.Draw(panel)

    # Bakgrunnsstripe og sentrert/venstrejustert markørnavn
    draw.rectangle([0, 0, panel_w, header_h], fill=(30, 30, 30))
    bbox = draw.textbbox((0, 0), label, font=font)
    text_h = bbox[3] - bbox[1]
    text_y = max(0, (header_h - text_h) // 2 - bbox[1])
    draw.text((12, text_y), label, fill=(255, 255, 255), font=font)

    # Sentrer bildet horisontalt hvis labelen er bredere enn selve utsnittet
    img_x = (panel_w - w) // 2
    panel.paste(resized, (img_x, header_h))
    return panel


def _save_multi_comparison(
    he_crop_path: str | Path | None,
    marker_panels: list[tuple[str, Image.Image]],
    out_file: Path,
    side: int = 800,
    gap: int = 12,
) -> None:
    """Lagrer H&E og én eller flere CODEX-markører på rad med markørnavn på toppen."""
    if not marker_panels:
        return

    out_file.parent.mkdir(parents=True, exist_ok=True)
    font = _load_label_font(size=28)
    header_h = 46

    panels: list[Image.Image] = []

    if he_crop_path and Path(he_crop_path).exists():
        with Image.open(he_crop_path) as he_im:
            panels.append(_make_panel(he_im.convert("RGB"), "H&E", side=side, font=font, header_h=header_h))

    for marker_name, cx_rgb in marker_panels:
        panels.append(_make_panel(cx_rgb, marker_name, side=side, font=font, header_h=header_h))

    total_w = sum(p.width for p in panels) + gap * (len(panels) - 1)
    total_h = side + header_h

    canvas = Image.new("RGB", (total_w, total_h), (255, 255, 255))
    x_cursor = 0
    for p in panels:
        canvas.paste(p, (x_cursor, 0))
        x_cursor += p.width + gap

    canvas.save(out_file)
    print(f"  Lagret sammenligning ({len(marker_panels)} markører): {out_file}")



# ----------------------------------------------------------------------
# Hovedfunksjon
# ----------------------------------------------------------------------
def run_single_tissue(
    he_file: str | Path,
    mif_files: list[str | Path] | dict[str, str | Path],
    *,
    he_box: tuple[int, int, int, int] = (14000, 17000, 17000, 20000),
    scale: float = 0.2546,
    offset_x: float = 600.0,
    offset_y: float = 0.0,
    preview_marker: str = "CD45",
    compare_markers: list[str] | set[str] | None = None,
    resize_to_he_size: bool = False,
    allow_clip: bool = False,
) -> dict[str, Path]:
    """Beskjærer H&E og mIF/CODEX for ett vev. Alle utdata havner i mappene definert i paths.py."""
    paths.ensure_dirs()
    he_path = Path(he_file)

    # Normaliser mIF-filer til {marker_navn: filsti_str}
    if isinstance(mif_files, dict):
        codex_paths = {k: str(v) for k, v in mif_files.items()}
    else:
        codex_paths = {}
        for idx, p in enumerate(mif_files):
            path_obj = Path(p)
            marker = path_obj.stem.split("_")[-1].replace("-kopi", "") or f"marker_{idx}"
            codex_paths[marker] = str(path_obj)

    if not codex_paths:
        raise ValueError("No mIF files provided to run_single_tissue.")

    print_codex_info(codex_paths)

    # Konverter .czi til .png hvis nødvendig
    if he_path.suffix.lower() == ".czi":
        he_png_path = paths.TMP_DIR / f"{he_path.stem}.png"
        czi_to_png(he_path, he_png_path)
    else:
        he_png_path = he_path

    x0, y0, x1, y1 = he_box
    he_crop_path = paths.TILES_HE / f"he_crop_{x1 - x0}x{y1 - y0}.png"
    crop_png_image(
        img_path=he_png_path,
        output_path=he_crop_path,
        x_start=x0,
        y_start=y0,
        crop_width=x1 - x0,
        crop_height=y1 - y0,
    )

    active_preview = preview_marker if preview_marker in codex_paths else next(iter(codex_paths))

    crop_codex_images(
        codex_paths=codex_paths,
        he_box=he_box,
        scale=scale,
        offset_x=offset_x,
        offset_y=offset_y,
        resize_to_he_size=resize_to_he_size,
        he_crop_path=he_crop_path,
        allow_clip=allow_clip,
        preview_marker=active_preview,
        compare_markers=compare_markers,
    )

    overview_path = paths.OVERVIEW_DIR / "he_overview_box.png"
    save_he_overview(he_png_path, he_box, overview_path)

    return {
        "he_crop": he_crop_path,
        "mif_dir": paths.TILES_MIF,
        "overview": overview_path,
    }