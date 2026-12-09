
from pathlib import Path
from PIL import Image, ImageDraw
import czifile
import xml.etree.ElementTree as ET
import numpy as np
import tifffile


Image.MAX_IMAGE_PIXELS = None


def crop_png_image(
    img_path: str = "images/input_images/HE_PS15.19650-B3_Slide2_20210517.png",
    output_path: str = "images/cropped_pairs/he_crop_3000x3000.png",
    x_start: int = 14000,
    y_start: int = 17000,
    crop_width: int = 3000,
    crop_height: int = 3000,
):
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    # 1. Last inn .png-bildet
    with Image.open(img_path) as img:
        img_w, img_h = img.size

        # Soerg for at crop-boksen holder seg innenfor bildets dimensjoner
        x0 = max(0, min(x_start, img_w - 1))
        y0 = max(0, min(y_start, img_h - 1))
        x1 = max(x0 + 1, min(x0 + crop_width, img_w))
        y1 = max(y0 + 1, min(y0 + crop_height, img_h))

        # 2. Beskjaer direkte i pikselkoordinater uten skalering
        crop_box = (x0, y0, x1, y1)
        cropped_img = img.crop(crop_box)

        # 3. Lagre utsnittet (formatet foelger filendelsen i output_path, f.eks. .png eller .tif)
        cropped_img.save(output_path)

    print(
        f"Ferdig! Lagret {output_path} med dimensjoner "
        f"{cropped_img.size[0]}x{cropped_img.size[1]} px (boks: {crop_box})."
    )




"""
Beskjærer CODEX-bilder (TIFF) slik at de dekker samme område som et
H&E-utsnitt.

Koordinatmodellen er:
    codex_x = scale * he_x + tx
    codex_y = scale * he_y + ty
(He = H&E-piksler i hele lysbildet, codex = piksler i CODEX-ROI-bildet.)

Du kan få skala og offset på to måter:
  A) Fra metadata + ett landemerke:   scale = he_um_per_px / codex_um_per_px
  B) Fra to eller flere landemerker:  skala og offset regnes ut ved minste kvadrater

Et landemerke er ett punkt som du ser både i H&E-bildet (he_x, he_y) og i
CODEX-bildet (codex_x, codex_y), f.eks. et hjørne av vevet eller et kar.
"""



# ----------------------------------------------------------------------
# Hjelpefunksjoner: les info fra CODEX-filene
# ----------------------------------------------------------------------
def read_codex_2d(c_path: str) -> np.ndarray:
    """Leser et CODEX-bilde som 2D-array (H, W). Tar første plan hvis flere."""
    with tifffile.TiffFile(c_path) as tif:
        arr = tif.asarray()
    arr = np.squeeze(arr)
    while arr.ndim > 2:
        print(f"  ADVARSEL: {Path(c_path).name} har shape {arr.shape}; bruker første plan.")
        arr = arr[0]
    return arr


def get_um_per_px(c_path: str) -> float | None:
    """Prøver å lese µm/piksel fra TIFF-metadata (OME-XML eller oppløsningstagger)."""
    with tifffile.TiffFile(c_path) as tif:
        # 1) OME-XML
        if tif.ome_metadata:
            import re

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


def print_codex_info(codex_paths: dict[str, str]):
    """Skriver ut størrelse og oppløsning for hver CODEX-fil. Kjør denne først."""
    for marker, p in codex_paths.items():
        with tifffile.TiffFile(p) as tif:
            shape = tif.pages[0].shape
            dtype = tif.pages[0].dtype
        um = get_um_per_px(p)
        um_txt = f"{um:.4f} µm/px" if um else "ukjent (ikke i metadata)"
        print(f"{marker}: shape={shape} (H, W), dtype={dtype}, oppløsning={um_txt}")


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


def transform_from_landmarks(
    he_points: list[tuple[float, float]],
    codex_points: list[tuple[float, float]],
) -> tuple[float, float, float]:
    """
    Minste kvadraters tilpasning av (scale, tx, ty) fra >= 2 landemerkepar.
    Antar ingen rotasjon/speiling og lik skala i x og y.
    """
    if len(he_points) != len(codex_points) or len(he_points) < 2:
        raise ValueError("Trenger minst 2 landemerkepar (like mange i H&E og CODEX).")

    A, b = [], []
    for (hx, hy), (cx, cy) in zip(he_points, codex_points):
        A.append([hx, 1, 0])
        b.append(cx)
        A.append([hy, 0, 1])
        b.append(cy)
    sol, *_ = np.linalg.lstsq(np.array(A, float), np.array(b, float), rcond=None)
    scale, tx, ty = sol

    # Rapporter hvor godt det passer
    errs = []
    for (hx, hy), (cx, cy) in zip(he_points, codex_points):
        errs.append(np.hypot(scale * hx + tx - cx, scale * hy + ty - cy))
    print(
        f"Transformasjon: scale={scale:.5f}, tx={tx:.1f}, ty={ty:.1f} | "
        f"feil per landemerke (CODEX-px): {[round(e, 1) for e in errs]}"
    )
    return float(scale), float(tx), float(ty)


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
# Hovedfunksjon: beskjaer CODEX
# ----------------------------------------------------------------------
def crop_codex_images(
    codex_paths: dict[str, str],
    out_dir: str,
    he_box: tuple[int, int, int, int],
    scale: float | None = None,
    offset_x: float = 0.0,
    offset_y: float = 0.0,
    transform: tuple[float, float, float] | None = None,
    resize_to_he_size: bool = False,
    allow_clip: bool = False,
    he_crop_path: str | None = None,
    preview_marker: str = "DAPI",
):
    """
    Beskjærer hver CODEX-kanal til området som tilsvarer he_box.

    he_box:   (x0, y0, x1, y1) i H&E-piksler, samme som du brukte til H&E-cropen.

    Gi ENTEN:
      scale (+ offset_x/offset_y):
          scale    = CODEX-px per H&E-px, f.eks. he_um_per_px / codex_um_per_px.
                     Lavere CODEX-oppløsning gir scale < 1.
          offset_* = hvor CODEX-bildets øvre venstre hjørne ligger i H&E-piksler.
      transform:
          ferdig (scale, tx, ty) fra transform_from_landmarks eller
          transform_from_scale_and_landmark.

    resize_to_he_size: hvis True skaleres CODEX-utsnittet opp til samme
          pikselstørrelse som H&E-utsnittet (bilineær interpolasjon).
          Det gir ingen ny informasjon, men gjør at bildene kan legges oppå hverandre.
    he_crop_path: valgfritt; hvis satt lages en sammenligningsfigur H&E vs CODEX.
    """
    if transform is None:
        if scale is None:
            raise ValueError("Oppgi enten scale (+ offset_x/offset_y) eller transform.")
        transform = transform_from_scale_and_offset(scale, offset_x, offset_y)
    print(f"Skala H&E -> CODEX: {transform[0]:.5f} (CODEX-px per H&E-px)")

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    cx0, cy0, cx1, cy1 = he_box_to_codex_box(he_box, transform)
    print(f"H&E-boks {he_box} -> CODEX-boks ({cx0}, {cy0}, {cx1}, {cy1})")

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
        out_file = out_path / f"codex_{marker}_x{x0}_y{y0}_{x1 - x0}x{y1 - y0}{suffix}.tif"
        tifffile.imwrite(str(out_file), c_crop)
        print(f"  Lagret {out_file} | shape={c_crop.shape} | dtype={c_crop.dtype}")

        if marker == preview_marker:
            _save_overview(c_arr, (x0, y0, x1, y1), out_path / "codex_overview_box.png")
            if he_crop_path:
                _save_comparison(he_crop_path, c_crop, out_path / "compare_he_vs_codex.png")

        del c_arr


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


def _to_uint8(arr: np.ndarray) -> np.ndarray:
    a = arr.astype(np.float32)
    lo, hi = np.percentile(a[::max(1, a.shape[0] // 500), ::max(1, a.shape[1] // 500)], (1, 99.5))
    if hi <= lo:
        hi = lo + 1
    return (np.clip((a - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)


def _save_overview(c_arr, box, out_file: Path, max_side: int = 1200):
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


def _save_comparison(he_crop_path: str, codex_crop: np.ndarray, out_file: Path, side: int = 800):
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


def save_he_overview(
    he_path: str,
    he_box: tuple[int, int, int, int],
    out_file: str | Path,
    max_side: int = 1200,
):
    """Nedskalert H&E-bilde med he_box tegnet inn i rødt."""
    out_path = Path(out_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)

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
    small.save(out_path)
    print(f"  Lagret H&E-oversikt: {out_path}")


# ----------------------------------------------------------------------
# Eksempel
# ----------------------------------------------------------------------
if __name__ == "__main__":
    codex_paths = {
        "CD45": "images/input_images/ROI001_035_PS15.19650-B3_CD45.tif",
        "DAPI": "images/input_images/ROI001_035_PS15.19650-B3_DAPI.tif",
        "Ecad": "images/input_images/ROI001_035_PS15.19650-B3_Ecad.tif",
    }

    # STEG 1: Se størrelse og eventuell oppløsning på CODEX-filene
    print_codex_info(codex_paths)

    # STEG 2: Samme boks som du brukte i crop_png_image: (x0, y0, x1, y1)
    x_start, y_start, w, h = 14000, 17000, 3000, 3000
    he_box = (x_start, y_start, x_start + w, y_start + h)

    # STEG 3: Skala og offset.
    # scale = CODEX-px per H&E-px. CODEX har lavere oppløsning, så scale < 1.
    # Eksempel: H&E 0.25 µm/px og CODEX 0.377 µm/px -> scale = 0.25 / 0.377 ≈ 0.66
    scale = 0.25            # <- fyll inn, f.eks. 0.25 / 0.377
    offset_x = 600.0          # CODEX-bildets øvre venstre hjørne i H&E-px (x)
    offset_y = 0.0          # CODEX-bildets øvre venstre hjørne i H&E-px (y)

    # Alternativ: finn skala og offset fra landemerker (anbefalt, gir feilestimat):
    # transform = transform_from_landmarks(
    #     he_points=[(15000, 18000), (20000, 22000)],
    #     codex_points=[(1200, 900), (3100, 2400)],
    # )
    # ...og send transform=transform til crop_codex_images i stedet for scale/offset.

    if scale is None:
        raise SystemExit("Fyll inn scale (og offset) i steg 3 først.")

    # STEG 4: Beskjær
    crop_codex_images(
        codex_paths=codex_paths,
        out_dir="images/cropped_pairs",
        he_box=he_box,
        scale=scale,
        offset_x=offset_x,
        offset_y=offset_y,
        resize_to_he_size=False,   # True = skaler CODEX-utsnittet opp til H&E-størrelse
        he_crop_path="images/cropped_pairs/he_crop_3000x3000.png",
        allow_clip=False,
    )

    save_he_overview(
        he_path="images/input_images/HE_PS15.19650-B3_Slide2_20210517.png",
        he_box=he_box,
        out_file="images/cropped_pairs/he_overview_box.png",
        max_side=1200,
    )