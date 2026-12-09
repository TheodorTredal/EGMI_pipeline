from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from preprocessing_layer.utils import LoadedImage


@dataclass(frozen=True)
class RegistrationResult:
    """Resultat fra mapping mellom mIF (kilde) og H&E (referanse)."""

    matrix_3x3: np.ndarray
    ncc_score: float
    overlap_fraction: float
    method: str

    def map_he_box_to_mif(
        self,
        x0: int,
        y0: int,
        x1: int,
        y1: int,
    ) -> tuple[float, float, float, float]:
        """Mapper et (x0, y0, x1, y1)-utsnitt i H&E-koordinater til omtrentlige mIF-koordinater.

        Bruker inversen av transformasjonen (H&E -> mIF) på hjørnene og tar bounding box.
        """
        inv_m = np.linalg.inv(self.matrix_3x3)
        corners = np.array(
            [
                [x0, y0, 1.0],
                [x1, y0, 1.0],
                [x1, y1, 1.0],
                [x0, y1, 1.0],
            ],
            dtype=np.float64,
        ).T
        mapped = inv_m @ corners
        mapped = mapped[:2] / mapped[2:3]
        mx0, my0 = mapped.min(axis=1)
        mx1, my1 = mapped.max(axis=1)
        return float(mx0), float(my0), float(mx1), float(my1)


def to_grayscale_preview(image: LoadedImage, max_side: int = 1024) -> tuple[np.ndarray, float]:
    """Lager et nedskalert 2D float-bilde i [0, 1] for rask sammenligning og registrering.

    Returnerer (preview_2d, scale_to_original) der original_coord = preview_coord * scale.
    """
    arr = image.array
    if arr.ndim == 3:
        if image.modality_hint == "he_rgb" and arr.shape[2] == 3:
            # Mørkere verdier = mer vev/kjerner i H&E -> inverter så vev blir lyst som i mIF
            gray = 1.0 - (arr.astype(np.float32).mean(axis=-1) / 255.0)
        else:
            # For fluorescens/mIF: maks intensitet på tvers av kanaler fremhever signal
            f = arr.astype(np.float32)
            denom = float(np.percentile(f, 99.5)) if f.size > 0 else 1.0
            denom = denom if denom > 0 else 1.0
            gray = np.clip(f.max(axis=-1) / denom, 0.0, 1.0)
    else:
        f = arr.astype(np.float32)
        denom = float(np.percentile(f, 99.5)) if f.size > 0 else 1.0
        denom = denom if denom > 0 else 1.0
        gray = np.clip(f / denom, 0.0, 1.0)

    h, w = gray.shape
    longest = max(h, w)
    if longest <= max_side:
        return gray.astype(np.float32), 1.0

    scale = longest / float(max_side)
    new_w = max(1, int(round(w / scale)))
    new_h = max(1, int(round(h / scale)))
    im = Image.fromarray(np.clip(gray * 255.0, 0, 255).astype(np.uint8), mode="L")
    resized = np.asarray(im.resize((new_w, new_h), resample=Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    return resized, float(scale)


def fit_affine_from_landmarks(
    src_points_xy: list[tuple[float, float]],
    dst_points_xy: list[tuple[float, float]],
) -> np.ndarray:
    """Beregner 3x3 affin transformasjonsmatrise som mapper src_points (mIF) -> dst_points (H&E).

    Krever minst 3 ikke-kollineære punktpar (4-6 punkter anbefales).
    """
    src = np.asarray(src_points_xy, dtype=np.float64)
    dst = np.asarray(dst_points_xy, dtype=np.float64)
    if src.shape != dst.shape or src.ndim != 2 or src.shape[1] != 2:
        raise ValueError("src_points_xy og dst_points_xy må ha samme form (N, 2).")
    if len(src) < 3:
        raise ValueError("Minst 3 punktpar kreves for å beregne en affin transformasjon.")

    # Løser [x, y, 1] @ A = [u, v] med minste kvadraters metode
    ones = np.ones((len(src), 1), dtype=np.float64)
    design = np.hstack([src, ones])
    params, _, _, _ = np.linalg.lstsq(design, dst, rcond=None)  # form (3, 2)

    mat = np.eye(3, dtype=np.float64)
    mat[:2, :2] = params[:2, :].T
    mat[:2, 2] = params[2, :]
    return mat


def warp_to_reference(
    moving_2d: np.ndarray,
    matrix_3x3: np.ndarray,
    out_shape_hw: tuple[int, int],
) -> np.ndarray:
    """Transformerer moving_2d (mIF) inn i referansebildets (H&E) koordinatsystem."""
    out_h, out_w = out_shape_hw
    inv_m = np.linalg.inv(matrix_3x3)
    # PIL affine forventer (a, b, c, d, e, f) for bakovermapping (dst -> src)
    pil_coeffs = (
        float(inv_m[0, 0]),
        float(inv_m[0, 1]),
        float(inv_m[0, 2]),
        float(inv_m[1, 0]),
        float(inv_m[1, 1]),
        float(inv_m[1, 2]),
    )
    im = Image.fromarray(np.clip(moving_2d * 255.0, 0, 255).astype(np.uint8), mode="L")
    warped = im.transform((out_w, out_h), Image.Resampling.BILINEAR, pil_coeffs)
    return np.asarray(warped, dtype=np.float32) / 255.0


def compute_ncc(ref_2d: np.ndarray, warped_2d: np.ndarray) -> tuple[float, float]:
    """Beregner normalisert krysskorrelasjon (NCC) og overlappsandel der warped > 0."""
    mask = warped_2d > 0.01
    overlap_fraction = float(mask.mean())
    if int(mask.sum()) < 10:
        return 0.0, overlap_fraction

    a = ref_2d[mask].astype(np.float64)
    b = warped_2d[mask].astype(np.float64)
    a = a - a.mean()
    b = b - b.mean()
    denom = float(np.sqrt((a * a).sum() * (b * b).sum()))
    if denom <= 1e-12:
        return 0.0, overlap_fraction
    return float((a * b).sum() / denom), overlap_fraction


def evaluate_alignment(
    he_image: LoadedImage,
    mif_image: LoadedImage,
    matrix_3x3: np.ndarray,
    *,
    max_side: int = 1024,
    method: str = "landmarks_affine",
) -> tuple[RegistrationResult, np.ndarray, np.ndarray]:
    """Evaluerer samsvar mellom mIF og H&E og returnerer (resultat, he_preview, mif_warped)."""
    he_prev, _ = to_grayscale_preview(he_image, max_side=max_side)
    mif_prev, _ = to_grayscale_preview(mif_image, max_side=max_side)

    warped = warp_to_reference(mif_prev, matrix_3x3=matrix_3x3, out_shape_hw=he_prev.shape)
    ncc, overlap = compute_ncc(he_prev, warped)

    result = RegistrationResult(
        matrix_3x3=matrix_3x3,
        ncc_score=ncc,
        overlap_fraction=overlap,
        method=method,
    )
    return result, he_prev, warped


def save_overlay_qc(
    he_prev: np.ndarray,
    mif_warped: np.ndarray,
    out_path: str | Path,
    result: RegistrationResult,
) -> Path:
    """Lagrer et fargeoverlegg (grønn/magenta) for rask visuell kontroll av samsvar."""
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    # Magenta for H&E-struktur, grønn for mIF-signal -> felles struktur blir lys/nøytral
    r = np.clip(he_prev * 255.0, 0, 255).astype(np.uint8)
    g = np.clip(mif_warped * 255.0, 0, 255).astype(np.uint8)
    b = np.clip(he_prev * 255.0, 0, 255).astype(np.uint8)

    rgb = np.stack([r, g, b], axis=-1)
    im = Image.fromarray(rgb, mode="RGB")
    draw = ImageDraw.Draw(im)
    draw.text(
        (12, 12),
        f"method={result.method} | NCC={result.ncc_score:.3f} | overlap={result.overlap_fraction:.2%}",
        fill=(255, 255, 0),
    )
    im.save(target)
    return target


def save_registration_json(result: RegistrationResult, out_path: str | Path) -> Path:
    """Lagrer transformasjonsmatrise og samsvarsmål til JSON."""
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "method": result.method,
        "ncc_score": result.ncc_score,
        "overlap_fraction": result.overlap_fraction,
        "matrix_3x3": result.matrix_3x3.tolist(),
    }
    target.write_text(json.dumps(payload, indent=2))
    return target



