
from __future__ import annotations
import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal
import sys

import numpy as np
import tifffile
from PIL import Image

Image.MAX_IMAGE_PIXELS = None

EdgeMode = Literal["pad", "keep", "drop"]
TIFF_EXT = {".tif", ".tiff"}
CZI_EXT = {".czi"}


@dataclass(frozen=True)
class LoadedImage:
    """Standardisert bildeobjekt med romlige dimensjoner først: (H, W) eller (H, W, C)."""

    array: np.ndarray
    source_name: str
    modality_hint: str
    axes: str
    pixel_size_um: tuple[float, float] | None = None
    channel_names: list[str] | None = None

    @property
    def height(self) -> int:
        return int(self.array.shape[0])

    @property
    def width(self) -> int:
        return int(self.array.shape[1])


@dataclass(frozen=True)
class TileConfig:
    tile_size: int = 1024
    stride: int | None = None
    edge: EdgeMode = "pad"
    pad_value: int | None = None

    @property
    def effective_stride(self) -> int:
        return self.tile_size if self.stride is None else self.stride


def grid_boxes(
    width: int,
    height: int,
    tile_size: int = 1024,
    stride: int | None = None,
    edge: EdgeMode = "pad",
) -> list[tuple[int, int, int, int]]:
    """Lager (x0, y0, x1, y1)-bokser i samme koordinater som PIL crop."""
    if tile_size <= 0:
        raise ValueError("tile_size må være større enn 0.")
    if stride is not None and stride <= 0:
        raise ValueError("stride må være større enn 0.")
    if edge not in {"pad", "keep", "drop"}:
        raise ValueError("edge må være 'pad', 'keep' eller 'drop'.")

    eff_stride = tile_size if stride is None else stride

    def starts(length: int) -> range:
        if edge == "drop":
            return range(0, max(0, length - tile_size + 1), eff_stride)
        return range(0, length, eff_stride)

    return [
        (x, y, min(x + tile_size, width), min(y + tile_size, height))
        for y in starts(height)
        for x in starts(width)
    ]


def _normalize_to_hwc(arr: np.ndarray, axes: str | None = None) -> np.ndarray:
    """Sikrer at arrayet har form (H, W) eller (H, W, C)."""
    arr = np.squeeze(arr)
    if arr.ndim == 2:
        return arr
    if arr.ndim > 3:
        raise ValueError(f"Forventer 2D eller 3D bilde etter utvalg, fikk form {arr.shape}.")

    # Hvis vi kjenner akse-rekkefølgen, flytt C til sist
    if axes and len(axes) == arr.ndim and "Y" in axes and "X" in axes:
        target_order = [ax for ax in axes if ax not in ("Y", "X", "C")] + ["Y", "X"]
        if "C" in axes:
            target_order.append("C")
        perm = [axes.index(ax) for ax in target_order]
        arr = np.squeeze(np.transpose(arr, perm))
        return arr

    # Heuristikk for typiske (C, H, W)-filer der første akse er kanalantall
    if arr.ndim == 3 and arr.shape[0] <= 128 and arr.shape[2] > 128:
        arr = np.moveaxis(arr, 0, -1)
    return arr


def load_image(
    img_path: str | Path,
    scene: int = 0,
    z_index: int = 0,
    t_index: int = 0,
) -> LoadedImage:
    """Laster PNG, TIFF eller CZI til en konsistent (H, W) eller (H, W, C)-array."""
    path = Path(img_path)
    if not path.exists():
        raise FileNotFoundError(f"Fant ikke bildefil: {path}")

    ext = path.suffix.lower()

    if ext in CZI_EXT:
        try:
            from bioio import BioImage
        except ImportError as exc:
            raise ImportError(
                "For å lese .czi-filer, installer 'bioio' og 'bioio-czi' "
                "(f.eks. `pip install bioio bioio-czi`)."
            ) from exc

        bio = BioImage(str(path))
        dims = bio.dims
        indexers: dict[str, int] = {}
        if "S" in dims.order:
            indexers["S"] = scene
        if "T" in dims.order:
            indexers["T"] = t_index
        if "Z" in dims.order:
            indexers["Z"] = z_index

        raw = bio.get_image_data(**indexers) if indexers else bio.data
        active_axes = "".join(ax for ax in dims.order if ax not in indexers)
        arr = _normalize_to_hwc(np.asarray(raw), axes=active_axes)

        px_y = dims.Y
        px_x = dims.X
        scale = bio.physical_pixel_sizes
        pixel_size_um = None
        if scale.Y is not None and scale.X is not None:
            pixel_size_um = (float(scale.Y), float(scale.X))

        channel_names = list(bio.channel_names) if bio.channel_names else None
        return LoadedImage(
            array=arr,
            source_name=path.name,
            modality_hint="czi",
            axes=active_axes,
            pixel_size_um=pixel_size_um,
            channel_names=channel_names,
        )

    if ext in TIFF_EXT:
        arr = _normalize_to_hwc(tifffile.imread(str(path)))
        return LoadedImage(
            array=arr,
            source_name=path.name,
            modality_hint="tiff",
            axes="HWC" if arr.ndim == 3 else "HW",
        )

    im = Image.open(path).convert("RGB")
    arr = np.asarray(im)
    return LoadedImage(
        array=arr,
        source_name=path.name,
        modality_hint="he_rgb",
        axes="HWC",
    )


def save_tiles(
    image: LoadedImage,
    out_dir: str | Path,
    config: TileConfig,
) -> list[dict]:
    """Deler et LoadedImage i tiles og lagrer tiles + tiles.csv + tile_meta.json."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    boxes = grid_boxes(
        width=image.width,
        height=image.height,
        tile_size=config.tile_size,
        stride=config.stride,
        edge=config.edge,
    )
    if not boxes:
        raise ValueError(
            f"Ingen tiles: bildet ({image.width}x{image.height}) er mindre enn "
            f"{config.tile_size} px og edge='{config.edge}'."
        )

    pad_value = config.pad_value
    if pad_value is None:
        pad_value = 255 if image.modality_hint == "he_rgb" else 0

    save_as_rgb_png = image.modality_hint == "he_rgb" and image.array.ndim == 3 and image.array.shape[2] == 3
    ext = ".png" if save_as_rgb_png else ".tif"
    stem = Path(image.source_name).stem

    records: list[dict] = []
    for x0, y0, x1, y1 in boxes:
        tile = image.array[y0:y1, x0:x1]
        h, w = tile.shape[:2]

        if config.edge == "pad" and (h < config.tile_size or w < config.tile_size):
            padded = np.full(
                (config.tile_size, config.tile_size) + tile.shape[2:],
                pad_value,
                dtype=tile.dtype,
            )
            padded[:h, :w] = tile
            tile = padded

        filename = f"{stem}_x{x0}_y{y0}{ext}"
        target = out_path / filename
        if save_as_rgb_png:
            Image.fromarray(tile).save(target)
        else:
            tifffile.imwrite(str(target), tile)

        records.append(
            {
                "source_file": image.source_name,
                "file": filename,
                "x0": x0,
                "y0": y0,
                "w": w,
                "h": h,
            }
        )

    csv_path = out_path / "tiles.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["source_file", "file", "x0", "y0", "w", "h"]
        )
        writer.writeheader()
        writer.writerows(records)

    meta_path = out_path / "tile_meta.json"
    meta = {
        "source_file": image.source_name,
        "modality_hint": image.modality_hint,
        "original_shape": list(image.array.shape),
        "pixel_size_um": image.pixel_size_um,
        "channel_names": image.channel_names,
        "config": asdict(config) | {"effective_stride": config.effective_stride, "pad_value": pad_value},
    }
    meta_path.write_text(json.dumps(meta, indent=2))

    return records


def tile_image(
    img_path: str | Path,
    out_dir: str | Path,
    tile_size: int = 1024,
    stride: int | None = None,
    edge: EdgeMode = "pad",
    pad_value: int | None = None,
    scene: int = 0,
    z_index: int = 0,
    t_index: int = 0,
) -> list[dict]:
    """Hovedfunksjon som laster et bilde (PNG, TIF eller CZI) og lagrer tiles."""
    config = TileConfig(
        tile_size=tile_size,
        stride=stride,
        edge=edge,
        pad_value=pad_value,
    )
    loaded = load_image(img_path, scene=scene, z_index=z_index, t_index=t_index)
    records = save_tiles(loaded, out_dir=out_dir, config=config)
    print(
        f"{loaded.source_name}: {loaded.width}x{loaded.height} px -> "
        f"{len(records)} tiles ({config.edge}) lagret i {out_dir}"
    )
    return records



def compute_scale_from_dimensions(
    he_width: int,
    mif_width: int,
    he_height: int | None = None,
    mif_height: int | None = None,
) -> float:
    """Beregner skaleringsfaktor ut fra total bredde (og eventuelt høyde) i piksler.

    Returnerer (mif_width / he_width), eventuelt gjennomsnittet av bredde- og høydeforhold
    dersom begge høyder er oppgitt.
    """
    if he_width <= 0 or mif_width <= 0:
        raise ValueError("Bredden for både H&E og mIF må være større enn 0.")

    width_ratio = mif_width / he_width

    if he_height is not None and mif_height is not None:
        if he_height <= 0 or mif_height <= 0:
            raise ValueError("Høyden for både H&E og mIF må være større enn 0.")
        height_ratio = mif_height / he_height
        return float((width_ratio + height_ratio) / 2.0)

    return float(width_ratio)


def compute_mif_tile_size_from_dimensions(
    he_tile_size: int,
    he_width: int,
    mif_width: int,
    he_height: int | None = None,
    mif_height: int | None = None,
    *,
    round_to_multiple: int = 1,
) -> int:
    """Beregner hvor stor tile mIF bør ha basert på total bildebredde/-høyde."""
    if he_tile_size <= 0:
        raise ValueError("he_tile_size må være større enn 0.")
    if round_to_multiple <= 0:
        raise ValueError("round_to_multiple må være større enn 0.")

    scale = compute_scale_from_dimensions(
        he_width=he_width,
        mif_width=mif_width,
        he_height=he_height,
        mif_height=mif_height,
    )
    raw_size = he_tile_size * scale
    snapped = int(round(raw_size / round_to_multiple)) * round_to_multiple
    return max(round_to_multiple, snapped)


def save_side_by_side_matches(
    he_tiles_dir: str | Path,
    mif_tiles_dir: str | Path,
    out_dir: str | Path = "images/tiles/matching",
    *,
    scale_x: float | None = None,
    scale_y: float | None = None,
    mif_channel: int = 0,
    gap_px: int = 8,
) -> list[Path]:
    """Lagrer H&E- og tilhørende mIF-tile side om side i `out_dir`."""
    he_dir = Path(he_tiles_dir)
    mif_dir = Path(mif_tiles_dir)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    he_records, he_meta = _load_records_and_meta(he_dir)
    mif_records, mif_meta = _load_records_and_meta(mif_dir)
    if not he_records or not mif_records:
        return []

    if scale_x is None or scale_y is None:
        he_shape = he_meta.get("original_shape")
        mif_shape = mif_meta.get("original_shape")
        if he_shape and mif_shape and len(he_shape) >= 2 and len(mif_shape) >= 2:
            sx = float(scale_x) if scale_x is not None else int(mif_shape[1]) / int(he_shape[1])
            sy = float(scale_y) if scale_y is not None else int(mif_shape[0]) / int(he_shape[0])
        else:
            he_ts = float(he_meta.get("config", {}).get("tile_size", 1024))
            mif_ts = float(mif_meta.get("config", {}).get("tile_size", he_ts))
            sx = float(scale_x) if scale_x is not None else mif_ts / he_ts
            sy = float(scale_y) if scale_y is not None else mif_ts / he_ts
    else:
        sx, sy = float(scale_x), float(scale_y)

    saved_paths: list[Path] = []

    for he_rec in he_records:
        exp_x = he_rec["x0"] * sx
        exp_y = he_rec["y0"] * sy

        best_mif = min(
            mif_records,
            key=lambda r: (r["x0"] - exp_x) ** 2 + (r["y0"] - exp_y) ** 2,
        )

        he_arr = load_image(he_dir / he_rec["file"]).array
        mif_arr = load_image(mif_dir / best_mif["file"]).array

        # Gjør H&E om til uint8 RGB
        if he_arr.ndim == 2:
            he_rgb = np.stack([he_arr] * 3, axis=-1)
        elif he_arr.shape[2] == 1:
            he_rgb = np.repeat(he_arr, 3, axis=-1)
        else:
            he_rgb = he_arr[..., :3]
        he_img = Image.fromarray(he_rgb.astype(np.uint8))

        # Gjør valgt mIF-kanal om til uint8 RGB og match størrelsen til H&E-tilen
        if mif_arr.ndim == 3:
            ch = min(max(0, mif_channel), mif_arr.shape[2] - 1)
            mif_ch = mif_arr[..., ch].astype(np.float32)
        else:
            mif_ch = mif_arr.astype(np.float32)

        lo, hi = np.percentile(mif_ch, (1.0, 99.0))
        if hi > lo:
            mif_u8 = np.clip((mif_ch - lo) / (hi - lo) * 255.0, 0, 255).astype(np.uint8)
        else:
            mif_u8 = np.zeros_like(mif_ch, dtype=np.uint8)

        mif_img = Image.fromarray(mif_u8).convert("RGB").resize(
            he_img.size, resample=Image.Resampling.BILINEAR
        )

        # Kombiner side om side
        combo_w = he_img.width + gap_px + mif_img.width
        combo_h = max(he_img.height, mif_img.height)
        combo = Image.new("RGB", (combo_w, combo_h), color=(30, 30, 30))
        combo.paste(he_img, (0, 0))
        combo.paste(mif_img, (he_img.width + gap_px, 0))

        out_name = f"x{he_rec['x0']}_y{he_rec['y0']}_vs_mif_x{best_mif['x0']}_y{best_mif['y0']}.png"
        out_file = out_path / out_name
        combo.save(out_file)
        saved_paths.append(out_file)

    return saved_paths



def _load_records_and_meta(tile_dir: str | Path) -> tuple[list[dict], dict]:
    """Leser tiles.csv og tile_meta.json fra en tile-mappe."""
    path = Path(tile_dir)
    csv_path = path / "tiles.csv"
    meta_path = path / "tile_meta.json"
    if not csv_path.exists():
        raise FileNotFoundError(f"Fant ikke tiles.csv i {path}")

    with open(csv_path, newline="") as f:
        records = [
            {
                "source_file": row["source_file"],
                "file": row["file"],
                "x0": int(row["x0"]),
                "y0": int(row["y0"]),
                "w": int(row["w"]),
                "h": int(row["h"]),
            }
            for row in csv.DictReader(f)
        ]

    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    return records, meta


SUPPORTED_EXTENSIONS = (".png", ".tif", ".tiff", ".jpg", ".jpeg", ".czi")
EXTENSION_PRIORITY = [".czi", ".tiff", ".tif", ".png", ".jpg", ".jpeg"]


def collect_files(folder: Path, extensions: tuple[str, ...] = SUPPORTED_EXTENSIONS) -> list[Path]:
    """Collects matching files in a folder case-insensitively without duplicates."""
    if not folder.exists():
        return []
    return sorted(
        p for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in extensions
    )


def select_file(name: str, files: list[Path], priority: list[str] = EXTENSION_PRIORITY) -> Path:
    """Reports found files and automatically selects one if multiple exist."""
    count = len(files)
    if count == 0:
        print(f"[Error] Found no supported {name} files in folder. Supported: {', '.join(SUPPORTED_EXTENSIONS)}")
        sys.exit(1)

    if count == 1:
        print(f"[OK] Using {name} file: {files[0].name}")
        return files[0]

    print(f"[Warning] Found {count} {name} files. Selecting one automatically by priority:")
    for f in files:
        print(f"  - {f.name}")

    chosen = min(
        files,
        key=lambda p: priority.index(p.suffix.lower()) if p.suffix.lower() in priority else len(priority),
    )
    print(f"[Info] Auto-selected {name} file: {chosen.name}")
    return chosen


if __name__ == "__main__":

    he_img = load_image("images/input_data/he/HE_PS15.19650-B3_Slide2_20210517.czi")
    mif_img = load_image("images/input_data/mIF/ROI001_035_PS15.19650-B3_CD45-kopi.tif")

    mif_tile_size = compute_mif_tile_size_from_dimensions(
        he_tile_size=1024,
        he_width=he_img.width,
        mif_width=mif_img.width,
        he_height=he_img.height,
        mif_height=mif_img.height,
        round_to_multiple=16,
    )

    print(f"H&E: {he_img.width}x{he_img.height} | mIF: {mif_img.width}x{mif_img.height}")
    print(f"Beregnet mIF tile_size: {mif_tile_size} px")


    # Tiling the h&e image
    # tile_image(
    #     img_path="images/input_data/he/HE_PS15.19650-B3_Slide2_20210517.czi",
    #     out_dir="images/tiles/he",
    #     tile_size=1024,
    #     edge="pad",
    # )

    # # Tiling the mIF image
    # tile_image(
    #     img_path="images/input_data/mIF/ROI001_035_PS15.19650-B3_CD45-kopi.tif",
    #     out_dir="images/tiles/mIF",
    #     tile_size=mif_tile_size,
    #     edge="pad",
    # )

    saved = save_side_by_side_matches(
        he_tiles_dir="images/tiles/he",
        mif_tiles_dir="images/tiles/mIF",
        out_dir="images/tiles/matching",
        mif_channel=0,
    )
    print(f"Lagret {len(saved)} side-om-side-bilder i images/tiles/matching")