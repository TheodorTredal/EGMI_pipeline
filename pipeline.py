"""This file connects all the parts of the pipeline together, it determines where the data flows."""

from preprocessing_layer import paths
from preprocessing_layer.single_tissue import run_single_tissue
from preprocessing_layer.utils import collect_files, select_file


def main() -> None:
    paths.ensure_dirs()

    he_files = collect_files(paths.INPUT_HE)
    mif_files = collect_files(paths.INPUT_MIF)

    he_file = select_file("H&E", he_files)

    if not mif_files:
        raise FileNotFoundError(f"Found no mIF files in {paths.INPUT_MIF}")

    print(f"[OK] Found {len(mif_files)} mIF file(s):")
    for f in mif_files:
        print(f"  - {f.name}")

    results = run_single_tissue(
        he_file,
        mif_files,
        he_box=(14000, 17000, 17000, 20000),
        scale=0.2546,
        offset_x=600.0,
        offset_y=0.0,
        preview_marker="DAPI",
        compare_markers=["DAPI", "CD45", "Ecad"],  # None = alle markører på rad; eller f.eks. ["DAPI", "CD45", "ECAD"]
        allow_clip=True,
    )
    print("Done:", results)


if __name__ == "__main__":
    main()