from pathlib import Path

ROOT = Path("images")

# Input
INPUT_DIR = ROOT / "input_data"
INPUT_HE = INPUT_DIR / "he"
INPUT_MIF = INPUT_DIR / "mIF"

# Output
OVERVIEW_DIR = ROOT / "overview"
TMP_DIR = ROOT / "tmp"
TILES_DIR = ROOT / "tiles"
TILES_HE = TILES_DIR / "he"
TILES_MIF = TILES_DIR / "mIF"

ALL_DIRS = [
    INPUT_HE, INPUT_MIF, OVERVIEW_DIR, TMP_DIR, TILES_HE, TILES_MIF,
]


def ensure_dirs() -> None:
    """Oppretter alle mapper i pipelinen."""
    for d in ALL_DIRS:
        d.mkdir(parents=True, exist_ok=True)