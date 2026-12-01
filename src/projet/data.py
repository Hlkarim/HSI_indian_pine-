import re
from dataclasses import dataclass
from pathlib import Path

import kagglehub
import numpy as np
import tifffile

DATASET = "ankitgaidhar/indian-pines-hyperspectral-dataset"


@dataclass
class Site3:
    cube: np.ndarray  # (lignes, colonnes, bandes), radiance
    gt: np.ndarray  # (lignes, colonnes), 0 = background, 1..16 = classes
    wavelength_nm: np.ndarray  # (bandes,)
    class_names: dict  # label -> nom
    class_colors: dict  # label -> (r, g, b) dans [0, 1]


def load_site3() -> Site3:
    base = Path(kagglehub.dataset_download(DATASET)) / "10_4231_R7RX991C"
    cube_path = base / "bundle/aviris_hyperspectral_data/19920612_AVIRIS_IndianPine_Site3.tif"
    gt_path = (
        base
        / "documentation/Site3_Project_and_Ground_Reference_Files/Site3_Project_and_Ground_Reference_Files"
        / "19920612_AVIRIS_IndianPine_Site3_gr.tif"
    )
    clr_path = gt_path.with_suffix(".clr")
    cal_path = base / "documentation/Calibration_Information_for_220_Channel_Data_Band_Set.txt"

    raw = tifffile.imread(cube_path)
    cube = (np.transpose(raw, (1, 2, 0)).astype(np.float32) - 1000.0) / 500.0
    gt = tifffile.imread(gt_path).astype(np.int64)
    assert cube.shape[:2] == gt.shape

    class_names, class_colors = {}, {}
    clr_text = clr_path.read_text(encoding="utf-8", errors="ignore")
    for label, r, g, b, name in re.findall(r"(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+n:([^~\r\n]+)", clr_text):
        class_names[int(label)] = name.strip()
        class_colors[int(label)] = (int(r) / 255, int(g) / 255, int(b) / 255)

    wl_by_channel = {}
    for line in cal_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        m = re.match(r"^\s*(\d+)\s+(\d+)\s+([\d.]+)\s+([\d.]+)", line)
        if m:
            wl_by_channel[int(m.group(2))] = float(m.group(3))
    wavelength_nm = np.array([wl_by_channel[i] for i in range(1, cube.shape[2] + 1)])

    return Site3(cube, gt, wavelength_nm, class_names, class_colors)
