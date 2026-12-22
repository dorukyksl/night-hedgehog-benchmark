"""Fixed choices of the benchmark. Everything random derives from SEED."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("NHB_DATA", ROOT / "data"))
RESULTS = ROOT / "results"
SEED = 20261222

GCS = "https://storage.googleapis.com/public-datasets-lila/"
NZ_META = GCS + "nz-trailcams/trail_camera_images_of_new_zealand_animals_1.00.json.zip"
WCT_META = GCS + "wellingtoncameratraps/wellington_camera_traps.json.zip"
NZ_IMAGES = GCS + "nz-trailcams/"
WCT_IMAGES = GCS + "wellington-unzipped/images/"
MD_BASE = "https://lila.science/public/lila-md-results/"
MD_NZ = MD_BASE + "nz-trailcams_mdv5a.0.0_results.zip"
MD_WCT = MD_BASE + "wellington-camera-traps_images_mdv5a.0.0_results.json.zip"

HELD_OUT_PROJECT = "EFH"
# NZ "WLG" is a cleaned copy of Wellington Camera Traps, so it is never used.
DROPPED_PROJECTS = ("WLG",)
# Projects with hedgehogs at named camera sites.
NZ_PROJECTS = ("TGH", "EFD", "EFH", "LR1", "LR2", "EBR", "HLO", "LC2")

POSITIVE = "hedgehog"
NEGATIVES = ("empty", "cat", "rabbit", "rat", "possum")
LABEL_MAP = {
    "hedgehog": "hedgehog", "empty": "empty", "cat": "cat", "possum": "possum",
    "rabbit": "rabbit", "hare": "rabbit",
    "rat": "rat", "ship rat": "rat", "norway rat": "rat",
}
# What counts as an idle stop depends on what the robot is meant to stop for.
# "hedgehog": half empty frames, half other animals. "animal": empty frames only.
NEGATIVE_WEIGHTS = {"empty": 0.5, "cat": 0.125, "rabbit": 0.125, "rat": 0.125, "possum": 0.125}
POLICIES = {"hedgehog": NEGATIVE_WEIGHTS, "animal": {"empty": 1.0}}

CAPS_MORE_EMPTY = {"train": 5, "val": 14, "test": 8, "heldout": 0}
EVENT_GAP_MIN = 10          # frames closer than this are one event
# Events per site: (hedgehog, each other animal, empty). Training gets fewer to
# keep the download small; the test side sets the width of the intervals.
CAPS = {"train": (9, 3, 6), "val": (11, 4, 8), "test": (16, 5, 10), "heldout": (14, 4, 0)}
SPLIT = {"train": 0.55, "val": 0.18, "test": 0.27}
BYTE_BUDGET = int(5.0e9)

CROP_TOP, CROP_BOTTOM = 0.05, 0.10   # camera info bars
STORE_W, STORE_H = 640, 400
IDLE_TARGETS = (0.01, 0.05, 0.10)
PRIMARY_IDLE = 0.05
