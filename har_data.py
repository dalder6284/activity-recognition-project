"""Load the official UCI HAR archive and reuse the team's validation folds."""

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA_URL = (
    "https://archive.ics.uci.edu/static/public/240/"
    "human+activity+recognition+using+smartphones.zip"
)
DATA_PATH = ROOT / "data" / "uci-har.zip"
FOLDS_PATH = ROOT / "validation_folds.csv"


@dataclass(frozen=True)
class HARSplit:
    """Aligned feature rows, activity IDs, and participant IDs."""

    X: pd.DataFrame
    y: pd.Series
    subjects: pd.Series
    activity_names: dict[int, str]


def download_dataset(path: Path = DATA_PATH) -> Path:
    """Save UCI's ZIP locally. Reuse it on subsequent runs."""
    if path.is_file():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
        temporary_path = Path(temporary.name)
        try:
            with urlopen(DATA_URL, timeout=60) as response:
                copyfileobj(response, temporary)
            temporary.close()
            with ZipFile(temporary_path) as archive:
                archive.getinfo("UCI HAR Dataset.zip")
            temporary_path.replace(path)
        finally:
            temporary_path.unlink(missing_ok=True)
    return path


def load_split(split: str = "train", path: Path = DATA_PATH) -> HARSplit:
    """Read only the requested official split, without fitting any transforms."""
    expected_rows = {"train": 7352, "test": 2947}
    if split not in expected_rows:
        raise ValueError("split must be 'train' or 'test'")
    if not path.is_file():
        raise FileNotFoundError(
            f"UCI archive not found at {path}. Run python -m har_data from the repo."
        )

    with ZipFile(path) as outer:
        inner = outer.read("UCI HAR Dataset.zip")

    with ZipFile(BytesIO(inner)) as archive:
        def read_table(name: str) -> pd.DataFrame:
            with archive.open(f"UCI HAR Dataset/{name}") as source:
                return pd.read_csv(source, sep=r"\s+", header=None)

        features = read_table("features.txt")
        # UCI repeats some feature names. The original index makes every column unique.
        feature_names = [
            f"{index:03d} {name}" for index, name in features.itertuples(index=False, name=None)
        ]
        activities = read_table("activity_labels.txt")
        activity_names = dict(activities.itertuples(index=False, name=None))
        X = read_table(f"{split}/X_{split}.txt")
        y = read_table(f"{split}/y_{split}.txt").iloc[:, 0].rename("activity_id")
        subjects = read_table(f"{split}/subject_{split}.txt").iloc[:, 0].rename("subject_id")

    if X.shape != (expected_rows[split], 561) or X.shape[1] != len(feature_names):
        raise ValueError(f"Unexpected UCI {split} feature shape: {X.shape}")
    if len(X) != len(y) or len(X) != len(subjects):
        raise ValueError(f"Features, labels and participant IDs differ in length in {split}")
    if y.isna().any() or subjects.isna().any() or set(y) != set(activity_names):
        raise ValueError(f"Missing participant IDs or unexpected activity IDs in {split}")

    X.columns = feature_names
    return HARSplit(X, y, subjects, activity_names)


def validation_splits(train: HARSplit) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return positional (fit, validation) row indices for the five fixed folds."""
    assignments = pd.read_csv(FOLDS_PATH).set_index("subject_id", verify_integrity=True)
    if set(train.subjects) != set(assignments.index) or set(assignments["fold"]) != set(range(1, 6)):
        raise ValueError("Validation folds require exactly the official training participants")
    row_folds = train.subjects.map(assignments["fold"]).to_numpy()
    return [
        (np.flatnonzero(row_folds != fold), np.flatnonzero(row_folds == fold))
        for fold in range(1, 6)
    ]


if __name__ == "__main__":
    print(download_dataset())
