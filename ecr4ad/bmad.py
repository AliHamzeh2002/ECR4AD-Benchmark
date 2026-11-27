import os
from pathlib import Path, PurePosixPath
import shutil
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from filelock import FileLock
from PIL import Image
from torch.utils.data import Dataset

FILE_ID = "1pXbfOgESrGhqZHaf2LGriH6TEG17uDDN"
ARCHIVE_NAME = "Histopathology_AD.zip"
DATASET_FOLDER = "camelyon16_256"
FOLDERS = {
    "train": (("train/good", 0),),
    "validation": (("valid/good/img", 0), ("valid/Ungood/img", 1)),
    "test": (("test/good/img", 0), ("test/Ungood/img", 1)),
}
ARCHIVE_FOLDERS = {path for folders in FOLDERS.values() for path, _ in folders}


def find_bmad(root):
    for candidate in (root, root / DATASET_FOLDER, root / "Histopathology_AD" / DATASET_FOLDER):
        if all((candidate / path).is_dir() for path, _ in FOLDERS["train"] + FOLDERS["validation"]):
            return candidate
    return None


def unpack_archive(archive_path, destination):
    counts = dict.fromkeys(ARCHIVE_FOLDERS, 0)
    with ZipFile(archive_path) as archive:
        for entry in archive.infolist():
            name = PurePosixPath(entry.filename)
            if entry.is_dir() or name.is_absolute() or ".." in name.parts or "\\" in entry.filename:
                continue
            if DATASET_FOLDER not in name.parts or name.suffix.lower() != ".png" or name.name.startswith("."):
                continue
            relative = name.parts[name.parts.index(DATASET_FOLDER) + 1:]
            folder = "/".join(relative[:-1])
            if folder not in counts or any(character in name.name for character in '<>:"|?*'):
                continue
            output = destination / folder / relative[-1]
            output.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(entry) as source, output.open("xb") as target:
                shutil.copyfileobj(source, target)
            counts[folder] += 1
    missing = [folder for folder, count in counts.items() if count == 0]
    if missing:
        raise ValueError(f"BMAD archive has no PNG tiles for: {', '.join(sorted(missing))}")


def prepare_bmad(source_root, download_if_missing=False):
    source_root = Path(source_root).expanduser().resolve()
    root = source_root.parent if source_root.suffix.lower() == ".zip" else source_root
    existing = find_bmad(root)
    if existing is not None:
        return existing
    destination = root if root.name == DATASET_FOLDER else root / DATASET_FOLDER
    archives = [root / ARCHIVE_NAME, root.parent / ARCHIVE_NAME]
    if source_root.suffix.lower() == ".zip":
        archives.insert(0, source_root)
    mounted_archive = os.environ.get("BMAD_ARCHIVE_PATH")
    if mounted_archive:
        archives.insert(0, Path(mounted_archive).expanduser().resolve())
    if not download_if_missing and not any(path.is_file() for path in archives):
        raise FileNotFoundError(f"BMAD was not found at {source_root}. Set the extracted root or enable the download fallback.")

    destination.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(destination) + ".prepare.lock", timeout=3600):
        existing = find_bmad(root)
        if existing is not None:
            return existing
        if destination.exists():
            raise FileExistsError(f"Incomplete BMAD folder at {destination}. Choose a fresh data root.")
        archive_path = next((path for path in archives if path.is_file()), None)
        with TemporaryDirectory(dir=destination.parent, prefix="bmad-") as temporary:
            temporary = Path(temporary)
            if archive_path is None:
                if not download_if_missing:
                    raise FileNotFoundError(f"No BMAD archive found near {source_root}.")
                import gdown

                archive_path = temporary / ARCHIVE_NAME
                url = os.environ.get("BMAD_DOWNLOAD_URL")
                source = {"url": url} if url else {"id": FILE_ID}
                try:
                    result = gdown.download(output=str(archive_path), quiet=False, **source)
                except Exception as error:
                    raise RuntimeError("BMAD download failed. Enable internet or mount the official archive.") from error
                if result is None:
                    raise RuntimeError("BMAD download did not complete. Mount the official archive and try again.")
            extracted = temporary / DATASET_FOLDER
            unpack_archive(archive_path, extracted)
            extracted.replace(destination)
    return destination


class BmadTiles(Dataset):
    def __init__(self, root, split, transform):
        self.root = root
        self.transform = transform
        self.ids = []
        self.labels = []
        self.groups = None
        for folder, label in FOLDERS[split]:
            directory = root / folder
            if not directory.is_dir():
                raise FileNotFoundError(f"Missing BMAD {split} directory: {directory}")
            paths = sorted(
                path for path in directory.iterdir()
                if path.is_file() and path.suffix.lower() == ".png" and not path.name.startswith(".")
            )
            if not paths:
                raise ValueError(f"No BMAD tiles in {directory}.")
            self.ids.extend(path.relative_to(root).as_posix() for path in paths)
            self.labels.extend([label] * len(paths))

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        with Image.open(self.root / self.ids[index]) as image:
            pixels = self.transform(image.convert("RGB"))
        return pixels, self.labels[index], index

