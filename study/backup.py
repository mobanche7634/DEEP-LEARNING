"""Create a portable snapshot from the project root using only Python."""

from pathlib import Path
from datetime import datetime
from zipfile import ZipFile, ZIP_STORED
import sys

root = Path(__file__).resolve().parents[1]
required = [
    "AGENTS.md",
    "study/STATE.md",
    "study/PLAN.md",
    "study/LOG.md",
    "model.py",
    "testsingle.py",
    "personal.pth",
    "resnet18-5c106cde.pth",
    "Dataset/test/cat/cat.10000.jpg",
]
if __name__ == "__main__":
    missing = [x for x in required if not (root / x).is_file()]
    if missing:
        sys.exit(f"Missing files: {missing}")
    files = {root / x for x in required} | set(root.glob("*.py"))
    files.update(root / x for x in ["note", ".gitignore"] if (root / x).is_file())
    for folder in ["study", "Dataset", "projects", "exercises", "reports"]:
        for f in (root / folder).rglob("*"):
            parts = f.relative_to(root).parts
            if any(
                p.startswith(".") or p in ["__pycache__", "venv", "wheels"]
                for p in parts
            ):
                continue
            if f.is_file() and f.suffix.lower() not in [".pem", ".key", ".p12", ".pyc"]:
                files.add(f)
    out = root / "backups"
    out.mkdir(exist_ok=True)
    target = out / datetime.now().strftime("learning-%Y%m%d-%H%M%S-%f.zip")
    tmp = target.with_suffix(".partial")
    with ZipFile(tmp, "x", compression=ZIP_STORED) as z:
        for f in sorted(files):
            if f.is_symlink() or f.resolve() != f:
                raise ValueError(f"Check symlink: {f}")
            z.write(f, "DEEP-LEARNING/" + f.relative_to(root).as_posix())
    with ZipFile(tmp) as z:
        bad = z.testzip()
        if bad or len(z.namelist()) != len(files):
            raise ValueError(f"Archive check failed: {bad}")
    tmp.rename(target)
    print(target, len(files), "files verified")
