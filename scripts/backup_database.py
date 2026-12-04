import argparse
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import BASE_DIR, DATABASE_PATH


def create_backup(db_path: Path, output_dir: Path) -> Path:
    """Create a timestamped zip archive of the ChromaDB persistent directory."""
    if not db_path.exists():
        raise FileNotFoundError(f"Database directory not found: {db_path}")

    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    archive_base = output_dir / f"chroma_backup_{timestamp}"
    archive_path = shutil.make_archive(str(archive_base), "zip", root_dir=str(db_path))
    return Path(archive_path)


def restore_backup(archive_path: Path, target_dir: Path) -> Path:
    """Extract a ChromaDB backup archive into target_dir."""
    if not archive_path.exists():
        raise FileNotFoundError(f"Backup archive not found: {archive_path}")

    target_dir.mkdir(parents=True, exist_ok=True)
    shutil.unpack_archive(str(archive_path), str(target_dir), "zip")
    return target_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Backup or restore ChromaDB persistent storage.")
    parser.add_argument("--db-path", type=Path, default=Path(DATABASE_PATH))
    parser.add_argument("--output-dir", type=Path, default=BASE_DIR / "backups")
    parser.add_argument("--restore", type=Path, default=None, help="Path to backup zip to restore.")
    args = parser.parse_args()

    if args.restore is not None:
        restored = restore_backup(args.restore, args.db_path)
        print(f"Restored database to: {restored}")
    else:
        archive = create_backup(args.db_path, args.output_dir)
        print(f"Created database backup: {archive}")


if __name__ == "__main__":
    main()
