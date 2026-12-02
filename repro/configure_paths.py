"""Point the checked-out experiment files at the user's Linux workspace."""
import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vggt-root", default="/root/vggt")
    parser.add_argument("--dataset-root", default="/root/datasets")
    parser.add_argument("--vggt-python", default="/root/miniconda3/envs/vggt/bin/python")
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    root = args.project_root.resolve()
    old_project = "/root/mvgen_thesis" if (root / "repro/mvgen-commit.txt").exists() else "/root/genvggt360"
    stamp = root / ".repro_paths"
    if stamp.exists():
        parser.error("This checkout already has local paths. Use a clean checkout to change roots.")
    replacements = {
        "/root/miniconda3/envs/vggt/bin/python": args.vggt_python,
        old_project: str(root),
        "/root/datasets": args.dataset_root,
        "/root/vggt": args.vggt_root,
    }
    if any(not value.startswith("/") or any(c.isspace() for c in value) for value in replacements.values()):
        parser.error("Use absolute Linux paths without whitespace.")
    groups = ("bridge", "candidates", "config", "src", "scripts", "configs", "legacy", "vendor")
    paths = list(root.glob("run_*.sh"))
    for group in groups:
        paths.extend((root / group).rglob("*"))
    for path in paths:
        if not path.is_file() or path.suffix not in {".py", ".sh", ".json", ".yaml", ".yml"}:
            continue
        if any(p in {".git", "MVGenMaster", "uco3d"} for p in path.relative_to(root).parts):
            continue
        before = path.read_text(encoding="utf-8")
        after = before
        for source, dest in replacements.items():
            after = after.replace(source, dest)
        if after != before:
            path.write_text(after, encoding="utf-8")
    stamp.write_text("\n".join(f"{a} -> {b}" for a, b in replacements.items()) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
