"""Download pinned DailyDialog archives and validate their original contents."""
import argparse
from datetime import datetime
import hashlib
import json
import logging
from pathlib import Path
import sys
from zipfile import ZipFile

from huggingface_hub import HfApi, hf_hub_download

ROOT = Path(__file__).resolve().parents[1]
REPO = "roskoN/dailydialog"
REVISION = "5214b2a66405abf87fd229e5c1007985501ffe3e"
SPLITS = {"train": 11118, "validation": 1000, "test": 1000}


def validate_archive(path, split):
    """Check CRC, expected members, UTF-8 readability and line counts."""
    with ZipFile(path) as archive:
        bad = archive.testzip()
        if bad:
            raise ValueError(f"CRC failed: {bad}")
        members = archive.namelist()
        required = {
            "dialogues": f"dialogues_{split}.txt",
            "acts": f"dialogues_act_{split}.txt",
            "emotions": f"dialogues_emotion_{split}.txt",
        }
        checked = {}
        for role, basename in required.items():
            matches = [n for n in members if Path(n).name == basename and not n.startswith("__MACOSX/")]
            if len(matches) != 1:
                raise ValueError(f"Expected exactly one {basename}; found {matches}")
            content = archive.read(matches[0]).decode("utf-8")
            lines = content.splitlines()
            if len(lines) != SPLITS[split] or any(not line.strip() for line in lines):
                raise ValueError(f"Unexpected/empty lines in {matches[0]}: {len(lines)}")
            if role == "dialogues" and any("__eou__" not in line for line in lines):
                raise ValueError("Missing utterance delimiter")
            checked[role] = {"member": matches[0], "lines": len(lines), "utf8_readable": True}
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        return {"filename": path.name, "bytes": path.stat().st_size,
                "sha256": digest,
                "crc_valid": True, "members": members, "checked_files": checked}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", default=REVISION, help="HF revision; defaults to the verified commit")
    parser.add_argument("--verify-only", action="store_true", help="Verify local archives without network")
    args = parser.parse_args()
    raw, reports = ROOT / "data/raw", ROOT / "reports"
    raw.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout),
                                  logging.FileHandler(reports / "download.log", encoding="utf-8")])
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpx2").setLevel(logging.WARNING)
    try:
        if args.verify_only:
            report = json.loads((reports / "dataset_source.json").read_text(encoding="utf-8"))
            revision = report["revision"]
        else:
            revision = HfApi().repo_info(REPO, repo_type="dataset", revision=args.revision).sha
            report = {"dataset": "DailyDialog", "repository": REPO, "revision": revision,
                      "source_url": f"https://huggingface.co/datasets/{REPO}/tree/{revision}",
                      "paper": "https://aclanthology.org/I17-1099/",
                      "license": "CC-BY-NC-SA-4.0", "license_url": "https://creativecommons.org/licenses/by-nc-sa/4.0/",
                      "license_evidence": f"https://huggingface.co/datasets/{REPO}/blob/{revision}/README.md",
                      "access_date": datetime.now().astimezone().isoformat(), "files": []}
            for name in ("README.md", "dailydialog.py"):
                cached = hf_hub_download(REPO, name, repo_type="dataset", revision=revision,
                                         local_dir=raw, token=False)
                (reports / ("source_README.md" if name == "README.md" else "source_loader.py.txt")).write_bytes(Path(cached).read_bytes())
        results = []
        for split in SPLITS:
            filename = f"{split}.zip"
            if not args.verify_only:
                logging.info("Downloading %s @ %s", filename, revision)
                hf_hub_download(REPO, filename, repo_type="dataset", revision=revision, local_dir=raw, token=False)
            result = validate_archive(raw / filename, split)
            if args.verify_only:
                previous = next(f for f in report["files"] if f["filename"] == filename)
                if result["sha256"] != previous["sha256"]:
                    raise ValueError(f"SHA-256 changed: {filename}")
            results.append(result)
            logging.info("Verified %s: %s", filename, result["checked_files"])
        report["files"] = results
        report["last_verified_at"] = datetime.now().astimezone().isoformat()
        temporary = reports / "dataset_source.json.tmp"
        temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        temporary.replace(reports / "dataset_source.json")
        logging.info("All files downloaded and verified!")
        return 0
    except Exception:
        logging.exception("Dataset preparation failed")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
