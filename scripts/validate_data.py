"""Verify original archives, materialize samples and produce the audit report."""
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import SPLITS, load_dataset, write_processed
from src.data.audit import write_audit

ROOT = Path(__file__).resolve().parents[1]


def main():
    dataset = load_dataset(ROOT / "data/raw", ROOT / "reports/dataset_source.json")
    output = ROOT / "data/processed"
    write_processed(dataset, output)
    for split in SPLITS:
        restored = [json.loads(line) for line in (output / f"{split}.jsonl").read_text(encoding="utf-8").splitlines()]
        if restored != dataset[split]:
            raise ValueError(f"{split}: processed roundtrip mismatch")
    result = write_audit(dataset, ROOT / "reports/data")
    print(json.dumps({s: {k: v for k,v in d.items() if k in ('dialogues','utterances','anomalies')} for s,d in result['splits'].items()}, indent=2))
    print("Data validation and processed roundtrip passed.")


if __name__ == "__main__":
    main()
