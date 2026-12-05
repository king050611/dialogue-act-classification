"""Strict DailyDialog reader; all internal act labels are zero based."""
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

LABEL_NAMES = ("Inform", "Question", "Directive", "Commissive")
RAW_TO_LABEL = {1: 0, 2: 1, 3: 2, 4: 3}
SPLITS = ("train", "validation", "test")
EXPECTED_DIALOGUES = dict(zip(SPLITS, (11118, 1000, 1000)))


def parse_dialogue(text, acts, emotions, split, line_number):
    """只去除分隔符周围空白，不改写句子；异常报告定位到原始行。"""
    location = f"{split}:line {line_number}"
    try:
        if split not in SPLITS or line_number < 1:
            raise ValueError("invalid split or line number")
        parts = text.split("__eou__")
        if len(parts) < 2 or parts[-1].strip():
            raise ValueError("missing final __eou__ delimiter")
        utterances = [part.strip() for part in parts[:-1]]
        labels = [int(value) for value in acts.split()]
        emotion_labels = [int(value) for value in emotions.split()]
        if not (len(utterances) == len(labels) == len(emotion_labels)):
            raise ValueError(f"alignment mismatch: text={len(utterances)}, acts={len(labels)}, emotions={len(emotion_labels)}")
        if not utterances or any(not value for value in utterances):
            raise ValueError("empty utterance")
        if any(value not in RAW_TO_LABEL for value in labels):
            raise ValueError(f"invalid act labels: {labels}")
        if any(value not in range(7) for value in emotion_labels):
            raise ValueError(f"invalid emotion labels: {emotion_labels}")
        return [dict(dialogue_id=f"{split}_{line_number:05d}", utterance_id=i,
                     text=value, label=RAW_TO_LABEL[label], split=split)
                for i, (value, label) in enumerate(zip(utterances, labels), 1)]
    except ValueError as exc:
        raise ValueError(f"{location}: {exc}") from exc


def load_dataset(raw_dir, source_report):
    """Read verified original archives in official split/dialogue/utterance order."""
    raw_dir = Path(raw_dir)
    source = json.loads(Path(source_report).read_text(encoding="utf-8-sig"))
    dataset = {}
    for split in SPLITS:
        filename = f"{split}.zip"
        path = raw_dir / filename
        expected = next(item for item in source["files"] if item["filename"] == filename)
        with path.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != expected["sha256"]:
            raise ValueError(f"{filename}: SHA-256 mismatch")
        with ZipFile(path) as archive:
            bad = archive.testzip()
            if bad:
                raise ValueError(f"{filename}: CRC failure in {bad}")
            columns = []
            for basename in (f"dialogues_{split}.txt", f"dialogues_act_{split}.txt", f"dialogues_emotion_{split}.txt"):
                names = [name for name in archive.namelist() if Path(name).name == basename]
                if len(names) != 1:
                    raise ValueError(f"{filename}: expected one {basename}, got {names}")
                columns.append(archive.read(names[0]).decode("utf-8").splitlines())
        if any(len(column) != EXPECTED_DIALOGUES[split] for column in columns):
            raise ValueError(f"{filename}: unexpected dialogue counts {[len(c) for c in columns]}")
        dataset[split] = [sample for line, values in enumerate(zip(*columns), 1)
                          for sample in parse_dialogue(*values, split, line)]
    return dataset


def write_processed(dataset, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        with (output_dir / f"{split}.jsonl").open("w", encoding="utf-8") as stream:
            for sample in dataset[split]:
                stream.write(json.dumps(sample, ensure_ascii=False) + "\n")
