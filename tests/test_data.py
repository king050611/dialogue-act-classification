import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from src.data import LABEL_NAMES, RAW_TO_LABEL, SPLITS, load_dataset, parse_dialogue, write_processed
from src.data.audit import summarize


class DataTests(unittest.TestCase):
    def parse(self, text="Hello . __eou__ Yes ! __eou__", acts="1 4", emotions="0 0", split="train", line=1):
        return parse_dialogue(text, acts, emotions, split, line)

    def test_mapping(self):
        self.assertEqual(RAW_TO_LABEL, {1:0,2:1,3:2,4:3})
        self.assertEqual(LABEL_NAMES, ("Inform","Question","Directive","Commissive"))
        self.assertEqual([s["label"] for s in self.parse(acts="1 4")], [0,3])

    def test_preserve_text_and_order(self):
        rows = self.parse(text=" I  don't ! __eou__ Yes ? __eou__")
        self.assertEqual(rows[0]["text"], "I  don't !")
        self.assertEqual([s["utterance_id"] for s in rows], [1,2])
        self.assertEqual(rows[0]["dialogue_id"],"train_00001")
        self.assertNotEqual(rows[0]["dialogue_id"],self.parse(split="test")[0]["dialogue_id"])

    def test_bad_alignment_empty_label_delimiter(self):
        for options in ({"acts":"1"},{"emotions":"0"},{"text":"__eou__ Yes __eou__"},
                        {"acts":"0 5"},{"acts":"x 1"},{"emotions":"8 0"},{"text":"No delimiter"}):
            with self.subTest(options=options), self.assertRaisesRegex(ValueError,"train:line 1"):
                self.parse(**options)

    def test_processed_roundtrip(self):
        data = {s:self.parse(split=s) for s in SPLITS}
        with TemporaryDirectory() as folder:
            write_processed(data,folder)
            for split in SPLITS:
                actual=[json.loads(line) for line in Path(folder,f"{split}.jsonl").read_text(encoding="utf-8").splitlines()]
                self.assertEqual(data[split], actual)

    def test_duplicate_audit_does_not_reassign(self):
        data={s:self.parse(split=s) for s in SPLITS}
        report=summarize(data)
        self.assertEqual(report["dialogue_id_overlap"],0)
        self.assertEqual(report["cross_split_duplicates"]["train--test"]["shared_unique_dialogues"],1)
        self.assertEqual(len(data["train"]),2)

    def test_wrong_assignment_and_order_rejected(self):
        data={s:self.parse(split=s) for s in SPLITS}
        data["train"][0]["split"]="test"
        with self.assertRaises(ValueError): summarize(data)
        data={s:self.parse(split=s) for s in SPLITS}
        data["train"].reverse()
        with self.assertRaises(ValueError): summarize(data)

    def test_real_archives_deterministic(self):
        root=Path(__file__).resolve().parents[1]
        first=load_dataset(root/"data/raw",root/"reports/dataset_source.json")
        second=load_dataset(root/"data/raw",root/"reports/dataset_source.json")
        self.assertEqual(first,second)
        self.assertEqual([len({s["dialogue_id"] for s in first[k]}) for k in SPLITS],[11118,1000,1000])
        for split, rows in first.items():
            self.assertTrue(all(s["split"]==split and s["label"] in range(4) for s in rows))
