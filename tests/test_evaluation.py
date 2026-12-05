import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from src.data import LABEL_NAMES
from src.evaluation import evaluate, save_results


class EvaluationTests(unittest.TestCase):
    def test_perfect(self):
        result=evaluate([0,1,2,3],[0,1,2,3],LABEL_NAMES)
        for name in ("accuracy","macro_precision","macro_recall","macro_f1","micro_f1","weighted_f1"):
            self.assertEqual(result[name],1)

    def test_wrong(self):
        result=evaluate([0,1,2,3],[1,2,3,0],LABEL_NAMES)
        self.assertEqual(result["macro_f1"],0)
        self.assertEqual(result["accuracy"],0)

    def test_missing_prediction_class_and_matrix(self):
        result=evaluate([0,1,2,3],[0,0,0,0],LABEL_NAMES)
        self.assertEqual(result["classification_report"]["Commissive"]["recall"],0)
        self.assertEqual(len(result["confusion_matrix"]),4)
        self.assertTrue(all(len(row)==4 for row in result["confusion_matrix"]))
        self.assertAlmostEqual(result["macro_precision"],0.0625)
        self.assertAlmostEqual(result["macro_recall"],0.25)
        self.assertAlmostEqual(result["macro_f1"],0.1)
        self.assertEqual(set(result["classification_report"]) & set(LABEL_NAMES),set(LABEL_NAMES))

    def test_invalid_inputs(self):
        for truth,pred in (([],[]),([0],[0,1]),([4],[0]),([0],["0"]),([True],[0])):
            with self.subTest(truth=truth,pred=pred), self.assertRaises(ValueError):
                evaluate(truth,pred,LABEL_NAMES)

    def test_exports(self):
        samples=[dict(dialogue_id="test_00001",utterance_id=i+1,text=f"sample {i}",label=i) for i in range(4)]
        with TemporaryDirectory() as folder:
            save_results(folder,samples,[0,0,0,0],LABEL_NAMES)
            self.assertEqual({p.name for p in Path(folder).iterdir()}, {"metrics.json","classification_report.csv","predictions.csv","confusion_matrix.png"})
            self.assertEqual(json.loads(Path(folder,"metrics.json").read_text())["n_samples"],4)
