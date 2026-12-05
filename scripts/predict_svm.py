"""Predict current utterances with a locally trusted saved SVM pipeline."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.models.svm import load_model, predict

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("text", nargs="+")
    parser.add_argument("--model", type=Path, default=Path(__file__).resolve().parents[1]/"artifacts/svm/model.joblib")
    args = parser.parse_args()
    model = load_model(args.model)
    for text, label in zip(args.text, predict(model["pipeline"], args.text)):
        print(json.dumps({"text": text, "label": int(label), "label_name": model["label_names"][label]}, ensure_ascii=False))
