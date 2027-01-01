import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import classification_report

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("pred_file", type=Path, help="test set + predictions (.csv.gz)")
    parser.add_argument("--res_file", type=Path, required=True, help="res.json to write the results to")
    parser.add_argument("--model", required=True, help="key in res.json, e.g. gpt2-medium-log-rank")
    parser.add_argument("-c", "--column", default="author", help="column name with ground truth")
    args = parser.parse_args()

    test = pd.read_csv(args.pred_file, keep_default_na=False)
    gold = test[args.column].astype(str).tolist()
    preds = test["predictions"].astype(str).tolist()
    print(args.model, ":\n", classification_report(gold, preds, digits=4))

    results = {}
    if args.res_file.exists():
        with args.res_file.open() as f:
            results = json.load(f)
    results.setdefault(args.model, {"model_name": args.model, "config": None})
    results[args.model]["raw_results"] = preds
    results[args.model]["report"] = classification_report(gold, preds, digits=4, output_dict=True)
    with args.res_file.open("w") as f:
        json.dump(results, f)
    print(f"saved: {args.res_file}")
