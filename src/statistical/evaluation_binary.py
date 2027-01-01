import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import classification_report


def map_to_ai(row):
    return row if row == "human" else "ai"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("res_file", type=Path, help="res.json with the raw results")
    parser.add_argument("gold_file", type=Path, help="test file with the ground truth")
    parser.add_argument("-c", "--column", default="author", help="column name with ground truth")
    parser.add_argument("--model", default=None, help="evaluate only this key (default: all)")
    parser.add_argument("-t", "--tags", default=None, nargs="*", help="domains to test on (like ft_binary_eval.py)")
    args = parser.parse_args()

    with args.res_file.open() as f:
        res = json.load(f)

    gold = pd.read_csv(args.gold_file, keep_default_na=False)
    gold = gold.rename(columns={"Author": "author"})
    if args.tags is not None:
        gold = gold[gold["domain"].isin(args.tags)]
        gold.reset_index(inplace=True)
    gold = [map_to_ai(str(el)) for el in gold[args.column]]

    binary_file = args.res_file.with_stem(args.res_file.stem + "_binary")
    binary_res = {}
    if binary_file.exists():
        with binary_file.open() as f:
            binary_res = json.load(f)

    for model, data in res.items():
        if args.model and model != args.model:
            continue
        if not data.get("raw_results"):
            continue    # no predictions yet: run evaluation_attribution.py first
        pred = [map_to_ai(el) for el in data["raw_results"]]
        print(model, ":\n", classification_report(gold, pred))
        binary_res[model] = classification_report(gold, pred, output_dict=True)

    with binary_file.open("w") as f:
        json.dump(binary_res, f)
    print(f"saved: {binary_file}")
