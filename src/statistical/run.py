import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from detection import (FEATURES, fit_and_predict, load_scoring_model,  # noqa: E402
                       pick_device, score_texts)
from input import keep_rows, load_data, summary  # noqa: E402


def output_dir(dataset, has_domain, train_tags, test_tags, test_name):
    """Same folder structure as the fine-tuned results:
      <dataset>/all_domains            all domains (no --tags)
      <dataset>                        dataset without domains (tweets, oliveira)
      <dataset>/<domain>               trained and tested on one domain
      mgtbench/ood_<test domain>       out of domain (MGTBench)
      <dataset>/out_of_domain/statistical/<train domains>-<test domain>   (Ghostbuster)
      ghostbuster/claude               another test file, e.g. claude_test.csv
    """
    base = os.path.join("results", dataset)
    # the normal test file (test.csv, test_clean.csv, oliveiraTest.csv) -> normal folder;
    # another test file (claude_test.csv) -> its own folder: claude
    if test_name.lower() not in ("test", "test_clean") and not test_name.lower().startswith(dataset.lower()):
        return os.path.join(base, test_name.replace("_test", ""))
    if not train_tags:
        return os.path.join(base, "all_domains") if has_domain else base
    train = sorted(t.lower() for t in train_tags)
    test = sorted(t.lower() for t in test_tags)
    if train == test:
        return os.path.join(base, "_".join(train))
    if dataset == "mgtbench":
        return os.path.join(base, "ood_" + "_".join(test))
    return os.path.join(base, "out_of_domain", "statistical", "_".join(train) + "-" + "_".join(test))


def dataset_name(path):
    """data/tweets/cleaned/train_clean.csv -> tweets"""
    parts = os.path.normpath(os.path.abspath(path)).split(os.sep)
    return parts[-3] if parts[-2] in ("cleaned", "raw") else parts[-2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True, help="train CSV (columns sample, author)")
    ap.add_argument("--test", required=True, help="test CSV (columns sample, author)")
    ap.add_argument("--scoring_model", required=True, help="e.g. gpt2-medium or ai-forever/mGPT")
    ap.add_argument("--method", required=True, choices=list(FEATURES),
                    help="MGTBench: log-likelihood, rank, log-rank, entropy, lrr; Ghostbuster-style: ghostbuster")
    ap.add_argument("--column", default="author", help="target label column name")
    ap.add_argument("--res_file", type=Path, default=None,
                    help="default: res.json in the result folder (see output_dir)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tags", default=None, nargs="*",
                    help="domains to train on, like finetuning.py (e.g. SQuAD1); default: all")
    ap.add_argument("--test_tags", default=None, nargs="*",
                    help="domains to test on; default: the same as --tags (out of domain: give other domains)")
    ap.add_argument("--min_words", type=int, default=None,
                    help="drop train texts with fewer words, e.g. 2; the test set is never filtered")
    ap.add_argument("--dedup", action="store_true",
                    help="drop duplicate train texts and train texts that are also in the test set")
    args = ap.parse_args()

    model_short = args.scoring_model.rstrip("/").split("/")[-1]
    dataset = dataset_name(args.train)
    test_tags = args.test_tags if args.test_tags else args.tags
    test_name = args.test.split("/")[-1].split(".")[0]
    # the scores are only a cache (computed once per data file), not results
    score_dir = os.path.join("cache", "statistical", dataset)
    os.makedirs(score_dir, exist_ok=True)

    # 1. Input module
    data, train_df, test_df = load_data(args.train, args.test, args.column)
    # every res.json belongs to exactly one test set (evaluation_binary.py needs that)
    out_dir = output_dir(dataset, "domain" in test_df, args.tags, test_tags, test_name)
    os.makedirs(out_dir, exist_ok=True)
    train_keep = keep_rows(train_df, args.tags, args.min_words, args.dedup, test_df)
    test_keep = keep_rows(test_df, test_tags)            # test: only the domain is selected
    summary(train_df[train_keep], "train (used)", args.column)
    summary(test_df[test_keep], "test (used)", args.column)

    # 2. Detection module: scores (all methods at once, saved for later runs) ...
    columns = FEATURES[args.method]
    files = {"train": args.train, "test": args.test}
    scores = {}
    model = None
    for split in ("train", "test"):
        # scores are computed once per data file and shared by all domains and methods
        stem = Path(files[split]).name.split(".")[0]
        path = os.path.join(score_dir, f"scores_{model_short}_{stem}.csv")
        if os.path.exists(path):
            saved = pd.read_csv(path)
            if all(c in saved.columns for c in columns):
                print(f"using saved scores: {path}")
                scores[split] = saved
                continue
            print(f"saved scores have no {args.method} features, computing again: {path}")
        if model is None:
            device = pick_device()
            print(f"loading {args.scoring_model} on {device} ...")
            tokenizer, model = load_scoring_model(args.scoring_model, device)
        scores[split] = pd.DataFrame(score_texts(data[split]["text"], tokenizer, model, device))
        scores[split].to_csv(path, index=False)

    # ... and Logistic Regression on the score of the chosen method
    train_x = scores["train"][columns].values[np.array(train_keep)]
    train_y = np.array(data["train"]["label"])[np.array(train_keep)]
    test_x = scores["test"][columns].values[np.array(test_keep)]
    predictions, probs = fit_and_predict(train_x, train_y, test_x, seed=args.seed)
    test_df = test_df[test_keep].reset_index(drop=True)

    # save the test set + predictions, same format as ft_evaluation.py
    test_df["predictions"] = [str(p) for p in predictions]
    test_df["prediction_probs"] = [float(p) for p in probs]
    train_name = args.train.split("/")[-1].split(".")[0]
    name = (f"{model_short}-{args.method}" + (f"-min{args.min_words}words" if args.min_words else "")
            + ("-dedup" if args.dedup else "")
            + (f"-{args.column}" if args.column != "author" else ""))   # e.g. -topic_label
    save_path = os.path.join(out_dir, f"{name}-{train_name}.csv.gz")
    test_df.to_csv(save_path, compression="gzip", index=False)
    print(f"predictions saved: {save_path}")

    # write the configuration to res.json, same format as finetuning.py
    res_file = args.res_file or Path(out_dir) / "res.json"
    results = {}
    if res_file.exists():
        with res_file.open() as f:
            try:
                results = json.load(f)
            except json.JSONDecodeError:
                results = {}
    key = name
    config = {"scoring model": args.scoring_model,
              "method": args.method,
              "features": columns,
              "classifier": "LogisticRegression",
              "seed": args.seed,
              "tags": args.tags,
              "test_tags": test_tags,
              "min_words": args.min_words,
              "dedup": args.dedup,
              "label column": args.column}
    results[key] = {"model_name": key, "config": config, "raw_results": None}
    with res_file.open("w") as f:
        json.dump(results, f)
    print(f"config saved in {res_file} as \"{key}\"")
    print("evaluate with:")
    print(f"  python methods/statistical/evaluation_attribution.py {save_path} "
          f"--res_file {res_file} --model {key}")
    tags = f" --tags {' '.join(test_tags)}" if test_tags else ""
    print(f"  python methods/statistical/evaluation_binary.py {res_file} {args.test}{tags}")

if __name__ == "__main__":
    main()
