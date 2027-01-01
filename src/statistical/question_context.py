"""Experiment: the question as context for Log-Likelihood (MGTBench, TruthfulQA domain).

Idea: GPT-2 normally scores an answer without the question, so words that come from
the question look surprising ("capybara problem", Binoculars, Hans et al., 2024).
MGTBench is made of answers to questions; for TruthfulQA the question text is known
(group_id "TruthfulQA:<n>" = row n of the TruthfulQA dataset, checked below).

Every answer is scored by GPT-2 Medium, always on the ANSWER tokens only:
  ll, lr               answer alone (= the normal Log-Likelihood / Log-Rank)
  ll_q, lr_q           "Q: <question>\\nA: <answer>"
  ll_nofirst, ...      answer alone, without the first token (control: the first
                       token is predicted only from BOS and always scores badly)
Features: context gain = ll_q - ll (and lr_q - lr).

Same setting as the main statistical runs: professor's splits, train filtered with
--min_words 2 --dedup (keep_rows), test never filtered, Logistic Regression
(fit_and_predict, L2, C=1), Macro F1 with classification_report.
Bootstrap (1,000 resamples of the test set) gives 95% intervals and paired
differences to plain Log-Likelihood.

Run (needs internet once for the TruthfulQA questions):
  pip install datasets
  python methods/statistical/question_context.py
Results (group format): results/mgtbench/statistical/TruthfulQA/
  res.json, res_binary.json   one entry per feature set, APPENDED like run.py
  <key>-train.csv.gz          test set + predictions + prediction_probs, per feature set
  question_context_summary.csv              F1, bootstrap intervals
Binary F1 is computed like evaluation_binary.py (attribution predictions, LLM -> "ai");
a separate human-vs-AI classifier is reported as an extra column.
Scores are cached in cache/statistical/mgtbench_question/.
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import classification_report, f1_score, roc_auc_score
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from detection import fit_and_predict, load_scoring_model, pick_device  # noqa: E402
from input import keep_rows  # noqa: E402


# ---------------- scoring ----------------

def _mean_scores(logits, target):
    log_probs = torch.log_softmax(logits, dim=-1).gather(1, target[:, None]).squeeze(1)
    ranks = ((logits > logits.gather(1, target[:, None])).sum(dim=1) + 1).float()
    return log_probs, torch.log(ranks)


@torch.no_grad()
def answer_scores(answer, tokenizer, model, device, question=None, max_length=1024):
    """Scores of the answer tokens only. Without a question also the control
    scores without the first answer token."""
    bos = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.eos_token_id
    if question:
        context = [bos] + tokenizer("Q: " + question + "\nA:").input_ids
        answer_ids = tokenizer(" " + answer).input_ids
    else:
        context = [bos]
        answer_ids = tokenizer(answer).input_ids
    answer_ids = answer_ids[: max_length - len(context)]
    nan = float("nan")
    if not answer_ids:
        return {"ll": nan, "lr": nan} if question else {"ll": nan, "lr": nan, "ll_nofirst": nan, "lr_nofirst": nan}
    ids = torch.tensor([context + answer_ids], device=device)
    logits = model(ids).logits[0, :-1].float()
    target = ids[0, 1:]
    start = len(context) - 1                      # prediction of the first answer token
    lp, lrk = _mean_scores(logits[start:], target[start:])
    out = {"ll": lp.mean().item(), "lr": lrk.mean().item()}
    if not question:
        out["ll_nofirst"] = lp[1:].mean().item() if len(lp) > 1 else nan
        out["lr_nofirst"] = lrk[1:].mean().item() if len(lrk) > 1 else nan
    return out


# ---------------- data ----------------

def load_split(path):
    df = pd.read_csv(path, keep_default_na=False).rename(columns={"Sample": "sample", "Author": "author"})
    return df[df["domain"] == "TruthfulQA"].reset_index(drop=True)


def load_truthfulqa():
    from datasets import load_dataset
    try:   # the dataset now lives under the "truthfulqa" organisation on the Hub
        return load_dataset("truthfulqa/truthful_qa", "generation")["validation"]
    except Exception:
        return load_dataset("truthful_qa", "generation")["validation"]


# ---------------- evaluation ----------------

def bootstrap(y_true, preds, baseline, n=1000, seed=42):
    """95% interval of Macro F1 for every prediction set, and of its difference to baseline."""
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    idx = rng.integers(0, len(y_true), size=(n, len(y_true)))
    out = {}
    base = np.array([f1_score(y_true[i], baseline[i], average="macro", zero_division=0) for i in idx])
    for name, p in preds.items():
        f = np.array([f1_score(y_true[i], p[i], average="macro", zero_division=0) for i in idx])
        d = f - base
        out[name] = {"f1_low": np.percentile(f, 2.5), "f1_high": np.percentile(f, 97.5),
                     "diff_low": np.percentile(d, 2.5), "diff_high": np.percentile(d, 97.5)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/mgtbench/cleaned")
    ap.add_argument("--scoring_model", default="gpt2-medium")
    ap.add_argument("--min_words", type=int, default=2)
    ap.add_argument("--no_dedup", action="store_true", help="do not remove duplicate train texts")
    ap.add_argument("--cache", default="cache/statistical/mgtbench_question")
    ap.add_argument("--out", default="results/mgtbench/statistical/TruthfulQA")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    train = load_split(os.path.join(args.data, "train.csv"))
    test = load_split(os.path.join(args.data, "test.csv"))
    keep = keep_rows(train, min_words=args.min_words, dedup=not args.no_dedup, test_df=test)
    train = train[keep].reset_index(drop=True)
    train["split"], test["split"] = "train", "test"
    df = pd.concat([train, test], ignore_index=True)
    print(f"TruthfulQA: {len(train)} train texts (min_words={args.min_words}, dedup={not args.no_dedup}), "
          f"{len(test)} test texts (not filtered)")

    tq = load_truthfulqa()
    df["q_index"] = df["group_id"].str.split(":").str[1].astype(int)
    df["question"] = [tq[i]["question"] for i in df["q_index"]]
    human = df[df["author"] == "human"]
    ok = [a.strip() in [c.strip() for c in tq[i]["correct_answers"]] + [tq[i]["best_answer"].strip()]
          for a, i in zip(human["sample"], human["q_index"])]
    print(f"mapping check: {np.mean(ok):.0%} of human answers are TruthfulQA answers of that question")
    if np.mean(ok) < 0.8:
        sys.exit("group_id does not match the TruthfulQA row numbers - stopping")

    # ---- scores (cached) ----
    os.makedirs(args.cache, exist_ok=True)
    model_short = args.scoring_model.rstrip("/").split("/")[-1]
    cache = os.path.join(args.cache, f"scores_{model_short}_truthfulqa_full.csv")
    cols = ["ll", "lr", "ll_nofirst", "lr_nofirst", "ll_q", "lr_q"]
    need_scoring = True
    if os.path.exists(cache):
        saved = pd.read_csv(cache, keep_default_na=False, na_values={c: [""] for c in cols})
        if all(c in saved for c in cols):
            lookup = (saved.drop_duplicates(["sample", "author", "group_id"])
                      .set_index(["sample", "author", "group_id"])[cols])
            joined = df.join(lookup, on=["sample", "author", "group_id"])
            if joined["ll"].notna().all():          # every text found in the cache
                df, need_scoring = joined, False
                print(f"using saved scores: {cache}")
    if need_scoring:
        device = pick_device()
        print(f"loading {args.scoring_model} on {device} ...")
        tokenizer, model = load_scoring_model(args.scoring_model, device)
        rows = []
        for answer, question in tqdm(zip(df["sample"], df["question"]), total=len(df), desc="scoring"):
            plain = answer_scores(answer, tokenizer, model, device)
            withq = answer_scores(answer, tokenizer, model, device, question)
            rows.append({**plain, "ll_q": withq["ll"], "lr_q": withq["lr"]})
        df[cols] = pd.DataFrame(rows, index=df.index)[cols]
        df[["sample", "author", "group_id", "split"] + cols].to_csv(cache, index=False)
        print(f"scores saved: {cache}")

    df["gain"] = df["ll_q"] - df["ll"]
    df["gain_lr"] = df["lr_q"] - df["lr"]

    print("\nmean scores per author (answer tokens only):")
    print(df.groupby("author")[["ll", "ll_q", "gain"]].mean().round(2)
            .rename(columns={"ll": "LL no question", "ll_q": "LL with question", "gain": "context gain"}).to_string())

    # ---- classifiers ----
    feature_sets = {
        "Log-Likelihood": ["ll"],
        "Log-Rank": ["lr"],
        "LL + Log-Rank": ["ll", "lr"],
        "LL + LL without first token (control)": ["ll", "ll_nofirst"],
        "LL + context gain": ["ll", "gain"],
        "LL + LL without first token + context gain": ["ll", "ll_nofirst", "gain"],
        "LL + Log-Rank + both gains": ["ll", "lr", "gain", "gain_lr"],
    }
    tr, te = df[df["split"] == "train"], df[df["split"] == "test"].reset_index(drop=True)
    to_ai = lambda labels: np.where(np.asarray(labels) == "human", "human", "ai")   # like map_to_ai
    yb_tr, yb_te = to_ai(tr["author"]), to_ai(te["author"])

    # group format: one res.json / res_binary.json per folder, new entries are APPENDED
    os.makedirs(args.out, exist_ok=True)
    def load_json(path):
        if os.path.exists(path):
            try:
                with open(path) as f:
                    return json.load(f)
            except json.JSONDecodeError:
                pass
        return {}
    res_path, res_bin_path = os.path.join(args.out, "res.json"), os.path.join(args.out, "res_binary.json")
    res, res_bin = load_json(res_path), load_json(res_bin_path)

    test_cols = [c for c in ["sample", "author", "domain", "group_id"] if c in te]
    preds = {"binary": {}, "binary_sep": {}, "attribution": {}}
    rows = []
    for name, fcols in feature_sets.items():
        # attribution: one Logistic Regression on all 7 authors (as in run.py)
        pa, prob_a = fit_and_predict(tr[fcols].values, tr["author"].values, te[fcols].values, seed=args.seed)
        pa = np.asarray(pa)
        # binary, group method: every LLM prediction becomes "ai" (evaluation_binary.py)
        pb = to_ai(pa)
        # binary, extra: a separate human-vs-ai classifier
        pb_sep, _ = fit_and_predict(tr[fcols].values, yb_tr, te[fcols].values, seed=args.seed)
        pb_sep = np.asarray(pb_sep)
        preds["attribution"][name], preds["binary"][name], preds["binary_sep"][name] = pa, pb, pb_sep

        key = f"{model_short}-question_context-{'+'.join(fcols)}"
        if args.min_words:
            key += f"-min{args.min_words}words"
        if not args.no_dedup:
            key += "-dedup"
        # prediction file, same format as run.py / ft_evaluation.py
        out_df = te[test_cols].copy()
        out_df["predictions"] = [str(p) for p in pa]
        out_df["prediction_probs"] = [float(p) for p in prob_a]
        out_df.to_csv(os.path.join(args.out, f"{key}-train.csv.gz"), index=False, compression="gzip")

        config = {"scoring model": args.scoring_model, "method": "question_context", "features": fcols,
                  "classifier": "LogisticRegression", "tags": ["TruthfulQA"], "test_tags": ["TruthfulQA"],
                  "min_words": args.min_words, "dedup": not args.no_dedup, "label column": "author",
                  "context": "Q: <TruthfulQA question>\\nA: <answer>, only answer tokens scored"}
        res[key] = {"model_name": key, "config": config, "raw_results": [str(p) for p in pa],
                    "report": classification_report(te["author"], pa, digits=4, output_dict=True, zero_division=0)}
        res_bin[key] = classification_report(yb_te, pb, output_dict=True, zero_division=0)

        auc = None
        if len(fcols) == 1:
            sign = -1 if fcols[0].startswith("lr") else 1
            auc = round(roc_auc_score(yb_te == "ai", sign * te[fcols[0]].values), 3)
        rows.append({"features": name, "AUC": auc,
                     "attribution F1": round(f1_score(te["author"], pa, average="macro", zero_division=0), 3),
                     "binary F1": round(f1_score(yb_te, pb, average="macro", zero_division=0), 3),
                     "binary F1 (separate binary LR)": round(f1_score(yb_te, pb_sep, average="macro", zero_division=0), 3)})

    with open(res_path, "w") as f:
        json.dump(res, f)
    with open(res_bin_path, "w") as f:
        json.dump(res_bin, f)

    print("\nbootstrap (1,000 resamples of the test set) ...")
    ya = te["author"].values
    ci_a = bootstrap(ya, preds["attribution"], preds["attribution"]["Log-Likelihood"], seed=args.seed)
    ci_a2 = bootstrap(ya, preds["attribution"], preds["attribution"]["LL + Log-Rank"], seed=args.seed)
    ci_b = bootstrap(yb_te, preds["binary"], preds["binary"]["Log-Likelihood"], seed=args.seed)
    for r in rows:
        a, a2, b = ci_a[r["features"]], ci_a2[r["features"]], ci_b[r["features"]]
        r["attribution 95% CI"] = f"[{a['f1_low']:.3f}, {a['f1_high']:.3f}]"
        r["attribution diff vs LL"] = f"[{a['diff_low']:+.3f}, {a['diff_high']:+.3f}]"
        r["attribution diff vs LL+LR"] = f"[{a2['diff_low']:+.3f}, {a2['diff_high']:+.3f}]"
        r["binary 95% CI"] = f"[{b['f1_low']:.3f}, {b['f1_high']:.3f}]"
        r["binary diff vs LL"] = f"[{b['diff_low']:+.3f}, {b['diff_high']:+.3f}]"
    summary = pd.DataFrame(rows)
    summary.to_csv(os.path.join(args.out, "question_context_summary.csv"), index=False)

    pd.set_option("display.width", 250)
    print(f"\nTruthfulQA test set ({len(te)} texts), trained on {len(tr)} TruthfulQA train texts:")
    print(summary[["features", "AUC", "attribution F1", "binary F1", "binary F1 (separate binary LR)"]].to_string(index=False))
    print("\n95% intervals (bootstrap) and differences:")
    print(summary[["features", "attribution 95% CI", "attribution diff vs LL", "attribution diff vs LL+LR",
                   "binary 95% CI", "binary diff vs LL"]].to_string(index=False))
    print("\nbinary F1 = group method (attribution predictions, every LLM -> 'ai', like evaluation_binary.py)")
    print("A difference interval that does not contain 0 means the change is unlikely to be chance.")
    print(f"saved in {args.out}: res.json, res_binary.json (appended), one .csv.gz per feature set, question_context_summary.csv")


if __name__ == "__main__":
    main()
