"""MGTBench paper experiments repeated on our MGTBench data, with our statistical scores.

Uses the cached GPT-2 Medium scores (cache/statistical/mgtbench/), the professor's splits,
train filtered like the main runs (--min_words 2 --dedup), and fit_and_predict (LR, L2, C=1).

  Table 2  binary F1 per LLM (human vs. one LLM; F1 of the LLM class, as in the paper)
  Fig. 9   normalized confusion matrix of attribution
  Fig. 3   F1 with 10 / 20 / 50 / 100 / all training samples per class (mean of 10 draws)
  Fig. 5   train on human vs. LLM A, test on human vs. LLM B (F1 of the AI class)

Run:  python methods/statistical/mgtbench_paper_experiments.py
Results: results/mgtbench/statistical/paper_experiments/
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from detection import fit_and_predict  # noqa: E402
from input import keep_rows  # noqa: E402

OUT = "results/mgtbench/statistical/paper_experiments"
LLMS = ["ChatGLM", "ChatGPT", "ChatGPT-turbo", "Dolly", "GPT4", "StableLM"]


def load(split):
    d = pd.read_csv(f"data/mgtbench/cleaned/{split}.csv", keep_default_na=False)
    s = pd.read_csv(f"cache/statistical/mgtbench/scores_gpt2-medium_{split}.csv")
    return pd.concat([d, s], axis=1)


def main():
    os.makedirs(OUT, exist_ok=True)
    tr, te = load("train"), load("test")
    tr = tr[keep_rows(tr, min_words=2, dedup=True, test_df=te)].reset_index(drop=True)
    print(f"train {len(tr)}, test {len(te)}")

    # Table 2: binary per LLM
    rows = []
    for llm in LLMS:
        a, b = tr[tr.author.isin(["human", llm])], te[te.author.isin(["human", llm])]
        row = {"LLM": llm, "n_test": len(b)}
        for col, nm in [("log-likelihood", "LL"), ("log-rank", "LR")]:
            p, _ = fit_and_predict(a[[col]].values, a.author.values, b[[col]].values)
            row[f"{nm} F1(LLM)"] = round(f1_score(b.author, p, pos_label=llm), 3)
            row[f"{nm} macroF1"] = round(f1_score(b.author, p, average="macro"), 3)
        rows.append(row)
    e1 = pd.DataFrame(rows)
    e1.to_csv(f"{OUT}/table2_per_llm_binary.csv", index=False)
    print("\nTable 2 (per-LLM binary)\n", e1.to_string(index=False))

    # Fig. 9: confusion matrices
    labels = ["human"] + LLMS
    for col, nm in [("log-likelihood", "loglikelihood"), ("log-rank", "logrank")]:
        p, _ = fit_and_predict(tr[[col]].values, tr.author.values, te[[col]].values)
        cm = pd.DataFrame(confusion_matrix(te.author, p, labels=labels, normalize="true").round(3),
                          index=labels, columns=labels)
        cm.to_csv(f"{OUT}/fig9_confusion_{nm}.csv")
        print(f"\nFig. 9 confusion ({col}), rows = true\n", cm.to_string())

    # Fig. 3: training size
    rng = np.random.default_rng(0)
    rows = []
    for llm in LLMS:
        a, b = tr[tr.author.isin(["human", llm])], te[te.author.isin(["human", llm])]
        for n in [10, 20, 50, 100, None]:
            scores = []
            for _ in range(10 if n else 1):
                s = a.groupby("author").sample(n=n, random_state=int(rng.integers(1e9))) if n else a
                p, _ = fit_and_predict(s[["log-likelihood"]].values, s.author.values, b[["log-likelihood"]].values)
                scores.append(f1_score(b.author, p, pos_label=llm))
            rows.append({"LLM": llm, "n per class": n or "all", "F1(LLM)": np.mean(scores)})
    e3 = pd.DataFrame(rows).pivot(index="LLM", columns="n per class", values="F1(LLM)").round(3)[[10, 20, 50, 100, "all"]]
    e3.to_csv(f"{OUT}/fig3_training_size.csv")
    print("\nFig. 3 (training size, LL)\n", e3.to_string())

    # Fig. 5: cross-LLM
    m = pd.DataFrame(index=LLMS, columns=LLMS, dtype=float)
    for A in LLMS:
        a = tr[tr.author.isin(["human", A])]
        ya = np.where(a.author == "human", "human", "ai")
        for B in LLMS:
            b = te[te.author.isin(["human", B])]
            p, _ = fit_and_predict(a[["log-likelihood"]].values, ya, b[["log-likelihood"]].values)
            m.loc[A, B] = f1_score(np.where(b.author == "human", "human", "ai"), p, pos_label="ai")
    m.round(3).to_csv(f"{OUT}/fig5_cross_llm.csv")
    print("\nFig. 5 (rows = train LLM, columns = test LLM, LL)\n", m.round(3).to_string())


if __name__ == "__main__":
    main()
