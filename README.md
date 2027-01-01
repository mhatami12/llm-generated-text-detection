# Detecting and Attributing LLM-Generated Text: Statistical Methods vs. Fine-Tuning

Can we tell whether a text was written by a human or by a large language model, and which model wrote it?
This repository contains **my part** of a group research project at **Trier University** (Research Case Studies, Winter 2026/27):
zero-shot **statistical detectors** (log-likelihood and log-rank with GPT-2), their evaluation on four datasets,
two additional experiments, and a step-by-step **fine-tuning pipeline** that I built to understand and compare the fine-tuned approach.

> The fine-tuned transformer baselines shown in the overview figures (mBERT, RoBERTa, XLM-RoBERTa, mDeBERTa, ELECTRA, GPT-2) were trained by my group members.
> All code in this repository was written by me.

## Highlights

- **Statistical detection pipeline:** GPT-2 Medium (mGPT for Portuguese) scores every token; the average log-probability (log-likelihood) or log-rank becomes one number per text; a logistic regression predicts the author. Evaluated on 15 setups: in-domain, out-of-domain and unseen generators.
- **Explaining an outlier:** on unseen *essays* (Ghostbuster, trained on news and stories), the statistical method reaches **0.98 macro F1**, better than every fine-tuned model (0.36–0.68). I showed that this is **not** caused by text length, but by how well the scores separate and by the learned threshold transferring almost exactly (learned −2.71 vs. best −2.63).
- **Question as context:** for TruthfulQA answers, scoring each answer after its question and using the **context gain** as a feature improved 7-class attribution from **0.32 to 0.40** macro F1 (95% bootstrap CI of the gain: [+0.04, +0.11]).
- **Reproducing a benchmark:** repeated four experiments of the MGTBench paper (per-generator detection, training-set size, transfer to unseen generators, confusion matrix) on our data and compared them with the published results.
- **Fine-tuning from scratch:** a documented, step-by-step BERT fine-tuning script, including one training step written by hand (forward pass, loss, backpropagation, optimizer step).

## Results

Macro F1 of log-likelihood (LL) and log-rank (LR), GPT-2 Medium, logistic regression.

**Binary (human vs. AI)**

| Dataset | Setup | LL | LR |
|---|---|---|---|
| Ghostbuster | all domains | 0.87 | 0.86 |
| Ghostbuster | unseen domain → WP | 0.57 | 0.57 |
| Ghostbuster | unseen domain → Reuters | 0.77 | 0.77 |
| Ghostbuster | unseen domain → Essay | **0.98** | **0.98** |
| Ghostbuster | unseen generator (Claude) | 0.74 | 0.74 |
| MGTBench | all domains | 0.70 | 0.70 |
| MGTBench | unseen domain → NarrativeQA / SQuAD1 / TruthfulQA | 0.67 / 0.66 / 0.51 | 0.67 / 0.67 / 0.53 |
| Tweets | in domain | 0.53 | 0.53 |
| Tweets | unseen family → Llama / Mistral / Qwen | 0.41 / 0.58 / 0.57 | 0.40 / 0.59 / 0.59 |

**Attribution (which author)**

| Dataset | Classes | LL | LR | Random |
|---|---|---|---|---|
| MGTBench | 7 | 0.19 | 0.19 | 0.14 |
| Tweets | 10 | 0.11 | 0.11 | 0.10 |
| Oliveira (mGPT) | 100 authors | 0.02 | 0.02 | 0.01 |
| Oliveira (mGPT) | 10 topics | 0.09 | 0.08 | 0.10 |

**Takeaway:** one score per text is enough to separate human from AI text reasonably well, needs very little training data and transfers to unseen generators, but it cannot tell many generators apart. Fine-tuned models are much stronger in-domain and for attribution, but can fail when the domain changes.

![All detectors, binary](figures/overview_all_detectors_binary.png)
![All detectors, attribution](figures/overview_all_detectors_attribution.png)

### Why 0.98 on unseen essays?

![Threshold transfer on Ghostbuster](figures/ghostbuster_threshold_transfer.png)

All Ghostbuster domains have about 500 words, so length is not the reason. Human and AI essays are far apart on the log-likelihood axis (means −3.22 vs. −2.22, AUC 0.994), and the threshold learned on Reuters + WP falls right between them. On WP and Reuters the learned threshold is shifted, so one class collapses.

### Question context (TruthfulQA)

![Question context](figures/question_context_truthfulqa.png)

Short human answers look surprising to GPT-2 without the question. With the question as context, human answers gain much more (2.15) than LLM answers (0.31–1.13), and this gain helps to tell the authors apart. The idea follows the "capybara problem" described in the Binoculars paper (Hans et al., 2024).

## Repository structure

```
src/statistical/
  input.py                        load the splits, filter the training set (min words, duplicates)
  detection.py                    GPT-2 token scores, log-likelihood / log-rank, logistic regression
  run.py                          score, train, predict; writes predictions and res.json
  evaluation_attribution.py       macro F1 for attribution
  evaluation_binary.py            maps every LLM label to "ai" for binary evaluation
  question_context.py             question-as-context experiment with bootstrap confidence intervals
  mgtbench_paper_experiments.py   reproduces MGTBench Table 2 and Figures 3, 5, 9
finetuning/
  finetune_step_by_step.py        BERT fine-tuning, step by step, with explanations
results/                          summary tables (CSV) of the experiments above
figures/                          figures used in this README
```

## How to run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# statistical detector (example: Ghostbuster, log-likelihood)
cd src/statistical
python run.py --scoring_model gpt2-medium --method log-likelihood \
  --train ../../data/ghostbuster/cleaned/train.csv --test ../../data/ghostbuster/cleaned/test.csv
```

The data is **not included** (see below). The scripts expect CSV files with the columns `sample`, `author` and `domain`. GPT-2 scores are cached in `cache/`, so later runs need no GPU.

## Data

The datasets are not redistributed here. Please get them from the original sources:

| Dataset | Content | Source |
|---|---|---|
| Ghostbuster | student essays, Reuters news, WritingPrompts stories; human, GPT and Claude | Verma et al., 2024, [paper](https://arxiv.org/abs/2305.15047), [data](https://github.com/vivek3141/ghostbuster) |
| MGTBench | QA answers (TruthfulQA, SQuAD1, NarrativeQA); human and six LLMs | He et al., 2023, [paper](https://arxiv.org/abs/2303.14822), [data](https://github.com/xinleihe/MGTBench) |
| Oliveira | Brazilian Portuguese articles by 100 authors | Oliveira Jr., Oliveira and Justino, [paper](https://sol.sbc.org.br/index.php/sbseg/article/view/20552) |
| Tweets | tweets by humans and nine LLMs (Qwen3, Llama 3, Mistral) | provided by the course supervisor |

The train/validation/test splits were prepared by the group and are not included.

## Acknowledgements

Group project "LLM Attribution", Research Case Studies, Trier University, supervised by Simon Werner.
Thanks to my group members for the data preparation and the fine-tuned baselines.
