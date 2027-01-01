import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_scoring_model(name, device):
    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name).to(device).eval()
    return tokenizer, model


@torch.no_grad()
def get_logits(text, tokenizer, model, device, max_length=1024):
    # a start token (BOS) is put before the text, so that every token of the
    # text is scored - also the first one (important for very short texts)
    bos = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.eos_token_id
    ids = tokenizer(text, truncation=True, max_length=max_length - 1).input_ids
    ids = torch.tensor([[bos] + ids], device=device)
    logits = model(ids).logits[0, :-1].float()   # prediction for the next token
    target = ids[0, 1:]                           # the real next token
    return logits, target


# ---------------- the methods ----------------

def log_likelihood(logits, target):
    log_probs = torch.log_softmax(logits, dim=-1)
    token_log_probs = log_probs.gather(1, target.unsqueeze(1)).squeeze(1)
    return token_log_probs.mean().item()


def ranks(logits, target):
    """Rank of every real token in the model's list (1 = the model's top guess)."""
    target_logits = logits.gather(1, target.unsqueeze(1))
    return ((logits > target_logits).sum(dim=1) + 1).float()


def rank(logits, target):
    return ranks(logits, target).mean().item()


def log_rank(logits, target):
    return torch.log(ranks(logits, target)).mean().item()


def entropy(logits, target):
    # target is not used: entropy only looks at how sure the model is
    log_probs = torch.log_softmax(logits, dim=-1)
    return -(log_probs.exp() * log_probs).sum(dim=1).mean().item()


def lrr(logits, target):
    return log_likelihood(logits, target) / log_rank(logits, target)


METHODS = {
    "log-likelihood": log_likelihood,
    "rank": rank,
    "log-rank": log_rank,
    "entropy": entropy,
    "lrr": lrr,
}


# ---------------- Ghostbuster-style features ----------------
# Ghostbuster (Section 4.2, Table 1) turns the vector of token probabilities into
# several numbers with scalar functions and feeds all of them to one logistic
# regression. Ghostbuster uses unigram, trigram, GPT-3 ada and davinci; here the
# same scalar functions are used on the token log-probabilities of the scoring model.

def ghostbuster_features(logits, target):
    log_probs = torch.log_softmax(logits, dim=-1)
    lp = log_probs.gather(1, target.unsqueeze(1)).squeeze(1)      # one value per token
    top25 = torch.sort(lp, descending=True).values[:max(1, len(lp) // 4)]
    return {
        "gb-avg": lp.mean().item(),                  # = log-likelihood
        "gb-var": lp.var(unbiased=False).item(),
        "gb-max": lp.max().item(),
        "gb-min": lp.min().item(),
        "gb-avg-top25": top25.mean().item(),
        "gb-len": float(len(lp)),                    # number of tokens
    }


GB_COLUMNS = ["gb-avg", "gb-var", "gb-max", "gb-min", "gb-avg-top25", "gb-len"]

# method name -> the score columns it uses
FEATURES = {name: [name] for name in METHODS}
FEATURES["ghostbuster"] = GB_COLUMNS


def score_texts(texts, tokenizer, model, device):
    scores = []
    for text in tqdm(texts, desc="scoring"):
        logits, target = get_logits(text, tokenizer, model, device)
        if len(target) == 0:
            scores.append({name: float("nan") for name in list(METHODS) + GB_COLUMNS})
        else:
            row = {name: method(logits, target) for name, method in METHODS.items()}
            row.update(ghostbuster_features(logits, target))
            scores.append(row)
    return scores


# ---------------- classifier on top of the score ----------------

def fit_and_predict(train_scores, train_labels, test_scores, seed=42):
    """train_scores / test_scores: one column per feature (one column for the MGTBench methods)."""
    train_x = np.array(train_scores, dtype=float)
    test_x = np.array(test_scores, dtype=float)
    if train_x.ndim == 1:
        train_x, test_x = train_x.reshape(-1, 1), test_x.reshape(-1, 1)

    # a text without a score (NaN) gets the median train score,
    # so every test text still gets a prediction
    fill = np.nanmedian(train_x, axis=0)
    train_x = np.where(np.isnan(train_x), fill, train_x)
    test_x = np.where(np.isnan(test_x), fill, test_x)

    # several features on different scales (e.g. length vs. log-probability):
    # standardize them; a single feature stays as it is
    if train_x.shape[1] > 1:
        scaler = StandardScaler().fit(train_x)
        train_x, test_x = scaler.transform(train_x), scaler.transform(test_x)

    # L2 regularization with C = 1 (sklearn default), as in Ghostbuster Section 4.3
    clf = LogisticRegression(max_iter=1000, random_state=seed)
    clf.fit(train_x, train_labels)
    predictions = clf.predict(test_x)
    prediction_probs = clf.predict_proba(test_x).max(axis=1)
    return list(predictions), list(prediction_probs)
