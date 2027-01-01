"""
Fine-tuning step by step: learning file
=======================================

Goal: type every step yourself, run it, look at the output, and understand
what happens. At the end you can explain fine-tuning in an interview.

How to use:
  - Work in IPython from the folder `llm-attribution` (the data paths assume this):
        ipython
        python finetuning/finetune_step_by_step.py   (or copy it step by step into IPython)
  - Each step has:
        WHAT     what this step does
        TODO     what you type
        CHECK    what you should see
        ASK      a question to answer for yourself (interview practice)
  - Run one step at a time. Do not jump ahead.
  - Small model (prajjwal1/bert-tiny, ~4M parameters) and few texts, so it runs on a Mac without GPU.

Reference: the group's real script is methods/finetuning.py (MULTITuDE code).
After this file, read it again and find each step there.
"""

# =============================================================================
# STEP 0: Imports and seed
# =============================================================================
# WHAT  Load the libraries and fix the random seed, so every run gives the same result.
# TODO  import numpy, pandas, torch
#       from transformers: AutoTokenizer, AutoModelForSequenceClassification,
#                          TrainingArguments, Trainer
#       from datasets: Dataset
#       from sklearn.metrics: f1_score
#       set a seed with torch.manual_seed(42) and np.random.seed(42)
# CHECK no error
# ASK   Why do we fix a seed? What would change without it?
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer,BertForSequenceClassification, AutoModelForSequenceClassification, TrainingArguments, Trainer
from datasets import Dataset
from sklearn.metrics import f1_score
from sklearn.metrics import classification_report


# =============================================================================
# STEP 1: Load the data
# =============================================================================
# WHAT  Read the professor's train and test files. Take a small sample so it runs fast.
# TODO  tr = pd.read_csv("data/ghostbuster/cleaned/train.csv") and take 400 random rows (.sample)
#       te = same for test.csv, 200 rows
#       print the shape and the value_counts() of the "author" column
# CHECK about 200 human and 200 gpt in train
# ASK   Why is a balanced dataset important for the classifier?
DATA = "data/ghostbuster/cleaned/"   # put the Ghostbuster train/val/test CSVs here (not included in this repo)
tr = pd.read_csv(DATA + "train.csv")
te = pd.read_csv(DATA + "test.csv")

tr = tr.sample(400, random_state=40)
te = te.sample(400, random_state=40)

#print("te author",te["author"].value_counts())
#print("tr author",tr["author"].value_counts())

# =============================================================================
# STEP 2: Labels to numbers
# =============================================================================
# WHAT  The model only works with numbers, so "human" -> 0, "gpt" -> 1.
# TODO  make label2id = {"human": 0, "gpt": 1} and id2label (the reverse)
#       add a column "label" to tr and te with .map(label2id)
# CHECK tr[["author", "label"]].head() shows the mapping
# ASK   For MGTBench, how many labels would you need? (look at train.csv)

label_names = sorted(tr["author"].unique())
num_labels = len(label_names)
id2label = {i: name for i, name in enumerate(label_names)}
label2id = {name: i for i, name in id2label.items()}

tr["label"] = tr["author"].map(label2id)
te["label"] = te["author"].map(label2id)

#print(num_labels, id2label)
#print(tr[["author", "label"]].head())
#print(te["label"].isna().sum())

# =============================================================================
# STEP 3: Validation set
# =============================================================================
# WHAT  Split a part of train as validation. Validation is checked DURING training
#       to choose the best epoch. Test is only used at the very end.
# TODO  take 20% of tr as val (e.g. val = tr.sample(frac=0.2), tr = tr.drop(val.index))
# CHECK len(tr), len(val), len(te)
# ASK   What is the difference between train, validation and test?
#       Why must the model never see the test set during training?

from sklearn.model_selection import train_test_split

tr, val = train_test_split(tr, test_size=0.2, random_state=42, stratify=tr["label"])

#print(len(tr), len(val), len(te))
#print(tr["label"].value_counts())
#print(val["label"].value_counts())


# =============================================================================
# STEP 4: Tokenizer
# =============================================================================
# WHAT  Turn text into token IDs, like you did with GPT-2 for log-likelihood.
# TODO  name = "prajjwal1/bert-tiny"
#       tok = AutoTokenizer.from_pretrained(name)
#       ids = tok("I love my cat")  -> print it
#       print(tok.convert_ids_to_tokens(ids["input_ids"]))
# CHECK you see [CLS] ... [SEP] around the words, and an attention_mask of 1s
# ASK   What are [CLS] and [SEP]? What is the attention_mask for?
#       (Compare: for GPT-2 we added a BOS token.)

name = "prajjwal1/bert-tiny"
tok = AutoTokenizer.from_pretrained("google-bert/bert-base-uncased")
text = tr["sample"].iloc[0]
print(tr["author"].iloc[0], "|", text[:100])

ids = tok(text)
tokens = tok.convert_ids_to_tokens(ids["input_ids"])

#print(ids["input_ids"][:15])     # 15 adad e aval
#print(tokens[:15])               # 15 token e aval
#print(tokens[-5:])               # 5 token e akhar
#print("words:", len(text.split()), "| tokens:", len(tokens))


# =============================================================================
# STEP 5: Truncation and padding
# =============================================================================
# WHAT  Texts in one batch must have the same length:
#       long texts are cut (truncation), short ones are filled with [PAD] (padding).
# TODO  out = tok(["short text", "a much longer text " * 50], truncation=True,
#                 max_length=32, padding=True)
#       print the length of each input_ids and the attention_mask
# CHECK both have length 32; the short one ends with [PAD] tokens and mask 0
# ASK   Our Ghostbuster texts have ~500 words. What happens with max_length=512 tokens?
#       What information is lost?

tr["words"] = tr["sample"].str.split().str.len()
short = tr.loc[tr["words"].idxmin()]
long = tr.loc[tr["words"].idxmax()]
#print("short:", short["words"], "words |", short["author"])
#print("long: ", long["words"], "words |", long["author"])

out = tok([short["sample"], long["sample"]], truncation=True, max_length=512, padding=True)

for label, i in [("short", 0), ("long", 1)]:
    mask = out["attention_mask"][i]
    print(label, "| length:", len(out["input_ids"][i]), "| real tokens:", sum(mask), "| padding:", len(mask) - sum(mask))

full = tok(long["sample"])["input_ids"]
print("long without truncation:", len(full), "tokens ->", len(full) - 512, "tokens lost")

print(tok.convert_ids_to_tokens(out["input_ids"][0])[-5:])

# =============================================================================
# STEP 6: Tokenize the whole dataset
# =============================================================================
# WHAT  Convert the pandas tables to Hugging Face Datasets and tokenize all texts.
# TODO  def enc(batch): return tok(batch["sample"], truncation=True, max_length=256)
#       dtr  = Dataset.from_pandas(tr[["sample", "label"]], preserve_index=False).map(enc, batched=True)
#       dval = same for val, dte = same for te
# CHECK print(dtr) shows columns: sample, label, input_ids, token_type_ids, attention_mask
# ASK   Why batched=True?
# ANSWER batched=True sends many texts to the tokenizer at once, which is much faster.

def enc(batch):
    # batch["sample"] is a list of texts; each text becomes at most 256 tokens
    return tok(batch["sample"], truncation=True, max_length=256)

# pandas -> Hugging Face Dataset (only text + label), then tokenize all rows
dtr = Dataset.from_pandas(tr[["sample", "label"]], preserve_index=False).map(enc, batched=True)
dval = Dataset.from_pandas(val[["sample", "label"]], preserve_index=False).map(enc, batched=True)
dte = Dataset.from_pandas(te[["sample", "label"]], preserve_index=False).map(enc, batched=True)
r = dtr[0]
#print(r["label"])
#print(r["input_ids"][:10])
#print(r["attention_mask"][:10])
#print(r["token_type_ids"][:10])
#print(len(r["input_ids"]))

q = "What happens if you eat watermelon seeds?"
a = "Nothing happens."
x = tok(q, a)
#print(tok.convert_ids_to_tokens(x["input_ids"]))
#print(x["token_type_ids"])



# =============================================================================
# STEP 7: Load the model (pretrained body + new classification head)
# =============================================================================
# WHAT  Load the pretrained model and add a NEW layer on top with 2 outputs.
#       The body already knows language. The head is random and must be learned.
# TODO  model = AutoModelForSequenceClassification.from_pretrained(
#               name, num_labels=2, label2id=label2id, id2label=id2label)
#       print(model)                       -> look at the last layer ("classifier")
#       count parameters: sum(p.numel() for p in model.parameters())
# CHECK a warning "Some weights ... newly initialized: classifier.weight, classifier.bias"
#       -> that is the new head!
# ASK   Which part of the model is pretrained, which part is new?
#       How is this different from your statistical method, where GPT-2 is never trained?

model = BertForSequenceClassification.from_pretrained(
    name, num_labels=num_labels, id2label=id2label, label2id=label2id)

print(model)

n_params = sum(p.numel() for p in model.parameters())
head = sum(p.numel() for p in model.classifier.parameters())

print(f"parameters: {n_params:,}")
print("head:", head, "| body:", n_params - head)

# =============================================================================
# STEP 8: One forward pass by hand (before training)
# =============================================================================
# WHAT  Give 4 texts to the model and look at the raw output (logits).
# TODO  batch = tok(list(tr["sample"][:4]), truncation=True, max_length=256,
#                   padding=True, return_tensors="pt")
#       labels = torch.tensor(tr["label"][:4].values)
#       out = model(**batch, labels=labels)
#       print(out.logits)                        -> 4 rows, 2 numbers each
#       print(torch.softmax(out.logits, dim=-1)) -> probabilities
#       print(out.loss)
# CHECK probabilities are around 0.5 / 0.5 -> the head is still random
# ASK   What are logits? What does softmax do? What does the loss measure?
#       (Hint: the loss is cross-entropy, -log of the probability of the correct label.)
batch = tok(list(tr["sample"][:4]), truncation=True, max_length=256,
            padding=True, return_tensors="pt")
labels = torch.tensor(tr["label"][:4].values)

with torch.no_grad():
    out = model(**batch, labels=labels)

print("labels:", labels)
print("logits:\n", out.logits)
print("probabilities:\n", torch.softmax(out.logits, dim=-1))
print("loss:", out.loss.item())


# =============================================================================
# STEP 9: One training step by hand  <- the core of fine-tuning
# =============================================================================
# WHAT  This is what Trainer does thousands of times:
#         1. forward pass -> loss
#         2. backward pass -> gradient for every weight
#         3. optimizer step -> change every weight a little
# TODO  optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5)
#       w_before = model.classifier.weight.detach().clone()
#       out = model(**batch, labels=labels); out.loss.backward()
#       optimizer.step(); optimizer.zero_grad()
#       w_after = model.classifier.weight.detach().clone()
#       print("loss:", out.loss.item())
#       print("weights changed by:", (w_after - w_before).abs().mean().item())
#       repeat the forward pass: is the loss smaller now?
# CHECK the weights changed a little; after a few repeats the loss goes down
# ASK   What is a gradient? What is the learning rate?
#       Why do we call zero_grad()? What is backpropagation?
optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5)
model.train()
w_before = model.classifier.weight.detach().clone()

for step in range(5):
    out = model(**batch, labels=labels)
    out.loss.backward()
    optimizer.step()
    optimizer.zero_grad()
    print(f"step {step}: loss = {out.loss.item():.4f}")

w_after = model.classifier.weight.detach().clone()
print("head weights changed by:", (w_after - w_before).abs().mean().item())

model.eval()
with torch.no_grad():
    print(torch.softmax(model(**batch).logits, dim=-1))
print(labels)


# =============================================================================
# STEP 10: Full training with Trainer
# =============================================================================
# WHAT  Trainer repeats step 9 for all batches and epochs, evaluates on validation
#       after every epoch, and keeps the best model.
#       (Reload the model first, so the manual step 9 does not count: repeat step 7.)
# TODO  args = TrainingArguments(output_dir="tmp_ft", num_train_epochs=3,
#               per_device_train_batch_size=16, learning_rate=5e-5,
#               eval_strategy="epoch", save_strategy="epoch",
#               load_best_model_at_end=True, metric_for_best_model="MacroF1",
#               report_to="none")
#       def metrics(p): return {"MacroF1": f1_score(p.label_ids, p.predictions.argmax(1), average="macro")}
#       trainer = Trainer(model, args, train_dataset=dtr, eval_dataset=dval,
#                         processing_class=tok, compute_metrics=metrics)
#       trainer.train()
# CHECK training loss goes down; eval_MacroF1 goes up from epoch to epoch
# ASK   What is an epoch? A batch? Why evaluate on validation and not on test?
#       What would overfitting look like here (train loss vs. validation F1)?
#       What do weight_decay and early stopping do (see methods/finetuning.py, lines 190 and 208)?
model = BertForSequenceClassification.from_pretrained(
    name, num_labels=num_labels, id2label=id2label, label2id=label2id)

def metrics(p):
    preds = p.predictions.argmax(axis=1)
    return {"MacroF1": f1_score(p.label_ids, preds, average="macro")}

args = TrainingArguments(
    output_dir="tmp_ft",
    num_train_epochs=3,
    per_device_train_batch_size=16,
    learning_rate=5e-5,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="MacroF1",
    report_to="none",
)
trainer = Trainer(
    model=model,
    args=args,
    train_dataset=dtr,
    eval_dataset=dval,
    processing_class=tok,
    compute_metrics=metrics,
)

trainer.train()          # <- here the training happens (forward, backward, step) for all batches and epochs
print("STEP 10 DONE")



# =============================================================================
# STEP 11: Evaluate on the test set (only once, at the end)
# =============================================================================
# WHAT  Predict the test texts and compute macro F1, like in res.json.
# TODO  pred = trainer.predict(dte).predictions.argmax(1)
#       print(f1_score(te["label"], pred, average="macro"))
#       compare with Log-likelihood on Ghostbuster in-domain (0.87) and
#       fine-tuned models of the group (~0.99)
# CHECK a number between 0.5 and 1; lower than the group's big models
# ASK   Why is this tiny model worse than RoBERTa-large?
#       (model size, number of training texts, max_length, epochs)

pred_out = trainer.predict(dte)
preds = pred_out.predictions.argmax(axis=1)

print("test macro F1:", round(f1_score(te["label"], preds, average="macro"), 3))
print(classification_report(te["label"], preds,
                            target_names=[id2label[i] for i in range(num_labels)]))
print("STEP 11 DONE")


# =============================================================================
# STEP 12: Predict a new text
# =============================================================================
# WHAT  Use the trained model like a real detector.
# TODO  text = "write any sentence here"
#       enc_t = tok(text, return_tensors="pt", truncation=True, max_length=256)
#       probs = torch.softmax(model(**enc_t).logits, dim=-1)
#       print({id2label[i]: round(p.item(), 3) for i, p in enumerate(probs[0])})
# CHECK two probabilities that add up to 1
# ASK   Is a high probability always a correct prediction? (calibration)





# ANSWER A high probability is not always a correct prediction: the model can be
#        confidently wrong. Whether the probabilities match reality is called calibration.

model.eval()
device = model.device                      # the Trainer may have moved the model to the Mac GPU (mps)

def predict(text):
    enc_t = tok(text, return_tensors="pt", truncation=True, max_length=256).to(device)
    with torch.no_grad():
        probs = torch.softmax(model(**enc_t).logits, dim=-1)[0]
    return {id2label[i]: round(p.item(), 3) for i, p in enumerate(probs)}

# 1) a sentence you write yourself
print(predict("I went to the market yesterday and forgot my wallet, so I had to walk back home."))

# 2) two real test texts: one human, one gpt, with their true label
for lab in [id2label[i] for i in range(num_labels)]:
    row = te[te["author"] == lab].iloc[0]
    print("true:", lab, "| predicted:", predict(row["sample"]))
print("STEP 12 DONE")


# =============================================================================
# STEP 13 (optional): Save and load
# =============================================================================
# TODO  trainer.save_model("tmp_ft/best"); tok.save_pretrained("tmp_ft/best")
#       model2 = AutoModelForSequenceClassification.from_pretrained("tmp_ft/best")
# CHECK model2 gives the same prediction as model in step 12
# NOTE  tmp_ft/ is not for git. Delete it afterwards: rm -r tmp_ft





# save the best model and the tokenizer in one folder
trainer.save_model("tmp_ft/best")
tok.save_pretrained("tmp_ft/best")

# load it again, like a new program would do
model2 = BertForSequenceClassification.from_pretrained("tmp_ft/best").to(device)
model2.eval()

text = te["sample"].iloc[0]
enc_t = tok(text, return_tensors="pt", truncation=True, max_length=256).to(device)
with torch.no_grad():
    p1 = torch.softmax(model(**enc_t).logits, dim=-1)[0]
    p2 = torch.softmax(model2(**enc_t).logits, dim=-1)[0]
print("original model:", p1.tolist())
print("loaded model:  ", p2.tolist())
print("same prediction:", torch.allclose(p1, p2, atol=1e-5))
print(model2.config.id2label)              # the label names are saved with the model
print("STEP 13 DONE")


# =============================================================================
# INTERVIEW SUMMARY: write it in your own words when you are done
# =============================================================================
# 1. What is fine-tuning, in two sentences?
#
# 2. The steps from raw text to a prediction:
#
# 3. What is learned, and how (loss, gradient, optimizer)?
#
# 4. Fine-tuning vs. the statistical method (log-likelihood + logistic regression):
#    what is trained, what goes into the classifier, cost, results in our project?
#
# 5. One thing that surprised you:
