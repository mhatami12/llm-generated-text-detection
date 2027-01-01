import pandas as pd


def load_split(path, column="author"):
    """Read one CSV file. Returns the table, the texts and the authors."""
    df = pd.read_csv(path, keep_default_na=False)
    df = df.rename(columns={"Sample": "sample", "Author": "author"})
    return df, df["sample"].astype(str).tolist(), df[column].astype(str).tolist()


def load_data(train_path, test_path, column="author"):
    train_df, train_texts, train_labels = load_split(train_path, column)
    test_df, test_texts, test_labels = load_split(test_path, column)
    data = {
        "train": {"text": train_texts, "label": train_labels},
        "test": {"text": test_texts, "label": test_labels},
    }
    return data, train_df, test_df


def keep_rows(df, tags=None, min_words=None, dedup=False, test_df=None):
    keep = pd.Series(True, index=df.index)
    if tags:
        if "domain" not in df:
            raise ValueError("--tags needs a 'domain' column in the data")
        keep &= df["domain"].isin(tags)
    if min_words:
        keep &= df["sample"].astype(str).str.split().str.len() >= min_words
    if dedup:
        text = df["sample"].astype(str).str.strip().str.casefold()
        # only among the rows that are still used (e.g. inside the chosen domain)
        first = ~text[keep].duplicated(keep="first")
        keep &= first.reindex(df.index, fill_value=False)
        if test_df is not None:
            keep &= ~text.isin(set(test_df["sample"].astype(str).str.strip().str.casefold()))
    return keep.tolist()


def summary(df, name, column="author"):
    """Print how many texts per author (and per domain) are used."""
    print(f"\n{name}: {len(df)} texts")
    if "domain" in df:
        print(pd.crosstab(df[column], df["domain"], margins=True).to_string())
    else:
        print(df[column].value_counts().to_string())
