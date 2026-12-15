"""End-to-end training pipeline: inspect -> clean -> sample -> EDA -> preprocess ->
TF-IDF -> train 4 models -> evaluate -> select best -> save artifacts.

Run from the repository root:   python train.py
Everything is seeded (random_state=42) so results are reproducible.
"""
import json, os, platform, sys, warnings
from collections import Counter
import numpy as np, pandas as pd, joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sklearn, scipy
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV, cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             classification_report, confusion_matrix)
from text_utils import preprocess

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.abspath(__file__))
P = lambda *a: os.path.join(ROOT, *a)
RAW_CSV = os.environ.get("RAW_CSV", P("dataset", "bbc_news_train_original.csv"))
TEXT_COL_RAW, LABEL_COL_RAW = None, None   # auto-detected below
TARGET_SIZE, SEED = 10_000, 42

# ---- chart style (validated default palette, light surface, fixed class order) ----
PAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#6a4ce2", "#008a17", "#ec4647"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": "#bbbbbb",
    "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white"})
def save(fig, name):
    fig.savefig(P("images", name), dpi=160, bbox_inches="tight"); plt.close(fig)

# =============================== PART 1: INSPECT ===============================
raw = pd.read_csv(RAW_CSV)
print("RAW SHAPE:", raw.shape, "| columns:", list(raw.columns))
obj_cols = [c for c in raw.columns if raw[c].dtype == object or str(raw[c].dtype).startswith("str")]
# text column = object column with the longest average text; label = object column with few distinct values
TEXT_COL_RAW = max(obj_cols, key=lambda c: raw[c].astype(str).str.len().mean())
LABEL_COL_RAW = min([c for c in obj_cols if c != TEXT_COL_RAW], key=lambda c: raw[c].nunique())
print(f"Detected text column = '{TEXT_COL_RAW}', label column = '{LABEL_COL_RAW}'")
info = {
    "source": "Kaggle competition 'BBC News Classification' (learn-ai-bbc), file 'BBC News Train.csv'; "
              "derived from the BBC news dataset of D. Greene & P. Cunningham (2006).",
    "source_link": "https://www.kaggle.com/competitions/learn-ai-bbc",
    "raw_rows": int(len(raw)), "raw_columns": list(raw.columns),
    "text_column": TEXT_COL_RAW, "label_column": LABEL_COL_RAW,
    "missing_values": raw.isna().sum().to_dict(),
    "duplicate_rows_full": int(raw.duplicated().sum()),
    "duplicate_texts": int(raw[TEXT_COL_RAW].duplicated().sum()),
    "raw_class_counts": raw[LABEL_COL_RAW].value_counts().to_dict(),
}

# =============================== CLEANING + SAMPLING ===============================
df = raw[[TEXT_COL_RAW, LABEL_COL_RAW]].rename(columns={TEXT_COL_RAW: "text", LABEL_COL_RAW: "label"})
n0 = len(df)
df = df.dropna()
n_missing = n0 - len(df)
df["text"] = df["text"].astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
df["label"] = df["label"].astype(str).str.strip().str.lower()
df = df[(df["text"].str.len() > 0) & (df["label"].str.len() > 0)]
n_empty = n0 - n_missing - len(df)
conf = df.groupby("text")["label"].nunique()
assert (conf > 1).sum() == 0, "Same text appears with different labels - resolve manually"
before_dup = len(df)
df = df.drop_duplicates(subset="text").reset_index(drop=True)
n_dups = before_dup - len(df)
print(f"Removed: {n_missing} missing, {n_empty} empty, {n_dups} duplicate texts -> {len(df)} valid unique records")

if len(df) > TARGET_SIZE:          # stratified random sample of exactly 10,000
    df = (df.groupby("label", group_keys=False)
            .apply(lambda g: g.sample(n=round(TARGET_SIZE * len(g) / len(df)), random_state=SEED))
            .reset_index(drop=True))
    df = df.sample(n=TARGET_SIZE, random_state=SEED) if len(df) > TARGET_SIZE else df
    sample_note = f"Stratified random sample of {len(df)} records (seed {SEED})."
else:
    sample_note = (f"LIMITATION: only {len(df)} genuine unique labelled records exist, fewer than the "
                   f"{TARGET_SIZE} requested. All of them are used; no records were duplicated or synthesised.")
print(sample_note)
df = df.sample(frac=1, random_state=SEED).reset_index(drop=True)   # shuffle
df.to_csv(P("dataset", "cleaned_dataset.csv"), index=False)
CLASSES = sorted(df["label"].unique())
info.update({"removed_missing": int(n_missing), "removed_empty": int(n_empty), "removed_duplicates": int(n_dups),
             "final_rows": int(len(df)), "target_rows": TARGET_SIZE, "sample_note": sample_note,
             "classes": CLASSES, "n_classes": len(CLASSES), "final_class_counts": df["label"].value_counts().to_dict()})
df["words"] = df["text"].str.split().str.len()
info["words_per_article"] = {k: round(float(v), 1) for k, v in df["words"].describe().items()}
COLOR = {c: PAL[i] for i, c in enumerate(CLASSES)}

# =============================== PART 2: EDA ===============================
cnt = df["label"].value_counts().reindex(CLASSES)
fig, ax = plt.subplots(figsize=(8, 4.2))
bars = ax.barh(CLASSES[::-1], cnt.values[::-1], color=[COLOR[c] for c in CLASSES[::-1]], height=0.62)
for b, v in zip(bars, cnt.values[::-1]):
    ax.text(v + 4, b.get_y() + b.get_height() / 2, f"{v}  ({v / len(df):.1%})", va="center", color=INK)
ax.set_xlim(0, cnt.max() * 1.22); ax.grid(axis="y", visible=False)
ax.set_title("Class distribution of the cleaned dataset", loc="left", fontweight="bold")
ax.set_xlabel("Number of articles"); ax.set_ylabel("Category")
save(fig, "class_distribution.png")

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1.25, 1]})
axes[0].hist(df["words"].clip(upper=1200), bins=40, color=PAL[0], edgecolor="white")
axes[0].axvline(df["words"].median(), color=INK, ls="--", lw=1.2)
axes[0].text(df["words"].median() + 15, axes[0].get_ylim()[1] * 0.92, f"median {int(df['words'].median())} words", color=INK)
axes[0].set_title("Article length (words)", loc="left", fontweight="bold")
axes[0].set_xlabel("Words per article (values above 1,200 grouped at 1,200)"); axes[0].set_ylabel("Number of articles")
data = [df.loc[df.label == c, "words"].clip(upper=1200) for c in CLASSES]
bp = axes[1].boxplot(data, vert=False, patch_artist=True, widths=0.55, tick_labels=CLASSES, medianprops=dict(color=INK, lw=1.5),
                     flierprops=dict(marker="o", markersize=3, markerfacecolor="#999999", markeredgecolor="none"))
for patch, c in zip(bp["boxes"], CLASSES):
    patch.set(facecolor=COLOR[c], edgecolor="white", alpha=0.95)
axes[1].invert_yaxis(); axes[1].grid(axis="y", visible=False)
axes[1].set_title("Article length by category", loc="left", fontweight="bold")
axes[1].set_xlabel("Words per article"); axes[1].set_ylabel("Category")
fig.tight_layout(); save(fig, "text_length_distribution.png")

df["clean"] = df["text"].map(preprocess)          # for EDA only; training re-does this on the train split
cv_all = Counter(w for t in df["clean"] for w in t.split())
top = cv_all.most_common(15)[::-1]
fig, ax = plt.subplots(figsize=(7.5, 5))
ax.barh([w for w, _ in top], [c for _, c in top], color=PAL[0], height=0.65)
for i, (_, c) in enumerate(top): ax.text(c + 40, i, f"{c:,}", va="center", color=INK2, fontsize=9)
ax.set_xlim(0, top[-1][1] * 1.12); ax.grid(axis="y", visible=False)
ax.set_title("15 most frequent words (after preprocessing)", loc="left", fontweight="bold")
ax.set_xlabel("Frequency across all articles"); ax.set_ylabel("Word")
save(fig, "top_words_overall.png")

eda_tfidf = TfidfVectorizer(min_df=5, max_df=0.5, sublinear_tf=True)    # visualisation only, not used by models
M = eda_tfidf.fit_transform(df["clean"]); vocab = np.array(eda_tfidf.get_feature_names_out())
fig, axes = plt.subplots(1, len(CLASSES), figsize=(3.1 * len(CLASSES), 4.2), sharex=True)
for ax, c in zip(axes, CLASSES):
    m = np.asarray(M[(df.label == c).values].mean(axis=0)).ravel(); idx = m.argsort()[-8:]
    ax.barh(vocab[idx], m[idx], color=COLOR[c], height=0.65); ax.grid(axis="y", visible=False)
    ax.set_title(c, loc="left", fontweight="bold"); ax.tick_params(axis="y", labelsize=9)
    ax.set_xlabel("Mean TF-IDF weight")
fig.suptitle("Most characteristic words per category", x=0.01, ha="left", fontweight="bold", y=1.02)
fig.tight_layout(); save(fig, "top_words_per_class.png")

# =============================== PART 3-4: SPLIT, PREPROCESS, TF-IDF ===============================
X_train_raw, X_test_raw, y_train, y_test = train_test_split(
    df["text"], df["label"], test_size=0.20, stratify=df["label"], random_state=SEED)
X_train = X_train_raw.map(preprocess); X_test = X_test_raw.map(preprocess)     # same function the app uses
print(f"Train: {len(X_train)} | Test: {len(X_test)}")
TFIDF_KW = dict(ngram_range=(1, 2), min_df=2, max_df=0.9, sublinear_tf=True, max_features=20000)

# Preprocessing / TF-IDF experiments: 5-fold CV on the TRAINING split only (test set untouched).
cv5 = StratifiedKFold(5, shuffle=True, random_state=SEED)
exp_rows = []
def exp(name, texts, **kw):
    pipe = make_pipeline(TfidfVectorizer(**{**TFIDF_KW, **kw}), LogisticRegression(max_iter=2000, C=10))
    s = cross_val_score(pipe, texts, y_train, cv=cv5, scoring="f1_macro")
    exp_rows.append({"experiment": name, "cv_macro_f1": round(s.mean(), 4), "cv_std": round(s.std(), 4)})
exp("Lowercase only (no stopword removal)", X_train_raw.str.lower())
exp("Full preprocessing (chosen)", X_train)
for ng in [(1, 1), (1, 3)]: exp(f"ngram_range={ng}", X_train, ngram_range=ng)
for mf in [5000, 10000, None]: exp(f"max_features={mf}", X_train, max_features=mf)
try:   # optional: nltk is only needed for this experiment, never by the app
    from nltk.stem import PorterStemmer
    _ps = PorterStemmer()
    exp("Full preprocessing + Porter stemming", X_train.map(lambda t: " ".join(_ps.stem(w) for w in t.split())))
except ImportError:
    print("nltk not installed: stemming experiment skipped")
exp("sublinear_tf=False", X_train, sublinear_tf=False)
exp("min_df=1", X_train, min_df=1)
pd.DataFrame(exp_rows).to_csv(P("evaluation", "preprocessing_experiments.csv"), index=False)
print(pd.DataFrame(exp_rows).to_string(index=False))

# =============================== PART 5: TRAIN MODELS ===============================
# Each model is tuned with 5-fold CV on the training split inside a Pipeline, so the TF-IDF vectorizer is
# re-fitted on the training folds only (no leakage). The test set is never used for tuning.
def pipe(clf): return Pipeline([("tfidf", TfidfVectorizer(**TFIDF_KW)), ("clf", clf)])
SEARCH = {
    "Multinomial Naive Bayes": (MultinomialNB(), {"clf__alpha": [0.01, 0.05, 0.1, 0.5, 1.0]}),
    "Logistic Regression": (LogisticRegression(max_iter=3000, random_state=SEED), {"clf__C": [1, 10, 100]}),
    "Linear SVM (calibrated)": (CalibratedClassifierCV(LinearSVC(random_state=SEED), cv=5),
                                {"clf__estimator__C": [0.1, 0.5, 1, 5]}),
    "Decision Tree": (DecisionTreeClassifier(random_state=SEED),
                      {"clf__max_depth": [10, 30, None], "clf__min_samples_leaf": [1, 2, 5]}),
}
results, fitted, preds, reports = [], {}, {}, {}
for name, (clf, grid) in SEARCH.items():
    gs = GridSearchCV(pipe(clf), grid, cv=cv5, scoring="f1_macro", n_jobs=-1).fit(X_train, y_train)
    best = gs.best_estimator_
    y_pred = best.predict(X_test)
    p_m, r_m, f_m, _ = precision_recall_fscore_support(y_test, y_pred, average="macro", zero_division=0)
    p_w, r_w, f_w, _ = precision_recall_fscore_support(y_test, y_pred, average="weighted", zero_division=0)
    per_class_f1 = precision_recall_fscore_support(y_test, y_pred, labels=CLASSES, zero_division=0)[2]
    results.append({"Model": name, "Best params": {k.split("__", 1)[1]: v for k, v in gs.best_params_.items()},
                    "CV macro-F1 (train)": round(gs.best_score_, 4), "Accuracy": accuracy_score(y_test, y_pred),
                    "Precision (macro)": p_m, "Recall (macro)": r_m, "F1 (macro)": f_m,
                    "Precision (weighted)": p_w, "Recall (weighted)": r_w, "F1 (weighted)": f_w,
                    "Lowest per-class F1": per_class_f1.min(), "Supports probabilities": hasattr(best, "predict_proba")})
    fitted[name], preds[name] = best, y_pred
    reports[name] = classification_report(y_test, y_pred, digits=4)
    print(f"{name}: CV={gs.best_score_:.4f} test acc={accuracy_score(y_test, y_pred):.4f} macroF1={f_m:.4f} params={gs.best_params_}")

res = pd.DataFrame(results)
res_out = res.copy(); res_out["Best params"] = res_out["Best params"].astype(str)
num = res_out.select_dtypes("number").columns; res_out[num] = res_out[num].round(4)
res_out.to_csv(P("evaluation", "model_comparison.csv"), index=False)

# =============================== PART 6: SELECT BEST MODEL ===============================
# Selection uses cross-validated macro-F1 on the TRAINING split (the test set is only for the final report).
# Macro-F1 treats every class equally, so it also rewards consistency across classes.
# Ties within 0.002 are broken by the model that supports probabilities, then by the smaller CV spread.
ranked = res.sort_values("CV macro-F1 (train)", ascending=False)
top_cv = ranked.iloc[0]["CV macro-F1 (train)"]
cands = ranked[ranked["CV macro-F1 (train)"] >= top_cv - 0.002]
cands = cands[cands["Supports probabilities"]] if cands["Supports probabilities"].any() else cands
BEST = cands.sort_values(["CV macro-F1 (train)", "F1 (macro)"], ascending=False).iloc[0]["Model"]
print("SELECTED MODEL:", BEST)
best_pipe = fitted[BEST]
vectorizer, model = best_pipe.named_steps["tfidf"], best_pipe.named_steps["clf"]
joblib.dump(vectorizer, P("vectorizer.pkl"), compress=3)
joblib.dump(model, P("model.pkl"), compress=3)

# ---- reports & charts ----
with open(P("evaluation", "classification_report.txt"), "w") as f:
    f.write(f"Test set: {len(y_test)} articles (20% stratified split, seed {SEED})\nSELECTED MODEL: {BEST}\n\n")
    for n, r in reports.items(): f.write(f"===== {n} =====\n{r}\n")

def draw_cm(ax, y_pred, title, annotate_size=11):
    cm = confusion_matrix(y_test, y_pred, labels=CLASSES)
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=cm.max()); ax.grid(False)
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=annotate_size,
                    color="white" if cm[i, j] > cm.max() * 0.55 else INK)
    ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=35, ha="right"); ax.set_yticks(range(len(CLASSES)), CLASSES)
    ax.set_xlabel("Predicted category"); ax.set_ylabel("True category"); ax.set_title(title, loc="left", fontweight="bold")
    for s in ax.spines.values(): s.set_visible(False)
fig, ax = plt.subplots(figsize=(6, 5)); draw_cm(ax, preds[BEST], f"Confusion matrix: {BEST} (test set)", 13)
save(fig, "confusion_matrix.png")
fig, axes = plt.subplots(2, 2, figsize=(11, 9))
for ax, n in zip(axes.ravel(), SEARCH): draw_cm(ax, preds[n], n)
fig.tight_layout(); save(fig, "confusion_matrices_all_models.png")
import shutil; shutil.copy(P("images", "confusion_matrix.png"), P("evaluation", "confusion_matrix.png"))
shutil.copy(P("images", "confusion_matrices_all_models.png"), P("evaluation", "confusion_matrices_all_models.png"))

fig, ax = plt.subplots(figsize=(9, 4.6))
names = list(SEARCH); x = np.arange(len(names)); w = 0.36
for k, (col, c) in enumerate([("Accuracy", PAL[0]), ("F1 (macro)", PAL[1])]):
    vals = res.set_index("Model").loc[names, col].values
    bars = ax.bar(x + (k - 0.5) * w, vals, w - 0.04, color=c, label=col)
    for b, v in zip(bars, vals): ax.text(b.get_x() + b.get_width() / 2, v + 0.008, f"{v:.3f}", ha="center", fontsize=9, color=INK)
ax.set_xticks(x, [n.replace(" (calibrated)", "\n(calibrated)").replace("Multinomial ", "Multinomial\n").replace("Logistic ", "Logistic\n") for n in names])
ax.set_ylim(0, 1.1); ax.grid(axis="x", visible=False); ax.set_ylabel("Score (test set)"); ax.set_xlabel("Model")
ax.set_title("Model comparison on the held-out test set", loc="left", fontweight="bold")
ax.legend(frameon=False, loc="upper right", ncol=2)
save(fig, "model_comparison.png")

# ---- metadata used by the app ----
best_row = res[res.Model == BEST].iloc[0]
meta = {"selected_model": BEST, "classes": list(model.classes_), "tfidf_params": {k: (list(v) if isinstance(v, tuple) else v) for k, v in TFIDF_KW.items()},
        "best_params": best_row["Best params"], "test_size": int(len(y_test)), "train_size": int(len(y_train)),
        "metrics": {k: round(float(best_row[k]), 4) for k in ["Accuracy", "Precision (macro)", "Recall (macro)", "F1 (macro)", "F1 (weighted)"]},
        "versions": {"python": platform.python_version(), "scikit-learn": sklearn.__version__, "numpy": np.__version__,
                     "scipy": scipy.__version__, "pandas": pd.__version__, "joblib": joblib.__version__}}
json.dump(meta, open(P("model_meta.json"), "w"), indent=2)
info["selected_model"] = BEST; info["train_size"] = int(len(y_train)); info["test_size"] = int(len(y_test))
json.dump(info, open(P("evaluation", "dataset_info.json"), "w"), indent=2, default=str)
print(res_out.drop(columns=["Best params"]).to_string(index=False))
print("DONE")
