# BBC News Topic Classifier: NLP Multi-Class Text Classification

**Student:** Muhammad Wasif Zawar (FA24-BBD-053(A)) · COMSATS University Islamabad, Lahore Campus  
**Course project:** NLP Semester Project: Multiclass Text Classification and Deployment

| | |
|---|---|
| **Live app** | `<paste your Streamlit Community Cloud link here after deploying>` |
| **GitHub repo** | `<paste your repository link here>` |
| **Dataset source** | Kaggle, *BBC News Classification* (`learn-ai-bbc`): https://www.kaggle.com/competitions/learn-ai-bbc (original BBC data: D. Greene & P. Cunningham, ICML 2006) |

## What this project does
It classifies a news article into one of **5 categories**: `business`, `entertainment`, `politics`, `sport`, `tech`.
Text is cleaned, converted to numbers with **TF-IDF**, and classified by a trained machine-learning model. A Streamlit web app lets anyone paste text and see the predicted category with per-class probabilities.

## Dataset
* Input text column: **`Text`** (renamed `text`). Target column: **`Category`** (renamed `label`). `ArticleId` was dropped.
* Raw file: 1,490 rows, 5 classes, no missing values, **50 duplicate texts** (none with conflicting labels).
* After cleaning: **1,440 unique labelled articles**: sport 342, business 335, politics 266, entertainment 263, tech 234.
* **Size limitation (honest note):** the project brief asked for 10,000 records, but this dataset only contains 1,440 genuine unique labelled articles
  (the Kaggle test file has no labels). No data was duplicated or synthesised. `train.py` automatically draws a stratified random sample of exactly 10,000
  (seed 42) if you give it a larger dataset (`RAW_CSV=path/to/file.csv python train.py`, needs a text column and a label column).
  The teacher's minimum (≥ 500 samples, ≥ 3 classes) is satisfied.

## Method
1. **Preprocessing** (`text_utils.py`, shared by training and the app): lowercase → remove HTML/URLs → keep letters only → tokenise → remove stopwords **but keep negations** (not, no, never, nor...).
   Stemming/lemmatisation was tested and gave no gain, so it is not used.
2. **TF-IDF** (fitted on training data only): unigrams + bigrams, `min_df=2`, `max_df=0.9`, `sublinear_tf=True`, `max_features=20000`.
3. **Split:** 80% train (1,152) / 20% test (288), stratified, `random_state=42`.
4. **Models** (tuned with 5-fold CV on the training split only): Multinomial Naive Bayes, Logistic Regression, Linear SVM (probability-calibrated), Decision Tree.
5. **Selection:** highest cross-validated macro-F1 on the training split; the test set is only used for the final report.

## Results (held-out test set, 288 articles)
| Model | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) | F1 (weighted) |
|---|---|---|---|---|---|
| Multinomial Naive Bayes | 0.9792 | 0.9778 | 0.9785 | 0.9777 | 0.9792 |
| Logistic Regression | 0.9792 | 0.9786 | 0.9788 | 0.9782 | 0.9793 |
| **Linear SVM (calibrated), selected** | **0.9792** | **0.9786** | **0.9788** | **0.9782** | **0.9793** |
| Decision Tree | 0.7569 | 0.7524 | 0.7450 | 0.7450 | 0.7545 |

Three models are indistinguishable on this test set: each misclassifies exactly 6 of 288 articles (Logistic Regression and SVM have identical confusion matrices; 1 article = 0.35 points). The Linear SVM was chosen by the pre-set cross-validation rule.
The Decision Tree overfits the 20,000 sparse TF-IDF features. Full per-class reports: `evaluation/classification_report.txt`; confusion matrix: `evaluation/confusion_matrix.png`.
Because the test set is small, treat "about 98%" as the realistic level, not an exact value.

## Repository structure
```
├── app.py                  # Streamlit web app (loads model.pkl + vectorizer.pkl)
├── text_utils.py           # preprocessing shared by training and app
├── train.py                # full pipeline: clean → EDA → TF-IDF → 4 models → evaluate → save
├── model.pkl               # trained final model (calibrated Linear SVM)
├── vectorizer.pkl          # fitted TF-IDF vectorizer
├── model_meta.json         # class names, metrics, library versions
├── requirements.txt
├── .streamlit/config.toml
├── dataset/
│   ├── bbc_news_train_original.csv   # original Kaggle training file
│   └── cleaned_dataset.csv           # cleaned data (columns: text, label)
├── notebooks/NLP_Project.ipynb       # step-by-step notebook with outputs
├── evaluation/             # classification_report.txt, model_comparison.csv, confusion matrices, dataset_info.json
├── images/                 # EDA and evaluation charts
├── presentation/final_presentation.pptx
└── docs/                   # DEPLOYMENT_GUIDE.md, Viva_Preparation.docx
```

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py          # opens http://localhost:8501
python train.py               # (optional) retrain everything; regenerates model.pkl, charts, reports
```
Use the same scikit-learn version as in `requirements.txt` when loading `model.pkl`; otherwise re-run `python train.py` to regenerate the files.

## Deploy for free
See **`docs/DEPLOYMENT_GUIDE.md`** for the full beginner step-by-step guide (GitHub + Streamlit Community Cloud) and troubleshooting.

## Limitations
Only 1,440 articles; the news dates from 2004-05; the model always picks one of the five categories, even for off-topic text; short inputs are less reliable than full articles.
