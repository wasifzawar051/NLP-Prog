"""Streamlit app: BBC News multi-class text classifier.
Loads the SAVED model + TF-IDF vectorizer (no retraining) and applies the same
preprocessing function that was used in training (text_utils.preprocess)."""
import json, os
import altair as alt
import joblib
import pandas as pd
import streamlit as st
from text_utils import preprocess

BASE = os.path.dirname(os.path.abspath(__file__))
CLASS_COLORS = {"business": "#257de0", "entertainment": "#f47230", "politics": "#00b894",
                "sport": "#f2a600", "tech": "#ee7fac"}
EXAMPLES = {
    "Sport": "England completed a convincing victory in the second Test after their bowlers dismissed the "
             "visitors for 180, with the captain praising the team's fielding and the coach saying the squad "
             "is ready for the final match of the series.",
    "Business": "Shares in the airline fell sharply after the company reported a drop in quarterly profits and "
                "warned that rising fuel costs and weaker demand would hit revenues, prompting analysts to cut "
                "their forecasts for the full year.",
    "Politics": "The prime minister told MPs that the government would publish its new education bill before "
                "the election, while opposition parties accused ministers of failing to explain how the "
                "reforms would be funded.",
    "Tech": "The software firm has released a new version of its web browser with improved security features "
            "to protect users from online scams, and says broadband users should update their computers "
            "as soon as possible.",
    "Entertainment": "The film, which stars two Oscar-winning actors, topped the US box office in its opening "
                     "weekend, while the director said he hoped the soundtrack would also win a music award "
                     "later this year.",
}

st.set_page_config(page_title="BBC News Topic Classifier", page_icon="📰", layout="centered")
st.markdown("""
<style>
.block-container {padding-top: 2rem; max-width: 820px;}
.result-card {border-radius: 14px; padding: 1.2rem 1.5rem; margin: 0.5rem 0 1rem 0;
              background: var(--secondary-background-color); border-left: 8px solid var(--c);}
.result-card .label {font-size: 0.85rem; opacity: 0.7; text-transform: uppercase; letter-spacing: .06em;}
.result-card .cls {font-size: 2.2rem; font-weight: 700; line-height: 1.2; text-transform: capitalize;}
.result-card .conf {font-size: 1.05rem; opacity: 0.85;}
</style>""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading model...")
def load_artifacts():
    model = joblib.load(os.path.join(BASE, "model.pkl"))
    vectorizer = joblib.load(os.path.join(BASE, "vectorizer.pkl"))
    with open(os.path.join(BASE, "model_meta.json")) as f:
        meta = json.load(f)
    return model, vectorizer, meta


try:
    model, vectorizer, meta = load_artifacts()
except Exception as e:  # most common cause: scikit-learn version mismatch or missing file
    st.error("The trained model could not be loaded.")
    st.info("Check that `model.pkl`, `vectorizer.pkl` and `model_meta.json` are in the same folder as `app.py`, "
            "and that `requirements.txt` pins the same scikit-learn version used for training "
            "(see the README troubleshooting section).")
    st.exception(e)
    st.stop()

# ---------------- sidebar ----------------
with st.sidebar:
    st.header("About the model")
    st.write(f"**Classifier:** {meta['selected_model']}")
    st.write("**Features:** TF-IDF (unigrams + bigrams)")
    st.write(f"**Categories:** {', '.join(meta['classes'])}")
    m = meta["metrics"]
    st.write(f"**Test accuracy:** {m['Accuracy']:.1%}  \n**Macro F1:** {m['F1 (macro)']:.3f}")
    st.caption(f"Evaluated on {meta['test_size']} held-out articles. Trained on {meta['train_size']} BBC News articles.")
    st.caption("Probabilities are calibrated (CalibratedClassifierCV), so they can be read as confidence scores.")
    st.divider()
    st.caption("The model only knows these 5 BBC topics. Text about anything else is still forced into one of them.")

# ---------------- main ----------------
st.title("📰 BBC News Topic Classifier")
st.write("Paste a news article, headline or paragraph. The model predicts which of five BBC categories it "
         "belongs to: **business, entertainment, politics, sport or tech**.")

if "text" not in st.session_state:
    st.session_state["text"] = ""

def set_example(txt): st.session_state["text"] = txt
def clear_text(): st.session_state["text"] = ""

st.caption("Try an example:")
cols = st.columns(len(EXAMPLES))
for col, (name, txt) in zip(cols, EXAMPLES.items()):
    col.button(name, on_click=set_example, args=(txt,), width="stretch", key=f"ex_{name}")

st.text_area("News text", key="text", height=200,
             placeholder="Paste or type an English news article here...")
b1, b2, _ = st.columns([1, 1, 3])
predict = b1.button("Predict", type="primary", width="stretch")
b2.button("Clear", on_click=clear_text, width="stretch")

if predict:
    raw_text = st.session_state["text"].strip()
    if not raw_text:
        st.warning("Please enter some text first.")
    else:
        try:
            cleaned = preprocess(raw_text)                       # same function as training
            if len(cleaned.split()) < 3:
                st.warning("The text is too short (or contains mostly common words). "
                           "Please enter at least a full sentence.")
            else:
                X = vectorizer.transform([cleaned])              # saved TF-IDF vectorizer
                proba = model.predict_proba(X)[0]                # saved model
                order = proba.argsort()[::-1]
                top, conf = model.classes_[order[0]], proba[order[0]]
                color = CLASS_COLORS.get(top, "#257de0")
                st.markdown(
                    f"<div class='result-card' style='--c:{color}'><div class='label'>Predicted category</div>"
                    f"<div class='cls'>{top}</div><div class='conf'>Confidence: {conf:.1%}</div></div>",
                    unsafe_allow_html=True)
                if conf < 0.60:
                    st.info("Low confidence: the text may fit several categories or none of them well.")
                if len(raw_text.split()) < 20:
                    st.caption("Short inputs give less reliable predictions. The model was trained on full articles.")

                df = pd.DataFrame({"Category": model.classes_, "Probability": proba}).sort_values(
                    "Probability", ascending=False)
                chart = (alt.Chart(df).mark_bar(cornerRadiusEnd=4, size=22)
                         .encode(x=alt.X("Probability:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
                                 y=alt.Y("Category:N", sort=list(df["Category"]), title=None),
                                 color=alt.Color("Category:N", legend=None,
                                                 scale=alt.Scale(domain=list(CLASS_COLORS), range=list(CLASS_COLORS.values()))),
                                 tooltip=["Category", alt.Tooltip("Probability:Q", format=".1%")])
                         .properties(height=190))
                st.subheader("Probability for each category")
                st.altair_chart(chart, width="stretch")
                with st.expander("Show scores and the text the model actually saw"):
                    st.dataframe(df.assign(Probability=(df["Probability"] * 100).round(2).astype(str) + " %"),
                                 hide_index=True, width="stretch")
                    st.caption("After preprocessing (lowercase, punctuation removed, stopwords removed, negations kept):")
                    st.code(cleaned[:1500] + (" ..." if len(cleaned) > 1500 else ""), language=None)
        except Exception as e:
            st.error("Something went wrong while predicting. Please try different text.")
            st.exception(e)
