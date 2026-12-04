"""Demo: paste a food review -> predicted sentiment, probability, and the words that pushed it.

Run from the project root:  .venv/bin/streamlit run app/streamlit_app.py
Uses the models saved in models/ (Step 13). Nothing is retrained here.
"""
import pandas as pd
import streamlit as st

from reviews import predict

st.set_page_config(page_title="Food Review Sentiment", page_icon="🍽️", layout="centered")


@st.cache_resource
def load_models():
    pipe = predict.load_classical()
    cnn, vocab, cfg = predict.load_cnn()
    return pipe, cnn, vocab, cfg, predict.load_metadata()


pipe, cnn, vocab, cfg, meta = load_models()
thr_cl, thr_cnn = meta["classical"]["threshold"], meta["cnn"]["threshold"]

st.title("Food review sentiment")
st.write("Paste an English food review. The models predict whether it's a **negative** (1-2 star) "
         "or **positive** (4-5 star) review, from the text only.")

text = st.text_area("Review text", height=160,
                    placeholder="e.g. Not worth the money. The cookies arrived stale and broken.")

if st.button("Predict", type="primary"):
    if not text.strip():
        st.warning("Please paste a review first.")
    else:
        p_cl = float(predict.classical_proba(pipe, [text])[0])
        p_cnn = float(predict.cnn_proba(cnn, vocab, cfg, [text])[0])

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("TF-IDF + logistic regression")
            st.caption("Final model")
            st.metric("Prediction", "NEGATIVE" if p_cl >= thr_cl else "positive")
            st.write(f"P(negative) = **{p_cl:.3f}** (flagged if ≥ {thr_cl:.2f})")
        with col2:
            st.subheader("1D-CNN")
            st.caption("Neural net, for comparison")
            st.metric("Prediction", "NEGATIVE" if p_cnn >= thr_cnn else "positive")
            st.write(f"P(negative) = **{p_cnn:.3f}** (flagged if ≥ {thr_cnn:.2f})")

        st.subheader("Words that pushed the TF-IDF model")
        ex = predict.explain_classical(pipe, text, top_k=8)
        left, right = st.columns(2)
        with left:
            st.write("Toward **negative**")
            if ex["toward_negative"]:
                st.dataframe(pd.DataFrame(ex["toward_negative"], columns=["term", "push"]).round(2), hide_index=True)
            else:
                st.write("—")
        with right:
            st.write("Toward **positive**")
            if ex["toward_positive"]:
                df = pd.DataFrame(ex["toward_positive"], columns=["term", "push"])
                df["push"] = df["push"].abs()
                st.dataframe(df.round(2), hide_index=True)
            else:
                st.write("—")
        st.caption("Push = TF-IDF value × model weight for terms in this review. Words the model never saw "
                   "in training are ignored.")

with st.expander("About this model and its limits"):
    tm = meta["classical"]["test_metrics"]
    st.write(f"Test set (reviews from users never seen in training): F1 = {tm['f1']:.3f}, "
             f"precision = {tm['precision']:.3f}, recall = {tm['recall']:.3f}, PR-AUC = {tm['pr_auc']:.3f} "
             "for the negative class.")
    st.write("Trained on Amazon Fine Food Reviews (1999-2012), 3-star reviews removed. The label is the star "
             "rating, not true sentiment: mixed reviews, sarcasm, and complaints about price or shipping are "
             "common errors. Not for other domains or languages.")
