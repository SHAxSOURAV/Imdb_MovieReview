"""Streamlit web application for IMDB Movie Review Sentiment Analysis."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.predict import load_bundle, predict_batch, predict_sentiment

st.set_page_config(
    page_title="IMDB Movie Review Sentiment",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

SAMPLE_REVIEWS = {
    "Positive Example": (
        "This movie was fantastic! The acting was brilliant, the story kept me engaged from start to finish, "
        "and the cinematography looked stunning."
    ),
    "Negative Example": (
        "What a terrible waste of time. The plot made no sense, the dialogue was boring, "
        "and the ending was deeply disappointing."
    ),
    "Rare Words Test": (
        "An astonishingly unforgettable masterpiece! Supercalifragilistic pacing, dazzling visuals, "
        "and genuinely heartwarming performances."
    ),
}


@st.cache_resource(show_spinner="Loading SimpleRNN model & IMDB vocabulary...")
def get_bundle() -> dict:
    return load_bundle()


def _set_review(text: str) -> None:
    st.session_state["review_input"] = text
    st.session_state["last_sentiment"] = None


def _template_csv() -> bytes:
    return pd.DataFrame([{"review": text} for text in SAMPLE_REVIEWS.values()]).to_csv(index=False).encode("utf-8")


def main() -> None:
    try:
        bundle = get_bundle()
    except Exception as exc:
        st.error(f"Failed to load model: {exc}")
        st.stop()

    st.session_state.setdefault("review_input", SAMPLE_REVIEWS["Positive Example"])
    st.session_state.setdefault("last_sentiment", None)

    with st.sidebar:
        st.header("Model Info")
        mode_text = "Native Keras (`.keras`)" if bundle["mode"] == "keras" else "Legacy HDF5 (`.h5`)"
        st.caption(f"**Artifact mode:** {mode_text}")
        c1, c2 = st.columns(2)
        c1.metric("Vocab Cap", f"{bundle['max_features']:,}")
        c2.metric("Max Length", f"{bundle['max_len']} tokens")

        metrics = bundle.get("metrics")
        if metrics:
            st.caption(f"Test Accuracy: **{metrics['test_accuracy'] * 100:.2f}%**")
        else:
            st.caption("Recorded notebook val accuracy: **~81.6%** (Epoch 8).")

        st.divider()
        threshold = st.slider("Positive cutoff", min_value=0.10, max_value=0.90, value=0.50, step=0.05)

        st.divider()
        st.subheader("Sample Reviews")
        for label, text in SAMPLE_REVIEWS.items():
            if st.button(f"Load {label}", use_container_width=True):
                _set_review(text)
                st.rerun()

    st.title("IMDB Movie Review Sentiment Analysis")
    st.markdown(
        "Classify movie reviews as **Positive** or **Negative** using a **SimpleRNN** trained on the Keras IMDB dataset. "
        "Rare/unknown words are safely clamped to the OOV token so the app never crashes on unseen vocabulary."
    )

    tab_single, tab_batch = st.tabs(["Single Review", "Batch CSV Scoring"])

    with tab_single:
        col_in, col_out = st.columns([1.3, 1.0], gap="large")
        with col_in:
            review_text = st.text_area(
                "Enter your movie review:",
                key="review_input",
                height=180,
                placeholder="Write a movie review here...",
            )
            if st.button("Classify Sentiment", type="primary", use_container_width=True):
                try:
                    st.session_state["last_sentiment"] = predict_sentiment(
                        review_text,
                        bundle,
                        threshold=threshold,
                    )
                except Exception as exc:
                    st.warning(str(exc))

        with col_out:
            st.subheader("Prediction Result")
            res = st.session_state.get("last_sentiment")
            if res is None:
                st.info("Enter a review on the left and click **Classify Sentiment**.")
            else:
                if res["is_positive"]:
                    st.success(f"**{res['sentiment']} Review**")
                else:
                    st.error(f"**{res['sentiment']} Review**")

                m1, m2 = st.columns(2)
                m1.metric("Positive Score", f"{res['score_pct']:.1f}%")
                m2.metric("Confidence", f"{res['confidence_pct']:.1f}%")

                st.progress(res["score"])
                st.caption(
                    f"Tokens: **{res['total_tokens']}** total · "
                    f"**{res['known_tokens']}** recognized · "
                    f"**{res['unknown_tokens']}** mapped to OOV"
                )
                if res["truncated_tokens"] > 0:
                    st.caption(f"Note: kept the last {bundle['max_len']} tokens ({res['truncated_tokens']} truncated).")

    with tab_batch:
        st.subheader("Batch CSV Scoring")
        st.markdown("Upload a CSV with a `review` column.")
        st.download_button(
            "Download Sample CSV Template",
            data=_template_csv(),
            file_name="sample_reviews.csv",
            mime="text/csv",
        )
        uploaded = st.file_uploader("Upload CSV", type=["csv"])
        if uploaded is not None:
            try:
                df_in = pd.read_csv(uploaded)
                scored = predict_batch(df_in, bundle, column="review", threshold=threshold)
            except Exception as exc:
                st.error(f"Could not score CSV: {exc}")
            else:
                pos_count = int((scored["prediction"] == "Positive").sum())
                k1, k2, k3 = st.columns(3)
                k1.metric("Total Reviews", f"{len(scored):,}")
                k2.metric("Positive", f"{pos_count:,}")
                k3.metric("Avg Score", f"{scored['positive_pct'].mean():.1f}%")
                st.dataframe(scored, use_container_width=True)
                st.download_button(
                    "Download Predictions CSV",
                    data=scored.to_csv(index=False).encode("utf-8"),
                    file_name="imdb_predictions.csv",
                    mime="text/csv",
                    type="primary",
                )


if __name__ == "__main__":
    main()
