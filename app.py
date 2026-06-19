import os
import streamlit as st
import pandas    as pd
import numpy     as np

# Auto-generate data & train model if first run
if not os.path.exists("data/reviews.csv"):
    import generate_data

if not os.path.exists("models/vectorizer.pkl"):
    from trainer import SentimentTrainer
    t = SentimentTrainer()
    t.load_and_prepare().vectorize()
    t.train_logistic_regression().train_naive_bayes()
    t.evaluate()
    t.save_models()

from predictor  import SentimentPredictor
from visualiser import SentimentVisualiser
from trainer    import SentimentTrainer


# ══════════════════════════════════════════════════════════
#  PAGE CONFIG
# ══════════════════════════════════════════════════════════

st.set_page_config(
    page_title = "🎭 Sentiment Analyser",
    page_icon  = "🎭",
    layout     = "wide",
    initial_sidebar_state = "expanded",
)

st.markdown("""
<style>
    .sentiment-positive { color: #2ecc71; font-size: 2rem; font-weight: bold; }
    .sentiment-negative { color: #e74c3c; font-size: 2rem; font-weight: bold; }
    .sentiment-neutral  { color: #f39c12; font-size: 2rem; font-weight: bold; }
</style>
""", unsafe_allow_html=True)

EMOJI = {"positive": "😊", "negative": "😞", "neutral": "😐"}
COLOR = {"positive": "#2ecc71", "negative": "#e74c3c", "neutral": "#f39c12"}


# ══════════════════════════════════════════════════════════
#  CACHED LOADERS
# ══════════════════════════════════════════════════════════

@st.cache_data
def load_dataset():
    return pd.read_csv("data/reviews.csv")

@st.cache_resource
def load_predictor(model_name):
    return SentimentPredictor(model_name)

@st.cache_resource
def load_trainer():
    trainer = SentimentTrainer()
    trainer.load_and_prepare().vectorize()
    trainer.train_logistic_regression().train_naive_bayes()
    trainer.evaluate()
    return trainer

def safe_get(row, col):
    """Safely get a value from a row by column name — fixes pandas MultiIndex issues."""
    try:
        return row[col]
    except KeyError:
        try:
            idx = list(row.index).index(col)
            return row.iloc[idx]
        except (ValueError, IndexError):
            return ""


# ══════════════════════════════════════════════════════════
#  SIDEBAR
# ══════════════════════════════════════════════════════════

with st.sidebar:
    st.title("🎭 Sentiment Analyser")
    st.markdown("*NLP + Machine Learning*")
    st.markdown("---")

    page = st.radio(
        "📍 Navigate",
        ["🏠 Home", "🔍 Analyser", "📊 Insights", "🤖 Model Info"],
    )

    st.markdown("---")
    st.subheader("⚙️ Settings")

    model_choice = st.selectbox(
        "🤖 Active Model",
        ["Logistic Regression", "Naive Bayes"],
    )

    st.markdown("---")
    df_sidebar = load_dataset()
    counts     = df_sidebar["sentiment"].value_counts()
    st.caption("**Dataset:**")
    st.caption(f"😊 Positive: {counts.get('positive', 0)}")
    st.caption(f"😞 Negative: {counts.get('negative', 0)}")
    st.caption(f"😐 Neutral : {counts.get('neutral',  0)}")


# Load shared resources
df        = load_dataset()
predictor = load_predictor(model_choice)
vis       = SentimentVisualiser(df)


# ══════════════════════════════════════════════════════════
#  PAGE 1: HOME
# ══════════════════════════════════════════════════════════

if page == "🏠 Home":

    st.title("🎭 Sentiment Analyser")
    st.markdown("#### Classify text as Positive 😊 · Negative 😞 · Neutral 😐 using NLP + ML")
    st.markdown("---")

    # KPI Cards
    col1, col2, col3, col4 = st.columns(4)
    counts = df["sentiment"].value_counts()
    with col1:
        st.metric("📝 Total Reviews", len(df))
    with col2:
        st.metric("😊 Positive", counts.get("positive", 0),
                  f"{counts.get('positive', 0)/len(df)*100:.0f}%")
    with col3:
        st.metric("😞 Negative", counts.get("negative", 0),
                  f"{counts.get('negative', 0)/len(df)*100:.0f}%")
    with col4:
        st.metric("😐 Neutral", counts.get("neutral", 0),
                  f"{counts.get('neutral', 0)/len(df)*100:.0f}%")

    st.markdown("---")

    # Charts
    col_left, col_right = st.columns(2)
    with col_left:
        st.plotly_chart(vis.sentiment_distribution(), use_container_width=True)
    with col_right:
        st.plotly_chart(vis.rating_vs_sentiment(), use_container_width=True)

    # ── Sample reviews — FIXED: no groupby, direct filtering ──
    st.markdown("---")
    st.subheader("📋 Sample Reviews")

    samples = []
    for sent in ["positive", "negative", "neutral"]:
        subset = df[df["sentiment"] == sent].copy()
        if len(subset) > 0:
            samples.append(subset.sample(min(3, len(subset)), random_state=42))

    if samples:
        sample_df = pd.concat(samples, ignore_index=True)

        for i in range(len(sample_df)):
            # Access by column position to avoid any index issues
            sentiment = str(sample_df["sentiment"].iloc[i])
            review    = str(sample_df["review"].iloc[i])
            category  = str(sample_df["category"].iloc[i])
            rating    = sample_df["rating"].iloc[i]

            emoji = EMOJI.get(sentiment, "❓")
            color = COLOR.get(sentiment, "gray")

            st.markdown(
                f'<div style="border-left: 4px solid {color}; padding: 0.5rem 1rem; '
                f'margin: 0.4rem 0; border-radius: 4px;">'
                f'<b>{emoji} {sentiment.capitalize()}</b> '
                f'<span style="color:gray; font-size:0.85rem">'
                f'({category} · ⭐{rating})</span>'
                f'<br>{review}</div>',
                unsafe_allow_html=True,
            )


# ══════════════════════════════════════════════════════════
#  PAGE 2: ANALYSER
# ══════════════════════════════════════════════════════════

elif page == "🔍 Analyser":

    st.title("🔍 Live Sentiment Analyser")
    st.markdown("Type or paste any text below — get instant ML predictions!")
    st.markdown("---")

    tab1, tab2 = st.tabs(["✍️ Single Text", "📦 Batch Analysis"])

    with tab1:
        user_text = st.text_area(
            "Enter text to analyse:",
            placeholder="e.g. This was absolutely fantastic! I loved every minute of it.",
            height=120,
        )

        col1, col2 = st.columns([1, 4])
        with col1:
            analyse_btn = st.button("🔍 Analyse", type="primary", use_container_width=True)
        with col2:
            st.markdown("**Quick examples:**")
            ex1, ex2, ex3 = st.columns(3)
            with ex1:
                if st.button("😊 Positive"):
                    user_text = "This was absolutely fantastic! I loved every minute of it."
            with ex2:
                if st.button("😞 Negative"):
                    user_text = "Terrible experience. Completely disappointed."
            with ex3:
                if st.button("😐 Neutral"):
                    user_text = "It was okay. Nothing special but did the job."

        if analyse_btn and user_text:
            with st.spinner("Analysing..."):
                result = predictor.analyse_text_details(user_text)

            if "error" not in result:
                st.markdown("---")

                sentiment = str(result["sentiment"])
                emoji     = EMOJI.get(sentiment, "❓")
                color     = COLOR.get(sentiment, "gray")

                res1, res2, res3 = st.columns([2, 2, 2])

                with res1:
                    st.markdown(
                        f'<div style="text-align:center; padding:1.5rem; '
                        f'border: 2px solid {color}; border-radius:12px;">'
                        f'<div style="font-size:3rem">{emoji}</div>'
                        f'<div style="color:{color}; font-size:1.5rem; font-weight:bold">'
                        f'{sentiment.upper()}</div></div>',
                        unsafe_allow_html=True,
                    )

                with res2:
                    st.plotly_chart(
                        vis.confidence_gauge(result["confidence"], sentiment),
                        use_container_width=True,
                    )

                with res3:
                    st.markdown("**📊 All Scores:**")
                    for cls, score in result["scores"].items():
                        bar_pct = int(score * 100)
                        c = COLOR.get(cls, "gray")
                        st.markdown(
                            f'<div style="margin:4px 0">'
                            f'<span style="display:inline-block;width:80px">{cls}</span>'
                            f'<div style="display:inline-block;background:{c};'
                            f'width:{bar_pct*2}px;height:18px;border-radius:4px;'
                            f'vertical-align:middle"></div>'
                            f' <b>{score*100:.1f}%</b></div>',
                            unsafe_allow_html=True,
                        )

                st.markdown("---")
                det1, det2 = st.columns(2)

                with det1:
                    st.markdown("**🔤 Cleaned tokens:**")
                    tokens = result.get("tokens", [])
                    if tokens:
                        token_html = " ".join([
                            f'<span style="background:#D3D3D3;padding:2px 8px;'
                            f'border-radius:12px;margin:2px;display:inline-block">{t}</span>'
                            for t in tokens
                        ])
                        st.markdown(token_html, unsafe_allow_html=True)

                with det2:
                    st.markdown("**📋 Analysis details:**")
                    st.markdown(f"- **Words in input:** {result.get('word_count', 0)}")
                    st.markdown(f"- **Tokens after cleaning:** {result.get('token_count', 0)}")
                    st.markdown(f"- **Confidence level:** {result.get('confidence_label', '')}")
                    st.markdown(f"- **Model used:** {result.get('model_used', '')}")
            else:
                st.warning(f"⚠️ {result['error']}")

    with tab2:
        st.markdown("Enter one review per line:")
        batch_text = st.text_area(
            "Paste multiple texts (one per line):",
            height=200,
            placeholder="This was amazing!\nTerrible product.\nIt was okay I guess.",
        )

        if st.button("📦 Analyse All", type="primary"):
            lines = [l.strip() for l in batch_text.split("\n") if l.strip()]
            if lines:
                with st.spinner(f"Analysing {len(lines)} texts..."):
                    batch_df = predictor.predict_batch(lines)

                st.success(f"✅ Analysed {len(batch_df)} reviews!")

                b_counts = batch_df["sentiment"].value_counts()
                bc1, bc2, bc3 = st.columns(3)
                bc1.metric("😊 Positive", b_counts.get("positive", 0))
                bc2.metric("😞 Negative", b_counts.get("negative", 0))
                bc3.metric("😐 Neutral",  b_counts.get("neutral",  0))

                st.plotly_chart(
                    vis.confidence_distribution(batch_df),
                    use_container_width=True,
                )

                st.dataframe(batch_df, use_container_width=True, hide_index=True)

                csv = batch_df.to_csv(index=False)
                st.download_button(
                    label     = "⬇️ Download Results CSV",
                    data      = csv,
                    file_name = "sentiment_results.csv",
                    mime      = "text/csv",
                )
            else:
                st.warning("Please enter at least one line of text.")


# ══════════════════════════════════════════════════════════
#  PAGE 3: INSIGHTS
# ══════════════════════════════════════════════════════════

elif page == "📊 Insights":

    st.title("📊 Data Insights")
    st.markdown("---")

    tab1, tab2, tab3 = st.tabs(["📈 Charts", "☁️ Word Clouds", "🔤 Top Words"])

    with tab1:
        col1, col2 = st.columns(2)
        with col1:
            st.plotly_chart(vis.review_length_chart(),      use_container_width=True)
        with col2:
            st.plotly_chart(vis.category_sentiment_chart(), use_container_width=True)
        st.plotly_chart(vis.sentiment_distribution(), use_container_width=True)

    with tab2:
        st.subheader("☁️ Word Clouds by Sentiment")
        st.caption("Bigger word = appears more often in that sentiment's reviews")

        wc_choice = st.radio(
            "Choose sentiment:",
            ["positive", "negative", "neutral", "all"],
            horizontal=True,
        )

        with st.spinner("Generating word cloud..."):
            sentiment_param = None if wc_choice == "all" else wc_choice
            wc_b64 = vis.wordcloud_figure(sentiment_param)

        if wc_b64:
            st.markdown(
                f'<img src="data:image/png;base64,{wc_b64}" '
                f'style="width:100%; border-radius:8px;">',
                unsafe_allow_html=True,
            )

    with tab3:
        st.subheader("🔤 Most Common Words per Sentiment")
        tw1, tw2, tw3 = st.columns(3)
        with tw1:
            st.plotly_chart(vis.top_words_chart("positive", n=12), use_container_width=True)
        with tw2:
            st.plotly_chart(vis.top_words_chart("negative", n=12), use_container_width=True)
        with tw3:
            st.plotly_chart(vis.top_words_chart("neutral",  n=12), use_container_width=True)


# ══════════════════════════════════════════════════════════
#  PAGE 4: MODEL INFO
# ══════════════════════════════════════════════════════════

elif page == "🤖 Model Info":

    st.title("🤖 How the ML Works")
    st.markdown("---")

    tab1, tab2, tab3 = st.tabs(["📊 Evaluation", "🧩 Confusion Matrix", "📖 Explanation"])

    with tab1:
        st.subheader("📊 Model Evaluation Results")

        with st.spinner("Loading evaluation results..."):
            trainer = load_trainer()

        metrics_data = {
            name: {k: v for k, v in res.items() if k != "y_pred"}
            for name, res in trainer.results.items()
        }
        st.plotly_chart(
            vis.model_comparison_chart(metrics_data),
            use_container_width=True,
        )

        rows = []
        for name, res in trainer.results.items():
            rows.append({
                "Model"    : name,
                "Accuracy" : f"{res['accuracy']*100:.1f}%",
                "Precision": f"{res['precision']*100:.1f}%",
                "Recall"   : f"{res['recall']*100:.1f}%",
                "F1 Score" : f"{res['f1']*100:.1f}%",
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        st.markdown("---")
        st.subheader("🔍 Most Influential Words (Logistic Regression)")
        features = trainer.get_top_features("Logistic Regression", n=10)

        fc1, fc2, fc3 = st.columns(3)
        for col, sentiment in zip([fc1, fc2, fc3], ["positive", "negative", "neutral"]):
            with col:
                words = features.get(sentiment, [])
                color = COLOR.get(sentiment, "gray")
                st.markdown(f"**{sentiment.capitalize()} words:**")
                for word, weight in words[:8]:
                    st.markdown(
                        f'<span style="background:{color}22; color:{color}; '
                        f'padding:2px 8px; border-radius:8px; margin:2px; '
                        f'display:inline-block; font-size:0.85rem">'
                        f'{word} ({weight:.2f})</span>',
                        unsafe_allow_html=True,
                    )
                st.markdown("")

    with tab2:
        st.subheader("🧩 Confusion Matrix")
        st.caption("Shows where the model gets confused between classes.")

        selected_model = st.selectbox("Choose model:", list(trainer.results.keys()))
        cm, labels     = trainer.get_confusion_matrix(selected_model)
        st.plotly_chart(
            vis.confusion_matrix_chart(cm, labels),
            use_container_width=True,
        )

        st.markdown("**How to read this:**")
        st.markdown("- **Diagonal** = correct predictions ✅")
        st.markdown("- **Off-diagonal** = mistakes — what the model confused ❌")
        st.markdown("- **Neutral** is hardest — it's genuinely ambiguous!")

    with tab3:
        st.subheader("📖 How It Works — Step by Step")

        steps = [
            ("1️⃣ Text Input",
             "You provide raw text: *'This was AMAZING!!! I loved it sooooo much!!!'*"),
            ("2️⃣ Preprocessing (NLTK)",
             "Clean → lowercase → remove punctuation → tokenise → "
             "remove stopwords → lemmatise\n\nResult: `['amaz', 'love', 'much']`"),
            ("3️⃣ TF-IDF Vectorisation",
             "Convert tokens to numbers. Each word gets a score based on how "
             "often it appears here vs all texts.\n\nResult: `[0.0, 0.82, 0.0, 0.61, ...]`"),
            ("4️⃣ Classification",
             "The model multiplies each word's score by its learned weight:\n\n"
             "`'amazing' × 3.2 + 'love' × 2.8 + ... = positive score`"),
            ("5️⃣ Probability Output",
             "Logistic Regression converts scores to probabilities:\n\n"
             "`positive: 92% | negative: 5% | neutral: 3%`"),
            ("6️⃣ Final Prediction",
             "The highest probability wins: **😊 POSITIVE (92% confidence)**"),
        ]

        for title, body in steps:
            with st.expander(title, expanded=False):
                st.markdown(body)

        st.markdown("---")
        st.info(
            "**Why this matters for AI Engineering:**\n\n"
            "This pipeline is used by real companies for:\n"
            "- 📧 Email spam detection\n"
            "- 🛒 Product review monitoring\n"
            "- 📱 Social media sentiment tracking\n"
            "- 🎧 Customer support ticket routing\n"
            "- 📰 News article classification"
        )
