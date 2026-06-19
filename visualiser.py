import numpy  as np
import pandas as pd
import plotly.express        as px
import plotly.graph_objects  as go
from plotly.subplots         import make_subplots
from wordcloud               import WordCloud
import matplotlib
matplotlib.use("Agg")          # Non-interactive backend (no popup window)
import matplotlib.pyplot     as plt
import matplotlib.colors     as mcolors
import io
import base64

from preprocessor import TextPreprocessor


# ── Consistent color palette across all charts ─────────────
SENTIMENT_COLORS = {
    "positive": "#2ecc71",   # green
    "negative": "#e74c3c",   # red
    "neutral" : "#f39c12",   # orange
}


class SentimentVisualiser:
    """
    Creates all charts and visualisations for the dashboard.

    CONCEPT: Why separate visualisation from analysis?
    ──────────────────────────────────────────────────
    analyser.py  → calculates numbers
    visualiser.py → turns numbers into pictures

    Same separation of concerns pattern used throughout the project.
    Keeps each file focused on ONE job.
    """

    def __init__(self, df):
        self.df   = df
        self.prep = TextPreprocessor()

    # ──────────────────────────────────────────────────────────
    #  1. SENTIMENT DISTRIBUTION
    # ──────────────────────────────────────────────────────────

    def sentiment_distribution(self):
        """
        Donut chart showing how many reviews per sentiment.

        CONCEPT: Plotly Graph Objects (go)
        ────────────────────────────────────
        plotly.express (px) → quick, high-level, less control
        plotly.graph_objects (go) → more control over every detail

        Think of px as automatic and go as manual mode.
        Here we use go.Pie for a custom donut chart.
        """
        counts = self.df["sentiment"].value_counts().reset_index()
        counts.columns = ["sentiment", "count"]

        # Map colors to match our palette
        colors = [SENTIMENT_COLORS[s] for s in counts["sentiment"]]

        fig = go.Figure(go.Pie(
            labels      = counts["sentiment"],
            values      = counts["count"],
            hole        = 0.45,          # donut hole size
            marker_colors = colors,
            textinfo    = "label+percent",
            hovertemplate = "<b>%{label}</b><br>Count: %{value}<br>%{percent}<extra></extra>",
        ))

        fig.update_layout(
            title = "📊 Sentiment Distribution",
            height = 400,
            showlegend = True,
            legend = dict(orientation="h", yanchor="bottom", y=-0.2),
        )
        return fig

    # ──────────────────────────────────────────────────────────
    #  2. CONFIDENCE DISTRIBUTION
    # ──────────────────────────────────────────────────────────

    def confidence_distribution(self, predictions_df):
        """
        Histogram of prediction confidence scores.
        Shows how certain the model is across all predictions.

        CONCEPT: px.histogram with color grouping
        Each bar is split by sentiment class using color=
        """
        if predictions_df.empty or "confidence" not in predictions_df.columns:
            return go.Figure()

        fig = px.histogram(
            predictions_df,
            x         = "confidence",
            color     = "sentiment",
            nbins     = 20,
            barmode   = "overlay",     # overlap bars (vs "stack")
            opacity   = 0.75,
            color_discrete_map = SENTIMENT_COLORS,
            title     = "🎯 Prediction Confidence Distribution",
            labels    = {"confidence": "Confidence Score", "count": "Reviews"},
        )
        fig.add_vline(
            x          = predictions_df["confidence"].mean(),
            line_dash  = "dash",
            line_color = "white",
            annotation_text = f"Mean: {predictions_df['confidence'].mean():.2f}",
        )
        fig.update_layout(height=400)
        return fig

    # ──────────────────────────────────────────────────────────
    #  3. CONFUSION MATRIX HEATMAP
    # ──────────────────────────────────────────────────────────

    def confusion_matrix_chart(self, cm, labels):
        """
        Heatmap of the confusion matrix.

        CONCEPT: Heatmap
        ─────────────────
        A heatmap uses COLOR INTENSITY to show values in a grid.
        Dark = high value, light = low value.

        For a confusion matrix:
          - Dark diagonal = model gets these RIGHT
          - Dark off-diagonal = model confuses these classes

        CONCEPT: go.Heatmap
        Lower-level Plotly — gives full control over
        colors, annotations, axis labels.
        """
        # Normalise rows so colors show % not raw counts
        # Each row = actual class → divide by row total
        cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

        # Build annotation text: "85\n(92.4%)"
        annotations = []
        for i in range(len(labels)):
            for j in range(len(labels)):
                annotations.append(dict(
                    x    = labels[j],
                    y    = labels[i],
                    text = f"<b>{cm[i,j]}</b><br>{cm_norm[i,j]*100:.1f}%",
                    font = dict(color="white" if cm_norm[i,j] > 0.5 else "black"),
                    showarrow = False,
                ))

        fig = go.Figure(go.Heatmap(
            z             = cm_norm,
            x             = labels,
            y             = labels,
            colorscale    = "RdYlGn",    # Red → Yellow → Green
            showscale     = True,
            zmin          = 0,
            zmax          = 1,
            hovertemplate = "Actual: %{y}<br>Predicted: %{x}<br>Count: %{z}<extra></extra>",
        ))

        fig.update_layout(
            title       = "🧩 Confusion Matrix",
            xaxis_title = "Predicted",
            yaxis_title = "Actual",
            annotations = annotations,
            height      = 400,
        )
        return fig

    # ──────────────────────────────────────────────────────────
    #  4. METRICS COMPARISON BAR CHART
    # ──────────────────────────────────────────────────────────

    def model_comparison_chart(self, results_dict):
        """
        Grouped bar chart comparing model evaluation metrics.

        CONCEPT: Grouped bar chart with go.Bar
        One group of bars per model, one bar per metric.
        """
        if not results_dict:
            return go.Figure()

        metrics = ["accuracy", "precision", "recall", "f1"]
        models  = list(results_dict.keys())

        fig = go.Figure()

        # CONCEPT: Iterating over models to add one bar group each
        colors = ["#3498db", "#9b59b6", "#e67e22", "#1abc9c"]
        for i, model_name in enumerate(models):
            values = [results_dict[model_name].get(m, 0) for m in metrics]
            fig.add_trace(go.Bar(
                name   = model_name,
                x      = [m.capitalize() for m in metrics],
                y      = values,
                marker_color = colors[i % len(colors)],
                text   = [f"{v*100:.1f}%" for v in values],
                textposition = "outside",
            ))

        fig.update_layout(
            title      = "🤖 Model Comparison",
            barmode    = "group",
            yaxis      = dict(range=[0, 1.15], tickformat=".0%"),
            height     = 400,
            legend     = dict(orientation="h", y=-0.2),
        )
        return fig

    # ──────────────────────────────────────────────────────────
    #  5. WORD CLOUD
    # ──────────────────────────────────────────────────────────

    def wordcloud_figure(self, sentiment=None, max_words=100):
        """
        Generate a word cloud image for a given sentiment.

        CONCEPT: WordCloud library
        ───────────────────────────
        WordCloud sizes each word proportionally to how often
        it appears in the text. More frequent = bigger.

        This makes it easy to spot the KEY words for each sentiment
        at a glance — a great tool for understanding your data.

        CONCEPT: matplotlib → base64 → Streamlit
        Streamlit can't directly show matplotlib figures in some cases.
        We convert the image to base64 string → embed as HTML image.
        """
        # Filter by sentiment if specified
        if sentiment:
            text_data = self.df[self.df["sentiment"] == sentiment]["review"]
        else:
            text_data = self.df["review"]

        # Clean all text and join into one big string
        # CONCEPT: " ".join(series) — joins all rows with a space
        clean_texts = self.prep.clean_series(text_data)
        combined    = " ".join(clean_texts.dropna())

        if not combined.strip():
            return None

        # Sentiment-specific color maps
        color_maps = {
            "positive": "YlGn",
            "negative": "OrRd",
            "neutral" : "YlOrBr",
            None      : "viridis",
        }

        # CONCEPT: WordCloud object
        # width/height = image size in pixels
        # background_color = canvas color
        # colormap = matplotlib colormap for word colors
        # max_words = how many unique words to show
        wc = WordCloud(
            width            = 800,
            height           = 400,
            background_color = "white",
            colormap         = color_maps.get(sentiment, "viridis"),
            max_words        = max_words,
            prefer_horizontal = 0.7,
            min_font_size    = 10,
        ).generate(combined)

        # Convert to matplotlib figure
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.imshow(wc, interpolation="bilinear")
        ax.axis("off")   # hide axes

        title = f"{sentiment.capitalize()} Reviews" if sentiment else "All Reviews"
        ax.set_title(f"☁️ Word Cloud — {title}", fontsize=14, pad=10)

        plt.tight_layout()

        # CONCEPT: Save to memory buffer (not a file)
        # io.BytesIO() = an in-memory file-like object
        # This avoids writing to disk — cleaner for web apps
        buf = io.BytesIO()
        plt.savefig(buf, format="png", bbox_inches="tight", dpi=150)
        plt.close(fig)   # Free memory
        buf.seek(0)

        # CONCEPT: base64 encoding
        # Converts binary image bytes → text string
        # Lets us embed the image directly in HTML: <img src="data:image/png;base64,...">
        img_base64 = base64.b64encode(buf.read()).decode("utf-8")
        return img_base64

    # ──────────────────────────────────────────────────────────
    #  6. RATING vs SENTIMENT
    # ──────────────────────────────────────────────────────────

    def rating_vs_sentiment(self):
        """
        Box plot showing how star ratings relate to sentiment.
        Validates that our model makes sense — positive reviews
        should have higher star ratings!
        """
        fig = px.box(
            self.df,
            x         = "sentiment",
            y         = "rating",
            color     = "sentiment",
            color_discrete_map = SENTIMENT_COLORS,
            title     = "⭐ Star Rating by Sentiment",
            labels    = {"rating": "Star Rating", "sentiment": "Sentiment"},
            points    = "outliers",
        )
        fig.update_layout(
            height     = 400,
            showlegend = False,
        )
        return fig

    # ──────────────────────────────────────────────────────────
    #  7. REVIEW LENGTH ANALYSIS
    # ──────────────────────────────────────────────────────────

    def review_length_chart(self):
        """
        Histogram of review length by sentiment.
        Do longer reviews tend to be more negative?
        """
        df = self.df.copy()
        df["word_count"] = df["review"].str.split().str.len()

        fig = px.histogram(
            df,
            x         = "word_count",
            color     = "sentiment",
            nbins     = 30,
            barmode   = "overlay",
            opacity   = 0.7,
            color_discrete_map = SENTIMENT_COLORS,
            title     = "📏 Review Length by Sentiment",
            labels    = {"word_count": "Word Count", "count": "Reviews"},
        )

        # Add mean lines per sentiment
        for sentiment, color in SENTIMENT_COLORS.items():
            mean_len = df[df["sentiment"] == sentiment]["word_count"].mean()
            fig.add_vline(
                x          = mean_len,
                line_dash  = "dot",
                line_color = color,
                annotation_text = f"{sentiment}: {mean_len:.0f}w",
                annotation_position = "top",
            )

        fig.update_layout(height=400)
        return fig

    # ──────────────────────────────────────────────────────────
    #  8. CATEGORY BREAKDOWN
    # ──────────────────────────────────────────────────────────

    def category_sentiment_chart(self):
        """
        Stacked bar chart — sentiment breakdown per review category.

        CONCEPT: Stacked bar chart
        Each bar = one category (Movie, Product, Restaurant...)
        Bar is split into sentiment proportions.
        """
        cat_sent = (
            self.df.groupby(["category", "sentiment"])
            .size()
            .reset_index(name="count")
        )

        fig = px.bar(
            cat_sent,
            x         = "category",
            y         = "count",
            color     = "sentiment",
            barmode   = "stack",
            color_discrete_map = SENTIMENT_COLORS,
            title     = "📦 Sentiment by Category",
            labels    = {"count": "Reviews", "category": "Category"},
        )
        fig.update_layout(
            height = 400,
            legend = dict(orientation="h", y=-0.2),
        )
        return fig

    # ──────────────────────────────────────────────────────────
    #  9. TOP WORDS PER SENTIMENT
    # ──────────────────────────────────────────────────────────

    def top_words_chart(self, sentiment, n=15):
        """
        Horizontal bar chart of most common words for a sentiment.

        CONCEPT: Text analysis → visual
        We count word frequency for a sentiment subset,
        then visualise it as a ranked bar chart.
        """
        subset = self.df[self.df["sentiment"] == sentiment]["review"]
        clean  = self.prep.clean_series(subset)

        # CONCEPT: .str.split().explode().value_counts()
        # Same pattern as before — flatten word lists and count
        word_counts = (
            clean.str.split()
            .explode()
            .value_counts()
            .head(n)
            .reset_index()
        )
        word_counts.columns = ["word", "count"]

        fig = px.bar(
            word_counts.sort_values("count"),
            x           = "count",
            y           = "word",
            orientation = "h",
            color       = "count",
            color_continuous_scale = (
                "Greens" if sentiment == "positive" else
                "Reds"   if sentiment == "negative" else
                "Oranges"
            ),
            title       = f"🔤 Top Words — {sentiment.capitalize()}",
            labels      = {"count": "Frequency", "word": "Word"},
        )
        fig.update_layout(
            height     = 450,
            showlegend = False,
        )
        return fig

    # ──────────────────────────────────────────────────────────
    #  10. GAUGE CHART — confidence score for one prediction
    # ──────────────────────────────────────────────────────────

    def confidence_gauge(self, confidence, sentiment):
        """
        Gauge chart showing confidence of a single prediction.
        Used in the live analyser page.

        CONCEPT: go.Indicator with mode="gauge+number"
        Creates a speedometer-style gauge — great for single values.
        """
        color = SENTIMENT_COLORS.get(sentiment, "#95a5a6")

        fig = go.Figure(go.Indicator(
            mode  = "gauge+number+delta",
            value = confidence * 100,
            title = {"text": f"Confidence — {sentiment.capitalize()}"},
            number = {"suffix": "%", "font": {"size": 32}},
            gauge = {
                "axis"     : {"range": [0, 100]},
                "bar"      : {"color": color},
                "steps"    : [
                    {"range": [0,  50], "color": "#fadbd8"},
                    {"range": [50, 75], "color": "#fdebd0"},
                    {"range": [75, 100],"color": "#d5f5e3"},
                ],
                "threshold": {
                    "line" : {"color": "white", "width": 4},
                    "value": 75,
                },
            },
        ))
        fig.update_layout(height=280)
        return fig


# ══════════════════════════════════════════════════════════
if __name__ == "__main__":
    import pandas as pd

    df = pd.read_csv("data/reviews.csv")
    vis = SentimentVisualiser(df)

    print("Testing visualiser...")

    # Test charts (just check they return figures without error)
    fig1 = vis.sentiment_distribution()
    print(f"✅ Sentiment distribution: {type(fig1).__name__}")

    fig2 = vis.rating_vs_sentiment()
    print(f"✅ Rating vs sentiment:    {type(fig2).__name__}")

    fig3 = vis.review_length_chart()
    print(f"✅ Review length chart:    {type(fig3).__name__}")

    fig4 = vis.category_sentiment_chart()
    print(f"✅ Category chart:         {type(fig4).__name__}")

    fig5 = vis.top_words_chart("positive")
    print(f"✅ Top words chart:        {type(fig5).__name__}")

    fig6 = vis.confidence_gauge(0.92, "positive")
    print(f"✅ Confidence gauge:       {type(fig6).__name__}")

    # Test word cloud
    print("\nGenerating word cloud (this takes a few seconds)...")
    wc = vis.wordcloud_figure("positive")
    print(f"✅ Word cloud base64 length: {len(wc)} chars")

    print("\n✅ All visualisations working!")