import os
import pickle
import numpy  as np
import pandas as pd

from preprocessor import TextPreprocessor


class SentimentPredictor:
    """
    Loads saved models and predicts sentiment on new text.

    CONCEPT: Why a separate Predictor class?
    ─────────────────────────────────────────
    Separation of concerns:
      trainer.py   → trains the model  (done once, offline)
      predictor.py → uses the model    (done many times, live)

    In production (real apps), you NEVER retrain on every request.
    You train once, save the model, and load it for predictions.

    This is like baking a cake (training) vs serving slices (predicting).
    """

    # CONCEPT: Class-level constants
    # These are shared across all instances of this class.
    SENTIMENT_EMOJI = {
        "positive": "😊",
        "negative": "😞",
        "neutral" : "😐",
    }

    SENTIMENT_COLOR = {
        "positive": "green",
        "negative": "red",
        "neutral" : "orange",
    }

    def __init__(self, model_name="Logistic Regression", model_dir="models"):
        """
        Load the vectoriser and model from disk.

        CONCEPT: Eager loading vs Lazy loading
        ────────────────────────────────────────
        Eager loading  → load everything in __init__ (we do this)
                         Fast predictions, slightly slower startup
        Lazy loading   → load only when first needed
                         Faster startup, first prediction is slower

        For a web app, eager loading is better — startup happens
        once, but predictions happen hundreds of times.
        """
        self.model_name = model_name
        self.model_dir  = model_dir
        self.prep       = TextPreprocessor()
        self.model      = None
        self.vectorizer = None
        self.classes    = None
        self.is_loaded  = False

        self._load()

    def _load(self):
        """Load vectoriser, model, and metadata from disk."""

        # Check models exist
        vec_path   = os.path.join(self.model_dir, "vectorizer.pkl")
        meta_path  = os.path.join(self.model_dir, "metadata.pkl")
        model_file = self.model_name.lower().replace(" ", "_") + ".pkl"
        model_path = os.path.join(self.model_dir, model_file)

        for path in [vec_path, model_path, meta_path]:
            if not os.path.exists(path):
                raise FileNotFoundError(
                    f"Model file not found: '{path}'\n"
                    f"Run: python trainer.py"
                )

        # CONCEPT: Loading pickled objects
        # "rb" = read binary (pickle files are binary, not text)
        with open(vec_path, "rb") as f:
            self.vectorizer = pickle.load(f)

        with open(model_path, "rb") as f:
            self.model = pickle.load(f)

        with open(meta_path, "rb") as f:
            metadata = pickle.load(f)

        self.classes   = metadata["classes"]
        self.is_loaded = True

        print(f"✅ Loaded model: {self.model_name}")
        print(f"   Classes: {self.classes}")

    # ──────────────────────────────────────────────────────────
    #  SINGLE TEXT PREDICTION
    # ──────────────────────────────────────────────────────────

    def predict(self, text):
        """
        Predict sentiment for a single piece of text.

        Returns a dictionary with:
          - sentiment  : "positive" / "negative" / "neutral"
          - confidence : how sure the model is (0.0 to 1.0)
          - scores     : probability for each class
          - clean_text : the preprocessed version

        CONCEPT: predict() vs predict_proba()
        ──────────────────────────────────────
        model.predict(X)
          → Returns the predicted LABEL only
          → ["positive"]

        model.predict_proba(X)
          → Returns PROBABILITY for each class
          → [[0.05, 0.03, 0.92]]
               neg   neu   pos

        predict_proba() is more useful because it tells you
        HOW CONFIDENT the model is, not just what it thinks.
        """
        self._check_loaded()

        # ── Input validation ───────────────────────────────────
        if not text or not isinstance(text, str):
            return self._empty_result("Empty or invalid input.")

        text = text.strip()
        if len(text) < 3:
            return self._empty_result("Text too short to analyse.")

        # ── Preprocess ─────────────────────────────────────────
        clean = self.prep.clean(text)
        if not clean.strip():
            return self._empty_result("No meaningful words after cleaning.")

        # ── Vectorise → single row matrix ──────────────────────
        # CONCEPT: vectorizer.transform([text]) — note the list []
        # transform() expects a list/array, not a single string.
        # We pass [clean] to make a 1-item list → (1, vocab_size) matrix
        X_vec = self.vectorizer.transform([clean])

        # ── Predict label ──────────────────────────────────────
        label = self.model.predict(X_vec)[0]   # [0] gets first (only) result

        # ── Predict probabilities ──────────────────────────────
        # CONCEPT: predict_proba returns [[p1, p2, p3]]
        # [0] unwraps the outer list → [p1, p2, p3]
        proba = self.model.predict_proba(X_vec)[0]

        # CONCEPT: np.argmax — finds index of highest value
        # proba = [0.05, 0.03, 0.92]
        # np.argmax(proba) = 2  (index of 0.92)
        # self.classes[2] = "positive"
        confidence = float(proba[np.argmax(proba)])

        # Build scores dict: {"negative": 0.05, "neutral": 0.03, "positive": 0.92}
        scores = {cls: round(float(p), 4)
                  for cls, p in zip(self.classes, proba)}

        return {
            "sentiment"   : label,
            "confidence"  : round(confidence, 4),
            "scores"      : scores,
            "clean_text"  : clean,
            "emoji"       : self.SENTIMENT_EMOJI.get(label, "❓"),
            "color"       : self.SENTIMENT_COLOR.get(label, "gray"),
            "word_count"  : len(text.split()),
            "model_used"  : self.model_name,
        }

    def predict_batch(self, texts):
        """
        Predict sentiment for a list of texts at once.

        CONCEPT: Batch processing
        ──────────────────────────
        Processing texts ONE at a time is slow in a loop.
        Batch processing sends ALL texts to the model together
        → much faster because matrix operations are parallelised.

        texts = ["I loved it!", "Terrible!", "It was okay"]
        → Returns a DataFrame with one row per text
        """
        self._check_loaded()

        if not texts:
            return pd.DataFrame()

        # Clean all texts
        clean_texts = [self.prep.clean(t) for t in texts]

        # Filter out empty cleaned texts (keep track of indices)
        valid_mask  = [bool(c.strip()) for c in clean_texts]
        valid_clean = [c for c, v in zip(clean_texts, valid_mask) if v]

        if not valid_clean:
            return pd.DataFrame()

        # Vectorise ALL at once (one matrix operation)
        X_vec = self.vectorizer.transform(valid_clean)

        # Predict ALL at once
        labels = self.model.predict(X_vec)
        probas = self.model.predict_proba(X_vec)

        # Build results
        results = []
        valid_idx = 0

        for i, (text, is_valid) in enumerate(zip(texts, valid_mask)):
            if is_valid:
                label    = labels[valid_idx]
                proba    = probas[valid_idx]
                conf     = float(proba[np.argmax(proba)])
                scores   = {cls: round(float(p), 4)
                            for cls, p in zip(self.classes, proba)}
                valid_idx += 1
            else:
                label, conf, scores = "unknown", 0.0, {}

            results.append({
                "text"      : text[:80] + "..." if len(text) > 80 else text,
                "sentiment" : label,
                "confidence": round(conf, 4),
                "emoji"     : self.SENTIMENT_EMOJI.get(label, "❓"),
                **{f"p_{cls}": scores.get(cls, 0) for cls in self.classes},
            })

        return pd.DataFrame(results)

    def analyse_text_details(self, text):
        """
        Deep analysis of a single text — useful for the web app.
        Returns prediction + word-level insights.
        """
        result = self.predict(text)
        if "error" in result:
            return result

        # Find which words most influenced the prediction
        tokens = self.prep.clean(text, return_tokens=True)
        result["tokens"]      = tokens
        result["token_count"] = len(tokens)

        # Confidence interpretation
        conf = result["confidence"]
        if conf >= 0.90:
            result["confidence_label"] = "Very High"
        elif conf >= 0.75:
            result["confidence_label"] = "High"
        elif conf >= 0.60:
            result["confidence_label"] = "Moderate"
        else:
            result["confidence_label"] = "Low"

        return result

    # ──────────────────────────────────────────────────────────
    #  HELPERS
    # ──────────────────────────────────────────────────────────

    def _check_loaded(self):
        """Raise an error if model isn't loaded yet."""
        if not self.is_loaded:
            raise RuntimeError("Model not loaded. Check model files exist.")

    def _empty_result(self, reason):
        """Return a safe empty result with an error message."""
        return {
            "sentiment"  : "unknown",
            "confidence" : 0.0,
            "scores"     : {},
            "clean_text" : "",
            "emoji"      : "❓",
            "color"      : "gray",
            "error"      : reason,
        }

    def get_available_models(self):
        """List all saved model files in the models directory."""
        if not os.path.exists(self.model_dir):
            return []
        files = os.listdir(self.model_dir)
        # Convert filenames back to model names
        # "logistic_regression.pkl" → "Logistic Regression"
        return [
            f.replace(".pkl", "").replace("_", " ").title()
            for f in files
            if f.endswith(".pkl") and f not in ["vectorizer.pkl", "metadata.pkl"]
        ]


# ══════════════════════════════════════════════════════════
if __name__ == "__main__":

    predictor = SentimentPredictor()

    print("\n" + "="*60)
    print("  🔍 SINGLE TEXT PREDICTIONS")
    print("="*60)

    test_texts = [
        "This was absolutely fantastic! I loved every minute of it.",
        "Terrible experience. Completely disappointed. Avoid at all costs.",
        "It was okay. Nothing special but did the job.",
        "I can't believe how bad this was. Don't waste your money!",
        "Genuinely impressed. Far better than I expected.",
        "Not bad, not great. Somewhere in the middle.",
        "One of the best experiences I've ever had. Highly recommend!",
        "Shocking quality for the price. Very unhappy.",
    ]

    for text in test_texts:
        result = predictor.predict(text)
        print(f"\n  Text       : {text[:55]}...")
        print(f"  Sentiment  : {result['emoji']} {result['sentiment'].upper()}")
        print(f"  Confidence : {result['confidence']*100:.1f}%")
        print(f"  Scores     : ", end="")
        for cls, score in result["scores"].items():
            print(f"{cls}={score:.2f}", end="  ")
        print()

    print("\n" + "="*60)
    print("  📦 BATCH PREDICTION")
    print("="*60)

    batch = [
        "Loved it! Amazing quality.",
        "Worst purchase ever.",
        "Average. Does the job.",
        "Incredible! Will buy again.",
        "Not impressed at all.",
    ]

    df = predictor.predict_batch(batch)
    print(df.to_string(index=False))

    print("\n" + "="*60)
    print("  🔬 DETAILED ANALYSIS")
    print("="*60)

    detail = predictor.analyse_text_details(
        "This movie was absolutely incredible. The best I've seen in years!"
    )
    print(f"  Sentiment   : {detail['emoji']} {detail['sentiment'].upper()}")
    print(f"  Confidence  : {detail['confidence']*100:.1f}% ({detail['confidence_label']})")
    print(f"  Clean tokens: {detail['tokens']}")
    print(f"  Token count : {detail['token_count']}")