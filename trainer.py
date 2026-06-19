import os
import pickle
import numpy  as np
import pandas as pd

from sklearn.model_selection  import train_test_split, cross_val_score, StratifiedKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model     import LogisticRegression
from sklearn.naive_bayes      import MultinomialNB
from sklearn.pipeline         import Pipeline
from sklearn.metrics          import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)
from sklearn.preprocessing    import LabelEncoder

from preprocessor import TextPreprocessor


class SentimentTrainer:
    """
    Trains, evaluates, and saves sentiment classification models.

    CONCEPT: What is a Classifier?
    ────────────────────────────────
    A classifier is a model that takes an INPUT and assigns it
    to one of several CATEGORIES (classes).

    Our classifier:
      Input  → "This was absolutely fantastic!"
      Output → "positive"

    It LEARNS the pattern by seeing thousands of examples
    during training, then applies what it learned to new text.
    """

    def __init__(self, data_path="data/reviews.csv"):
        self.data_path   = data_path
        self.prep        = TextPreprocessor()
        self.models      = {}        # Store trained models here
        self.results     = {}        # Store evaluation results
        self.vectorizer  = None      # TF-IDF fitted on training data
        self.X_train = self.X_test = None
        self.y_train = self.y_test = None
        self.label_encoder = LabelEncoder()

    # ──────────────────────────────────────────────────────────
    #  STEP 1: Load & Prepare Data
    # ──────────────────────────────────────────────────────────

    def load_and_prepare(self):
        """
        Load CSV, clean text, split into train/test sets.

        CONCEPT: Train / Test Split
        ────────────────────────────
        NEVER train and test on the same data!

        If you memorised answers to exam questions, you'd score
        100% — but you haven't actually LEARNED anything.
        Same with ML: testing on training data gives fake results.

        We split:
          80% → Training set   (model LEARNS from this)
          20% → Test set       (model is EVALUATED on this)

        The model NEVER sees test data during training.
        """
        print("📂 Loading and preparing data...")

        df = pd.read_csv(self.data_path)
        print(f"   Loaded {len(df)} reviews")

        # Clean all reviews using our preprocessor
        print("   Cleaning text...")
        df["clean_review"] = self.prep.clean_series(df["review"])

        # Remove empty reviews after cleaning
        # CONCEPT: .str.strip() + boolean filter
        df = df[df["clean_review"].str.strip() != ""]
        print(f"   {len(df)} reviews after cleaning")

        # Features (X) and Labels (y)
        # X = what we feed the model (the text)
        # y = what we want the model to predict (the label)
        X = df["clean_review"]
        y = df["sentiment"]

        # CONCEPT: train_test_split()
        # Randomly splits data into train and test sets.
        #
        # test_size=0.2    → 20% goes to test set
        # random_state=42  → same split every run (reproducible)
        # stratify=y       → IMPORTANT: keeps class proportions
        #                    the same in both train and test sets
        #                    e.g. if 45% positive in full data,
        #                    both train and test will have ~45% positive
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y,
            test_size    = 0.2,
            random_state = 42,
            stratify     = y,    # Keep class balance
        )

        print(f"   Training set : {len(self.X_train)} reviews")
        print(f"   Test set     : {len(self.X_test)} reviews")
        print(f"\n   Class distribution in training set:")
        print(self.y_train.value_counts().to_string())
        print()
        return self

    # ──────────────────────────────────────────────────────────
    #  STEP 2: TF-IDF Vectorisation
    # ──────────────────────────────────────────────────────────

    def vectorize(self):
        """
        Convert text to TF-IDF number vectors.

        CONCEPT: Fit on TRAIN, Transform BOTH
        ────────────────────────────────────────
        CRITICAL RULE in ML:

        vectorizer.fit(X_train)       ← learn vocabulary from TRAINING only
        X_train_vec = vectorizer.transform(X_train)  ← convert train
        X_test_vec  = vectorizer.transform(X_test)   ← convert test

        WHY NOT fit on test?
        If you include test data in the vocabulary, the model
        "cheats" by knowing words it shouldn't know yet.
        This is called DATA LEAKAGE — a common ML mistake!

        CONCEPT: TF-IDF parameters explained
        ──────────────────────────────────────
        ngram_range=(1,2):
          Unigrams  → single words:  "not", "good"
          Bigrams   → word pairs:    "not good"  ← captures negation!
          Both together give much richer features.

        max_features=5000:
          Only keep the 5000 most informative word/phrase combos.

        min_df=2:
          Ignore words appearing in fewer than 2 reviews.
          Very rare words are usually noise.

        sublinear_tf=True:
          Apply log scaling to term frequency.
          Prevents very common words from dominating.
        """
        print("🔢 Vectorising text with TF-IDF...")

        self.vectorizer = TfidfVectorizer(
            ngram_range  = (1, 2),     # unigrams + bigrams
            max_features = 5000,
            min_df       = 2,
            sublinear_tf = True,
        )

        # fit_transform on TRAIN only
        self.X_train_vec = self.vectorizer.fit_transform(self.X_train)
        # transform only (no fit!) on TEST
        self.X_test_vec  = self.vectorizer.transform(self.X_test)

        print(f"   Vocabulary size  : {len(self.vectorizer.vocabulary_)}")
        print(f"   Train matrix     : {self.X_train_vec.shape}")
        print(f"   Test matrix      : {self.X_test_vec.shape}")
        print()
        return self

    # ──────────────────────────────────────────────────────────
    #  STEP 3: Train Models
    # ──────────────────────────────────────────────────────────

    def train_logistic_regression(self):
        """
        Train a Logistic Regression classifier.

        CONCEPT: Logistic Regression
        ──────────────────────────────
        Despite the name, it's a CLASSIFICATION algorithm.

        It learns weights for each word/feature:
          "amazing"  → +3.2  (strongly positive)
          "terrible" → -3.8  (strongly negative)
          "okay"     → +0.1  (slightly positive)
          "not good" → -2.1  (negative bigram)

        For a new review, it multiplies each word's TF-IDF score
        by its weight, sums them up, and outputs a probability:
          P(positive) = 0.92 → predicted: positive

        WHY IT'S GOOD FOR NLP:
          - Works well with high-dimensional sparse data (text)
          - Gives probability scores (not just yes/no)
          - Fast to train
          - Easy to interpret (which words matter most?)

        PARAMETERS:
          max_iter=1000   → maximum optimisation steps
          C=1.0           → regularisation strength
                           (prevents overfitting on training data)
          multi_class='multinomial' → for 3+ classes
        """
        print("🤖 Training Logistic Regression...")

        model = LogisticRegression(
            max_iter    = 1000,
            C           = 1.0,
            
            random_state = 42,
        )
        model.fit(self.X_train_vec, self.y_train)
        self.models["Logistic Regression"] = model
        print("   ✅ Logistic Regression trained")
        return self

    def train_naive_bayes(self):
        """
        Train a Naive Bayes classifier.

        CONCEPT: Naive Bayes
        ──────────────────────
        Based on Bayes' Theorem from probability theory.

        It calculates: "Given these words, what is the probability
        of each sentiment?"

        P(positive | "amazing film") =
            P("amazing" | positive) × P("film" | positive) × P(positive)

        WHY "NAIVE"?
        It ASSUMES each word is independent of the others.
        "not good" is treated as "not" + "good" separately.
        This is naive (not true) but works surprisingly well!

        WHY MultinomialNB for text?
        It's designed for count/frequency data (like word counts).
        Perfect for TF-IDF vectors.

        WHY IT'S GOOD FOR NLP:
          - Very fast to train (even on huge datasets)
          - Works well even with small training data
          - Simple and interpretable
          - Often competitive with complex models on text

        alpha=0.1: Smoothing parameter
          Prevents zero probability for unseen words.
          (If a word never appeared in training, its prob = 0
           which would break multiplication. Alpha fixes this.)
        """
        print("🤖 Training Naive Bayes...")

        model = MultinomialNB(alpha=0.1)
        model.fit(self.X_train_vec, self.y_train)
        self.models["Naive Bayes"] = model
        print("   ✅ Naive Bayes trained")
        return self

    # ──────────────────────────────────────────────────────────
    #  STEP 4: Evaluate Models
    # ──────────────────────────────────────────────────────────

    def evaluate(self):
        """
        Evaluate both models on the TEST set.

        CONCEPT: The 4 Key Evaluation Metrics
        ───────────────────────────────────────

        Imagine 100 reviews: 60 positive, 40 negative.
        Model predicts 50 positive, 50 negative.

        True Positives  (TP) = correctly predicted positive = 45
        False Positives (FP) = wrongly predicted positive   = 10
        True Negatives  (TN) = correctly predicted negative = 30
        False Negatives (FN) = wrongly predicted negative   = 15

        ACCURACY  = (TP + TN) / Total
                  = "How often is the model correct overall?"
                  = (45 + 30) / 100 = 75%

        PRECISION = TP / (TP + FP)
                  = "Of all PREDICTED positives, how many were real?"
                  = 45 / (45 + 10) = 81.8%
                  High precision = fewer false alarms

        RECALL    = TP / (TP + FN)
                  = "Of all ACTUAL positives, how many did we find?"
                  = 45 / (45 + 15) = 75%
                  High recall = fewer misses

        F1 SCORE  = 2 × (Precision × Recall) / (Precision + Recall)
                  = Harmonic mean of precision and recall
                  = The BALANCED metric — use when classes are unequal

        WHICH TO USE?
          Accuracy  → when classes are balanced
          Precision → when false positives are costly
                      (spam filter: don't want to block real emails)
          Recall    → when false negatives are costly
                      (disease detection: don't miss sick patients)
          F1        → best general metric for text classification
        """
        print("\n" + "="*60)
        print("  📊 MODEL EVALUATION RESULTS")
        print("="*60)

        for name, model in self.models.items():
            # Get predictions on TEST set (data model has NEVER seen)
            y_pred = model.predict(self.X_test_vec)

            # Calculate all metrics
            acc  = accuracy_score (self.y_test, y_pred)
            prec = precision_score(self.y_test, y_pred, average="weighted", zero_division=0)
            rec  = recall_score   (self.y_test, y_pred, average="weighted", zero_division=0)
            f1   = f1_score       (self.y_test, y_pred, average="weighted", zero_division=0)

            self.results[name] = {
                "accuracy" : round(acc,  4),
                "precision": round(prec, 4),
                "recall"   : round(rec,  4),
                "f1"       : round(f1,   4),
                "y_pred"   : y_pred,
            }

            print(f"\n  🤖 {name}")
            print(f"  {'─'*40}")
            print(f"  Accuracy  : {acc:.4f}  ({acc*100:.1f}%)")
            print(f"  Precision : {prec:.4f}")
            print(f"  Recall    : {rec:.4f}")
            print(f"  F1 Score  : {f1:.4f}")

            # CONCEPT: classification_report
            # Shows precision, recall, F1 for EACH class separately
            print(f"\n  Per-class breakdown:")
            print(classification_report(
                self.y_test, y_pred,
                zero_division = 0,
            ))

        print("="*60)
        return self

    def cross_validate(self, cv=5):
        """
        Cross Validation — a more reliable evaluation method.

        CONCEPT: Cross Validation
        ──────────────────────────
        A single train/test split can be lucky or unlucky.
        What if the test set happened to be easy? Or hard?

        K-Fold Cross Validation solves this:

        Split data into 5 "folds":
          Fold: [1][2][3][4][5]

          Round 1: Train on [2][3][4][5], Test on [1]
          Round 2: Train on [1][3][4][5], Test on [2]
          Round 3: Train on [1][2][4][5], Test on [3]
          Round 4: Train on [1][2][3][5], Test on [4]
          Round 5: Train on [1][2][3][4], Test on [5]

        Average the 5 scores → much more reliable estimate!

        StratifiedKFold keeps class proportions in each fold.
        """
        print("\n  📐 CROSS VALIDATION (5-Fold)")
        print("  " + "─"*40)

        # Use raw text + Pipeline for cross-validation
        # CONCEPT: sklearn Pipeline
        # Chains steps together so they run automatically:
        # text → TF-IDF → Model → prediction
        # This prevents data leakage in cross-validation

        cv_splitter = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)

        # Get ALL data (not just train split) for CV
        df      = pd.read_csv(self.data_path)
        df["clean"] = self.prep.clean_series(df["review"])
        df      = df[df["clean"].str.strip() != ""]
        X_all   = df["clean"]
        y_all   = df["sentiment"]

        for name, model in self.models.items():
            # Build a Pipeline: vectoriser → model
            pipe = Pipeline([
                ("tfidf",  TfidfVectorizer(ngram_range=(1,2), max_features=5000, sublinear_tf=True)),
                ("model",  model.__class__(**model.get_params())),
            ])

            scores = cross_val_score(
                pipe, X_all, y_all,
                cv      = cv_splitter,
                scoring = "f1_weighted",
                n_jobs  = -1,    # Use all CPU cores
            )

            print(f"\n  {name}:")
            print(f"    F1 per fold : {[f'{s:.3f}' for s in scores]}")
            print(f"    Mean F1     : {scores.mean():.4f}")
            print(f"    Std Dev     : {scores.std():.4f}  (lower = more stable)")

    def get_best_model(self):
        """Return the model with the highest F1 score."""
        if not self.results:
            raise RuntimeError("Run .evaluate() first.")

        best_name = max(self.results, key=lambda k: self.results[k]["f1"])
        best_model = self.models[best_name]
        print(f"\n  🏆 Best model: {best_name}")
        print(f"     F1 Score : {self.results[best_name]['f1']:.4f}")
        return best_name, best_model

    def get_confusion_matrix(self, model_name):
        """
        Build confusion matrix data for a model.

        CONCEPT: Confusion Matrix
        ──────────────────────────
        Shows where the model gets confused:

                     Predicted
                  Pos  Neg  Neu
        Actual Pos [85]  [5]  [3]  ← mostly correct
               Neg  [4] [72]  [8]  ← some confused with neutral
               Neu  [6] [10] [25]  ← hardest class (neutral is ambiguous)

        Diagonal = correct predictions
        Off-diagonal = mistakes

        The neutral class is always hardest because it's
        genuinely ambiguous — even humans disagree!
        """
        y_pred  = self.results[model_name]["y_pred"]
        labels  = sorted(self.y_test.unique())
        cm      = confusion_matrix(self.y_test, y_pred, labels=labels)
        return cm, labels

    def get_top_features(self, model_name, n=15):
        """
        Show the most important words for each sentiment class.
        Only works for Logistic Regression (has .coef_ attribute).

        CONCEPT: Model Interpretability
        ────────────────────────────────
        Knowing WHICH words drive predictions builds trust
        and helps you debug when the model goes wrong.
        """
        model = self.models.get(model_name)
        if not hasattr(model, "coef_"):
            print(f"  ℹ️  Feature importance not available for {model_name}")
            return {}

        feature_names = self.vectorizer.get_feature_names_out()
        classes       = model.classes_
        top_features  = {}

        print(f"\n  🔍 TOP FEATURES — {model_name}")
        for i, cls in enumerate(classes):
            # coef_ = learned weight for each feature per class
            # Higher weight = more associated with that class
            coefs    = model.coef_[i]
            top_idx  = np.argsort(coefs)[-n:][::-1]
            top_words = [(feature_names[j], round(float(coefs[j]), 3))
                         for j in top_idx]

            top_features[cls] = top_words
            print(f"\n  [{cls.upper()}] top words:")
            for word, weight in top_words[:10]:
                bar = "█" * int(abs(weight) * 3)
                print(f"    {word:<20} {weight:>6.3f}  {bar}")

        return top_features

    # ──────────────────────────────────────────────────────────
    #  STEP 5: Save & Load Models
    # ──────────────────────────────────────────────────────────

    def save_models(self, directory="models"):
        """
        Save trained models to disk using pickle.

        CONCEPT: Pickle (serialisation)
        ────────────────────────────────
        Training takes time. We don't want to retrain every time
        someone uses the app. pickle saves the model object to
        a file so we can reload it instantly later.

        "Serialisation" = converting a Python object → bytes → file
        "Deserialisation" = file → bytes → Python object

        We save BOTH the vectoriser and model:
          vectoriser → the learned vocabulary + TF-IDF weights
          model      → the learned classification weights
        """
        os.makedirs(directory, exist_ok=True)

        # Save vectoriser (needed to transform new text)
        with open(f"{directory}/vectorizer.pkl", "wb") as f:
            pickle.dump(self.vectorizer, f)

        # Save each model
        for name, model in self.models.items():
            filename = name.lower().replace(" ", "_") + ".pkl"
            with open(f"{directory}/{filename}", "wb") as f:
                pickle.dump(model, f)
            print(f"  💾 Saved: {directory}/{filename}")

        # Save metadata (results + class labels)
        metadata = {
            "results" : {k: {m: v for m, v in r.items() if m != "y_pred"}
                         for k, r in self.results.items()},
            "classes" : sorted(self.y_test.unique().tolist()),
        }
        with open(f"{directory}/metadata.pkl", "wb") as f:
            pickle.dump(metadata, f)

        print(f"  💾 Saved: {directory}/metadata.pkl")
        print(f"  ✅ All models saved to '{directory}/'")

    @staticmethod
    def load_model(model_name, directory="models"):
        """
        Load a saved model from disk.
        Static method — doesn't need an instance of the class.
        """
        filename = model_name.lower().replace(" ", "_") + ".pkl"
        with open(f"{directory}/{filename}", "rb") as f:
            return pickle.load(f)

    @staticmethod
    def load_vectorizer(directory="models"):
        """Load the saved TF-IDF vectoriser."""
        with open(f"{directory}/vectorizer.pkl", "rb") as f:
            return pickle.load(f)


# ══════════════════════════════════════════════════════════
if __name__ == "__main__":
    trainer = SentimentTrainer()

    (trainer
        .load_and_prepare()
        .vectorize()
        .train_logistic_regression()
        .train_naive_bayes()
        .evaluate()
    )

    trainer.cross_validate()
    trainer.get_best_model()
    trainer.get_top_features("Logistic Regression")

    print("\n💾 Saving models...")
    trainer.save_models()