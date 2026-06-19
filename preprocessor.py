import re           # Built-in: Regular Expressions
import string       # Built-in: string constants (punctuation etc.)
import pandas as pd
import numpy as np

import nltk
from nltk.corpus   import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem     import WordNetLemmatizer


class TextPreprocessor:
    """
    Cleans and normalises raw text for NLP tasks.

    CONCEPT: Why preprocess text?
    ──────────────────────────────
    Raw text is messy:
      "This movie was AMAZING!!! 😍 I loved it sooooo much!!!"

    ML models can't work with this directly — they need clean,
    consistent tokens:
      ["amaz", "movi", "love", "much"]

    Each preprocessing step removes noise so the model can
    focus on MEANING, not formatting/punctuation/case.

    CONCEPT: The NLP Pipeline
    ──────────────────────────
    Raw text
      → Lowercase          "AMAZING" → "amazing"
      → Remove noise       "sooooo!!!" → "so"
      → Tokenise           "I loved it" → ["I", "loved", "it"]
      → Remove stopwords   ["I", "loved", "it"] → ["loved"]
      → Lemmatise          ["loved"] → ["love"]
      → Rejoin             "love"
    """

    def __init__(self):
        # NLTK tools
        # WordNetLemmatizer converts words to base form:
        #   "running" → "run", "better" → "good", "loved" → "love"
        self.lemmatizer = WordNetLemmatizer()

        # Stopwords are common words that carry no sentiment meaning:
        # "the", "is", "a", "an", "in", "on", "at", "to", "was" ...
        # We remove them so the model focuses on meaningful words
        self.stop_words = set(stopwords.words("english"))

        # Keep negations — "not", "no", "never" CHANGE sentiment!
        # "not good" ≠ "good" — so we must KEEP these words
        self.negations = {"not", "no", "never", "nor", "neither",
                          "nothing", "nobody", "nowhere", "hardly",
                          "barely", "scarcely", "doesn't", "isn't",
                          "wasn't", "shouldn't", "wouldn't", "couldn't",
                          "won't", "can't", "don't"}
        self.stop_words -= self.negations   # Remove negations from stop list

    # ──────────────────────────────────────────────────────────
    #  INDIVIDUAL CLEANING STEPS
    # ──────────────────────────────────────────────────────────

    def to_lowercase(self, text):
        """
        Convert all text to lowercase.

        WHY: "Amazing" and "amazing" are the same word.
        Without this, the model treats them as different.
        """
        return text.lower()

    def remove_urls(self, text):
        """
        Remove web URLs.

        CONCEPT: Regular Expressions (regex)
        ─────────────────────────────────────
        regex lets you find/replace PATTERNS in text.

        re.sub(pattern, replacement, text)
          = "Find all matches of pattern, replace with replacement"

        r"http\S+"  means:
          http     = literal "http"
          \S+      = one or more non-whitespace characters

        So it matches: "http://anything.com/blah?q=123"
        """
        return re.sub(r"http\S+|www\S+", "", text)

    def remove_html(self, text):
        """
        Remove HTML tags like <br>, <b>, </div>.

        r"<.*?>"  means:
          <    = literal opening angle bracket
          .*?  = any characters (non-greedy — stops at first >)
          >    = literal closing angle bracket
        """
        return re.sub(r"<.*?>", "", text)

    def remove_punctuation(self, text):
        """
        Remove punctuation marks.

        CONCEPT: string.punctuation
        Contains: !"#$%&'()*+,-./:;<=>?@[\]^_`{|}~

        str.translate() replaces characters based on a mapping.
        str.maketrans("", "", chars_to_remove) builds a map
        that deletes the specified characters.
        """
        return text.translate(str.maketrans("", "", string.punctuation))

    def remove_numbers(self, text):
        """
        Remove standalone numbers (keep words like "2fast").

        r"\b\d+\b"  means:
          \b   = word boundary (space/start/end)
          \d+  = one or more digits
          \b   = word boundary
        """
        return re.sub(r"\b\d+\b", "", text)

    def remove_extra_spaces(self, text):
        """
        Collapse multiple spaces into one and strip edges.

        r"\s+"  = one or more whitespace characters (space, tab, newline)
        """
        return re.sub(r"\s+", " ", text).strip()

    def expand_contractions(self, text):
        """
        Expand common contractions.

        WHY: "won't" → "will not", "can't" → "cannot"
        This helps the model understand negations clearly.
        """
        # CONCEPT: Dictionary for find-and-replace
        contractions = {
            "won't"   : "will not",
            "can't"   : "cannot",
            "n't"     : " not",
            "'re"     : " are",
            "'s"      : " is",
            "'d"      : " would",
            "'ll"     : " will",
            "'ve"     : " have",
            "'m"      : " am",
            "i'm"     : "i am",
            "it's"    : "it is",
            "that's"  : "that is",
            "there's" : "there is",
        }
        for contraction, expansion in contractions.items():
            text = text.replace(contraction, expansion)
        return text

    def tokenize(self, text):
        """
        Split text into individual words (tokens).

        CONCEPT: Tokenisation
        ─────────────────────
        "I loved this movie" → ["I", "loved", "this", "movie"]

        word_tokenize() is smarter than text.split():
          - Handles punctuation correctly
          - "don't" → ["do", "n't"]  (not ["don't"])
          - "U.S.A." → ["U.S.A."]    (keeps abbreviations)
        """
        return word_tokenize(text)

    def remove_stopwords(self, tokens):
        """
        Remove common words that carry no meaning.

        CONCEPT: List comprehension with condition
        [word for word in tokens if word NOT in stop_words]

        EXAMPLE:
          Input:  ["i", "loved", "this", "movie", "so", "much"]
          Stops:  {"i", "this", "so", "much"}
          Output: ["loved", "movie"]
        """
        return [
            word for word in tokens
            if word not in self.stop_words
            and len(word) > 1          # Remove single characters
        ]

    def lemmatize(self, tokens):
        """
        Convert words to their base (dictionary) form.

        CONCEPT: Lemmatisation vs Stemming
        ────────────────────────────────────
        Stemming (crude): cuts off word endings
          "running" → "run" ✅
          "better"  → "better" ❌ (misses it)
          "studies" → "studi" ❌ (not a real word)

        Lemmatisation (smart): uses a dictionary
          "running" → "run" ✅
          "better"  → "good" ✅
          "studies" → "study" ✅

        We use lemmatisation — more accurate for NLP.

        pos="v" means treat words as verbs when possible
        This helps: "loved" → "love" (verb form)
        """
        return [self.lemmatizer.lemmatize(word, pos="v") for word in tokens]

    # ──────────────────────────────────────────────────────────
    #  MAIN PIPELINE — puts all steps together
    # ──────────────────────────────────────────────────────────

    def clean(self, text, return_tokens=False):
        """
        Run the full cleaning pipeline on one piece of text.

        CONCEPT: Pipeline pattern
        ──────────────────────────
        Each step's OUTPUT becomes the next step's INPUT.
        Like an assembly line — each station does one job.

        text → lowercase → expand → urls → html →
             → punctuation → numbers → spaces →
             → tokenize → stopwords → lemmatize → result
        """
        if not isinstance(text, str) or not text.strip():
            return [] if return_tokens else ""

        # Apply each step in sequence
        text = self.to_lowercase(text)
        text = self.expand_contractions(text)
        text = self.remove_urls(text)
        text = self.remove_html(text)
        text = self.remove_punctuation(text)
        text = self.remove_numbers(text)
        text = self.remove_extra_spaces(text)

        # Tokenise → list of words
        tokens = self.tokenize(text)

        # Remove stopwords
        tokens = self.remove_stopwords(tokens)

        # Lemmatise
        tokens = self.lemmatize(tokens)

        if return_tokens:
            return tokens

        # Rejoin tokens into a single clean string
        return " ".join(tokens)

    def clean_series(self, series):
        """
        Clean an entire pandas Series of texts at once.

        CONCEPT: .apply() — apply a function to every row
        series.apply(func) = [func(item) for item in series]

        Much cleaner than writing a loop!
        """
        return series.apply(self.clean)

    def get_vocab_stats(self, series):
        """
        Analyse vocabulary of a text Series.
        Returns word frequency counts.

        CONCEPT: str.split() + pd.Series + value_counts()
        We split every review into words, flatten them,
        and count how often each word appears.
        """
        # Clean first
        cleaned = self.clean_series(series)

        # CONCEPT: str.split() — split on whitespace
        # .explode() — turn a list column into individual rows
        # So ["love movie", "great film"] → ["love", "movie", "great", "film"]
        all_words = cleaned.str.split().explode()

        return all_words.value_counts()


# ══════════════════════════════════════════════════════════
#  Test it directly
# ══════════════════════════════════════════════════════════
if __name__ == "__main__":
    prep = TextPreprocessor()

    test_reviews = [
        "This movie was ABSOLUTELY AMAZING!!! I loved it so much!!!",
        "Terrible experience. Completely disappointed. Won't be back.",
        "It was okay. Nothing special but didn't hate it.",
        "I can't believe how BAD this was. Don't waste your money!!!",
        "The <b>best</b> film I've seen at http://movies.com this year!",
    ]

    print("="*60)
    print("  NLP PREPROCESSING PIPELINE DEMO")
    print("="*60)

    for review in test_reviews:
        cleaned = prep.clean(review)
        tokens  = prep.clean(review, return_tokens=True)
        print(f"\n  ORIGINAL : {review}")
        print(f"  CLEANED  : {cleaned}")
        print(f"  TOKENS   : {tokens}")

    # Test on full dataset
    print("\n" + "="*60)
    print("  CLEANING FULL DATASET")
    print("="*60)

    df = pd.read_csv("data/reviews.csv")
    df["clean_review"] = prep.clean_series(df["review"])

    print(f"\n  Total reviews cleaned: {len(df)}")
    print(f"\n  Before: {df['review'].iloc[0]}")
    print(f"  After:  {df['clean_review'].iloc[0]}")

    print("\n  Top 15 most common words:")
    vocab = prep.get_vocab_stats(df["review"])
    print(vocab.head(15).to_string())