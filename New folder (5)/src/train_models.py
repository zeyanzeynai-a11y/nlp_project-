"""
train_models.py
---------------
STEP 3 (b) of the pipeline: Machine Learning models + evaluation.

    Features : TF-IDF of character n-grams (1 to 3 characters)
    Models   : Naive Bayes, Logistic Regression, Support Vector Machine
    Baseline : the rule-based detector from rule_based_detector.py

Outputs (saved in results/ and models/):
    - accuracy / precision / recall / F1 for every model
    - confusion matrix images
    - model comparison bar chart
    - most informative character n-grams per language
    - experiment: does stopword removal + stemming help or hurt?
    - accuracy on a small extra test set of mixed English/Urdu sentences
    - the best model saved to models/language_detector.joblib
"""

import joblib
import matplotlib

matplotlib.use("Agg")  # save plots to files without opening a window
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

import config
from preprocessing import clean_text, preprocess_text
from rule_based_detector import detect_language_rule_based
from utils import read_csv_file, use_utf8_console


# ---------------------------------------------------------------------------
# 1. Data
# ---------------------------------------------------------------------------
def load_and_split_dataset():
    """Load the prepared dataset and split it into train and test sets."""
    if not config.DATASET_FILE.exists():
        raise FileNotFoundError(
            "Dataset not found. Run the 'Prepare dataset' step first."
        )
    dataset = read_csv_file(config.DATASET_FILE)
    return train_test_split(
        dataset["text"],
        dataset["label"],
        test_size=config.TEST_SIZE,
        stratify=dataset["label"],          # keep class balance in both sets
        random_state=config.RANDOM_STATE,
    )


# ---------------------------------------------------------------------------
# 2. Models
# ---------------------------------------------------------------------------
def build_vectorizer(text_preprocessor=clean_text):
    """TF-IDF over character n-grams.

    Character n-grams (e.g. "th", "the", "ing", "ہے") work better than whole
    words for language detection: they capture spelling patterns and still
    work for words the model has never seen before.
    """
    return TfidfVectorizer(
        preprocessor=text_preprocessor,  # our cleaning function from Step 2
        analyzer="char_wb",              # character n-grams inside word boundaries
        ngram_range=(1, 3),
        min_df=2,                        # ignore n-grams seen only once
        sublinear_tf=True,
    )


def build_models():
    """Return the three classifiers, each wrapped in a TF-IDF pipeline.

    fit_intercept=False: the intercept is a fixed push towards one class. Our
    classes are balanced, so it is not needed, and with it very short English
    text such as "hmm" was predicted as Urdu.
    """
    classifiers = {
        "Naive Bayes": MultinomialNB(),
        "Logistic Regression": LogisticRegression(max_iter=1000, fit_intercept=False),
        # LinearSVC has no probabilities; calibration adds them so we can
        # show a confidence score for SVM predictions too.
        "SVM": CalibratedClassifierCV(LinearSVC(fit_intercept=False), cv=3),
    }
    return {
        name: Pipeline([("tfidf", build_vectorizer()), ("classifier", classifier)])
        for name, classifier in classifiers.items()
    }


# ---------------------------------------------------------------------------
# 3. Evaluation helpers
# ---------------------------------------------------------------------------
def evaluate_predictions(model_name, true_labels, predicted_labels):
    """Print a classification report and return the main metrics as a dict."""
    print(f"\n===== {model_name} =====")
    print(classification_report(true_labels, predicted_labels,
                                labels=config.LABELS, digits=4, zero_division=0))

    precision, recall, f1_score, _ = precision_recall_fscore_support(
        true_labels, predicted_labels, labels=config.LABELS,
        average="macro", zero_division=0,
    )
    return {
        "Model": model_name,
        "Accuracy": accuracy_score(true_labels, predicted_labels),
        "Precision": precision,
        "Recall": recall,
        "F1-score": f1_score,
    }


def plot_confusion_matrix(model_name, true_labels, predicted_labels):
    """Save a confusion matrix heatmap for one model."""
    matrix = confusion_matrix(true_labels, predicted_labels, labels=config.LABELS)
    figure, axis = plt.subplots(figsize=(5.5, 4.5))
    sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=config.LABELS, yticklabels=config.LABELS, ax=axis)
    axis.set_title(f"Confusion Matrix - {model_name}")
    axis.set_xlabel("Predicted language")
    axis.set_ylabel("Actual language")
    figure.tight_layout()
    file_name = model_name.lower().replace(" ", "_").replace("-", "_")
    figure.savefig(config.RESULTS_DIR / f"confusion_matrix_{file_name}.png", dpi=150)
    plt.close(figure)


def plot_model_comparison(results_table):
    """Save a bar chart comparing all models on Accuracy and macro F1-score (%)."""
    chart_data = results_table.set_index("Model")[["Accuracy", "F1-score"]] * 100
    axis = chart_data.plot(kind="bar", figsize=(9, 5), rot=0, width=0.7,
                           color=["#4C72B0", "#DD8452"])
    axis.set_title("Model Comparison on Test Set", pad=12)
    axis.set_ylabel("Score (%)")
    axis.set_xlabel("")
    axis.set_ylim(max(0.0, chart_data.values.min() - 5), 101)
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=2, frameon=False)
    for bar_group in axis.containers:
        axis.bar_label(bar_group, fmt="%.1f", fontsize=9, padding=2)
    plt.tight_layout()
    plt.savefig(config.RESULTS_DIR / "model_comparison.png", dpi=150)
    plt.close()


def save_top_features(logistic_regression_pipeline, top_n=15):
    """Show which character n-grams the Logistic Regression model relies on most.

    This makes the model interpretable: we can see *why* it picks a language.
    """
    vectorizer = logistic_regression_pipeline.named_steps["tfidf"]
    classifier = logistic_regression_pipeline.named_steps["classifier"]
    feature_names = vectorizer.get_feature_names_out()

    # With two classes, scikit-learn stores a single row of weights:
    # positive weights point to the second class, negative to the first.
    weights_per_class = {
        classifier.classes_[0]: -classifier.coef_[0],
        classifier.classes_[1]: classifier.coef_[0],
    }

    lines = []
    for label, weights in weights_per_class.items():
        top_indices = weights.argsort()[::-1][:top_n]
        top_ngrams = [repr(feature_names[i]) for i in top_indices]
        lines.append(f"{label}: {', '.join(top_ngrams)}")

    print("\nMost informative character n-grams (Logistic Regression):")
    for line in lines:
        print("  " + line)
    (config.RESULTS_DIR / "top_features.txt").write_text(
        "\n".join(lines), encoding="utf-8"
    )


def run_preprocessing_experiment(train_texts, test_texts, train_labels, test_labels):
    """Compare light cleaning vs. full preprocessing (stopwords removed + stemming).

    Stopwords such as "the", "is", "ہے" are very frequent and very
    language-specific, so removing them may actually hurt language detection.
    """
    results = []
    for setting_name, preprocessor in [
        ("Cleaning only", clean_text),
        ("Full preprocessing (stopwords removed + lemmatized + stemmed)", preprocess_text),
    ]:
        pipeline = Pipeline([
            ("tfidf", build_vectorizer(preprocessor)),
            ("classifier", LogisticRegression(max_iter=1000, fit_intercept=False)),
        ])
        pipeline.fit(train_texts, train_labels)
        accuracy = accuracy_score(test_labels, pipeline.predict(test_texts))
        results.append({"Setting": setting_name, "Accuracy": accuracy})

    experiment_table = pd.DataFrame(results)
    print("\nExperiment - effect of preprocessing (Logistic Regression):")
    print(experiment_table.to_string(index=False, float_format="%.4f"))
    experiment_table.to_csv(config.RESULTS_DIR / "preprocessing_experiment.csv",
                            index=False)


def evaluate_on_mixed_text(trained_models):
    """Test every method on hand-written sentences that mix both languages.

    The normal test set is easy because the two scripts are different. These
    sentences are harder: each one contains words from both languages, and its
    label is the language of the sentence itself.
    """
    mixed_text = read_csv_file(config.MIXED_TEXT_FILE)
    rule_based = [detect_language_rule_based(text)[0] for text in mixed_text["text"]]
    accuracies = {"Rule-Based": accuracy_score(mixed_text["label"], rule_based)}
    for model_name, pipeline in trained_models.items():
        predictions = pipeline.predict(mixed_text["text"])
        accuracies[model_name] = accuracy_score(mixed_text["label"], predictions)
    return accuracies


def choose_best_model(results_table):
    """Pick the ML model with the best F1-score; mixed-text accuracy breaks ties."""
    ml_results = results_table[results_table["Model"] != "Rule-Based"]
    ranked = ml_results.sort_values(
        ["F1-score", "Mixed-text accuracy"], ascending=False, kind="stable"
    )
    return ranked.iloc[0]["Model"]


# ---------------------------------------------------------------------------
# 4. Main training routine
# ---------------------------------------------------------------------------
def main():
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)

    train_texts, test_texts, train_labels, test_labels = load_and_split_dataset()
    print(f"Training sentences: {len(train_texts)} | Test sentences: {len(test_texts)}")

    all_results = []

    # --- Baseline: rule-based detector (no training needed) ---
    rule_based_predictions = [detect_language_rule_based(text)[0] for text in test_texts]
    all_results.append(
        evaluate_predictions("Rule-Based", test_labels, rule_based_predictions)
    )
    plot_confusion_matrix("Rule-Based", test_labels, rule_based_predictions)

    # --- Machine learning models ---
    trained_models = {}
    for model_name, pipeline in build_models().items():
        print(f"\nTraining {model_name} ...")
        pipeline.fit(train_texts, train_labels)
        predictions = pipeline.predict(test_texts)
        all_results.append(evaluate_predictions(model_name, test_labels, predictions))
        plot_confusion_matrix(model_name, test_labels, predictions)
        trained_models[model_name] = pipeline

    # --- Compare everything ---
    results_table = pd.DataFrame(all_results)
    mixed_text_accuracies = evaluate_on_mixed_text(trained_models)
    results_table["Mixed-text accuracy"] = results_table["Model"].map(mixed_text_accuracies)
    print("\n===== Summary (macro-averaged) =====")
    print(results_table.to_string(index=False, float_format="%.4f"))

    # --- Save the best model first, so it is kept even if a report file is locked ---
    best_model_name = choose_best_model(results_table)
    joblib.dump(
        {"model_name": best_model_name, "pipeline": trained_models[best_model_name]},
        config.MODEL_FILE,
    )
    print(f"\nBest model: {best_model_name} -> saved to {config.MODEL_FILE}")

    results_table.to_csv(config.RESULTS_DIR / "model_comparison.csv", index=False)
    plot_model_comparison(results_table)

    # --- Interpretability + preprocessing experiment ---
    save_top_features(trained_models["Logistic Regression"])
    run_preprocessing_experiment(train_texts, test_texts, train_labels, test_labels)

    print(f"\nCharts and metrics saved in: {config.RESULTS_DIR}")


if __name__ == "__main__":
    use_utf8_console()
    main()
