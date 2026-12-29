"""
predict.py
----------
STEP 4 of the pipeline: Output Generation.

Loads the saved best model and detects the language of new text,
showing the predicted language, a confidence score, and the
rule-based result side by side.
"""

import joblib

import config
from rule_based_detector import detect_language_rule_based, urdu_script_ratio
from utils import use_utf8_console

# Example sentences used for the demo (none of them are in the dataset)
DEMO_SENTENCES = [
    "Natural language processing is a branch of artificial intelligence.",
    "The weather is really nice today, let's go for a walk.",
    "I have an exam tomorrow and I haven't studied anything yet.",
    "قدرتی زبان کی پروسیسنگ مصنوعی ذہانت کی ایک شاخ ہے۔",
    "آج موسم بہت اچھا ہے، چلو سیر کرنے چلتے ہیں۔",
    "کل میرا امتحان ہے اور میں نے ابھی تک کچھ نہیں پڑھا۔",
    # Urdu sentence that also contains English words (code-mixing)
    "میرا laptop اور mobile phone دونوں خراب ہو گئے ہیں۔",
]


def load_model():
    """Load the trained pipeline saved by train_models.py."""
    if not config.MODEL_FILE.exists():
        raise FileNotFoundError(
            "Trained model not found. Run the 'Train & evaluate' step first."
        )
    try:
        saved = joblib.load(config.MODEL_FILE)
        return saved["model_name"], saved["pipeline"]
    except Exception as error:  # a damaged file can fail in many different ways
        raise RuntimeError(
            "The saved model could not be loaded. Run 'Train & evaluate' again."
        ) from error


def detect_language(text, pipeline):
    """Predict the language of one text.

    Returns (predicted_label, confidence, probabilities_per_label).
    Text without any English or Urdu letters gives ("Unknown", None, None),
    because the model would only be guessing.
    """
    if urdu_script_ratio(text) is None:
        return "Unknown", None, None

    probabilities = pipeline.predict_proba([text])[0]
    class_probabilities = dict(zip(pipeline.classes_, probabilities))
    predicted_label = max(class_probabilities, key=class_probabilities.get)
    return predicted_label, class_probabilities[predicted_label], class_probabilities


def print_prediction(text, pipeline):
    """Print the ML prediction, confidence and the rule-based result for a text."""
    predicted_label, confidence, class_probabilities = detect_language(text, pipeline)
    rule_label, rule_reason = detect_language_rule_based(text)

    print(f"\n  Text          : {text}")
    if predicted_label == "Unknown":
        print("  ML prediction : Unknown  (no English or Urdu letters found)")
    else:
        print(f"  ML prediction : {predicted_label}  (confidence {confidence:.1%})")
        print("  Probabilities : " + ", ".join(
            f"{label} {class_probabilities[label]:.1%}" for label in config.LABELS
        ))
    print(f"  Rule-based    : {rule_label}  ({rule_reason})")


def run_demo(pipeline):
    """Show predictions for a fixed list of example sentences."""
    for sentence in DEMO_SENTENCES:
        print_prediction(sentence, pipeline)


def run_interactive(pipeline):
    """Let the user type sentences and see the detected language."""
    print("\nType a sentence and press Enter (type 'exit' to go back).")
    while True:
        try:
            user_text = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):  # Ctrl+Z or Ctrl+C
            print()
            break
        if user_text.lower() in {"exit", "quit", "q"}:
            break
        if not user_text:
            print("  Please type some text.")
            continue
        print_prediction(user_text, pipeline)


if __name__ == "__main__":
    use_utf8_console()
    model_name, trained_pipeline = load_model()
    print(f"Loaded model: {model_name}")
    run_demo(trained_pipeline)
