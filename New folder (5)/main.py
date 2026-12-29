"""
main.py
-------
Language Detection: English vs Urdu
NLP Course Project

Run this file and choose a step from the menu:
    python main.py
"""

import sys
from pathlib import Path

# Make the modules inside src/ importable
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import predict  # noqa: E402
import prepare_dataset  # noqa: E402
import train_models  # noqa: E402
from preprocessing import show_preprocessing_steps  # noqa: E402
from utils import use_utf8_console  # noqa: E402

PREPROCESSING_EXAMPLES = [
    "The movies were AMAZING!!! I watched 3 of them yesterday.",
    "یہ فلم بہت اچھی تھی، میں نے اسے دو بار دیکھا۔",
]

MENU = """
==================================================
        LANGUAGE DETECTION: English | Urdu
==================================================
  1. Prepare dataset
  2. Show text preprocessing steps
  3. Train & evaluate models
  4. Run demo predictions
  5. Detect language of your own text
  0. Exit
"""


def main():
    while True:
        print(MENU)
        choice = input("Choose an option: ").strip()

        try:
            if choice == "1":
                prepare_dataset.main()
            elif choice == "2":
                for sentence in PREPROCESSING_EXAMPLES:
                    print()
                    show_preprocessing_steps(sentence)
            elif choice == "3":
                train_models.main()
            elif choice == "4":
                model_name, pipeline = predict.load_model()
                print(f"Using model: {model_name}")
                predict.run_demo(pipeline)
            elif choice == "5":
                model_name, pipeline = predict.load_model()
                print(f"Using model: {model_name}")
                predict.run_interactive(pipeline)
            elif choice == "0":
                print("Goodbye!")
                break
            else:
                print("Invalid option, please choose 0-5.")
        except PermissionError as error:
            print(f"\n[!] Cannot open {error.filename}")
            print("    Close the file if it is open in Excel, then try again.")
        except (OSError, RuntimeError) as error:
            print(f"\n[!] {error}")


if __name__ == "__main__":
    use_utf8_console()
    try:
        main()
    except (EOFError, KeyboardInterrupt):  # Ctrl+Z or Ctrl+C
        print("\nGoodbye!")
