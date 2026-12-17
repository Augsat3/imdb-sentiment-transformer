"""Sentiment inference for the fine-tuned DistilBERT IMDB model.

Usage examples (run from the project root):
    python src/predict.py "An absolute masterpiece with brilliant acting."
    python src/predict.py --file my_reviews.txt          # one review per line
    python src/predict.py --model-dir models/distilbert_imdb "Not worth the ticket."

In Python:
    from src.predict import SentimentPredictor
    predictor = SentimentPredictor()
    predictor.predict(["Loved it!", "Boring and far too long."])
"""

import argparse
import re
import sys
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

DEFAULT_MODEL_DIR = Path(__file__).resolve().parent.parent / "models" / "distilbert_imdb"
MAX_LENGTH = 256


def clean_review(text: str) -> str:
    """Apply the same cleaning used in training: strip <br /> tags and extra spaces."""
    text = re.sub(r"<br\s*/?>", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


class SentimentPredictor:
    """Loads the fine-tuned DistilBERT model once and predicts sentiment for new reviews."""

    def __init__(self, model_dir=DEFAULT_MODEL_DIR, max_length: int = MAX_LENGTH, device: str | None = None):
        model_dir = Path(model_dir)
        if not (model_dir / "config.json").exists():
            raise FileNotFoundError(
                f"No fine-tuned model found at {model_dir}. "
                "Run imdb_sentiment_transformer.ipynb first to train and save it."
            )
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(self.device)
        self.model.eval()
        self.max_length = max_length

    @torch.no_grad()
    def predict(self, texts, batch_size: int = 16) -> list[dict]:
        """Return a list of dicts with label, confidence and positive-class probability."""
        if isinstance(texts, str):
            texts = [texts]
        results = []
        for start in range(0, len(texts), batch_size):
            chunk = [clean_review(t) for t in texts[start:start + batch_size]]
            encoded = self.tokenizer(
                chunk, truncation=True, max_length=self.max_length, padding=True, return_tensors="pt"
            ).to(self.device)
            probs = torch.softmax(self.model(**encoded).logits, dim=-1).cpu()
            for text, p in zip(chunk, probs):
                idx = int(p.argmax())
                results.append({
                    "text": text,
                    "label": self.model.config.id2label[idx],
                    "confidence": round(float(p[idx]), 2),
                    "prob_positive": round(float(p[1]), 2),
                })
        return results


def main() -> int:
    parser = argparse.ArgumentParser(description="Predict IMDB-style review sentiment with fine-tuned DistilBERT.")
    parser.add_argument("reviews", nargs="*", help="One or more review texts (wrap each in quotes).")
    parser.add_argument("--file", help="Text file with one review per line.")
    parser.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR), help="Folder with the saved model.")
    args = parser.parse_args()

    texts = list(args.reviews)
    if args.file:
        texts += [line.strip() for line in Path(args.file).read_text(encoding="utf-8").splitlines() if line.strip()]
    if not texts:
        parser.error("Give at least one review or --file.")

    try:
        predictor = SentimentPredictor(args.model_dir)
    except FileNotFoundError as err:
        print(err, file=sys.stderr)
        return 1

    for r in predictor.predict(texts):
        snippet = r["text"] if len(r["text"]) <= 80 else r["text"][:77] + "..."
        print(f"{r['label'].upper():8s} | confidence {r['confidence']:.2f} | P(positive) {r['prob_positive']:.2f} | {snippet}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
