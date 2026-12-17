# IMDB Movie Review Sentiment Analysis with a Transformer (DistilBERT)

Predict whether a movie review is **positive** or **negative**. This project compares a classic **TF-IDF + Logistic Regression** baseline with a fine-tuned **DistilBERT** transformer on the public Stanford IMDB 50k review dataset. The data is cleaned carefully (duplicates and train-test leakage removed), both models are scored on exactly the same test reviews, and the transformer's real mistakes are analysed.

![Python](https://img.shields.io/badge/Python-3.13-blue) ![PyTorch](https://img.shields.io/badge/PyTorch-2.x-orange) ![Transformers](https://img.shields.io/badge/Hugging%20Face-Transformers-yellow) ![scikit-learn](https://img.shields.io/badge/scikit--learn-1.x-f7931e)

## Problem
Online reviews are long and full of opinion, sarcasm and mixed feelings. The goal is a model that reads a review and returns its sentiment with a confidence score, and an honest measure of how much a pretrained transformer adds over a strong classic baseline.

## Dataset
- **Stanford Large Movie Review Dataset (IMDB)**, Maas et al., 2011: 25,000 train + 25,000 test labelled reviews, balanced positive / negative.
- Loaded automatically with Hugging Face `datasets` (`load_dataset("stanfordnlp/imdb")`). See [data/README.md](data/README.md) for the source, citation and download note.

## Data Cleaning
All 50,000 reviews were checked. Bad data was removed or flagged, never capped:

| Check | Result |
|---|---|
| Missing values / empty reviews | 0 / 0 |
| Reviews containing `<br />` HTML tags | 29,200 (58.40%), replaced with spaces |
| Exact duplicates within train / within test (after cleaning) | 299 removed |
| Test reviews that also appear in train (leakage) | 123 removed |
| Reviews with conflicting labels | 0 |
| Very short reviews (< 20 words) | 27 flagged, kept |
| **Final cleaned data** | **24,902 train + 24,676 test (422 rows removed)** |

Class balance after cleaning stays close to 50/50 (50.08% positive in train, 50.30% in test).

## Approach
1. **EDA**: class balance, word-count distribution (median 172 words, 28.20% of reviews longer than 256 words), WordPiece token lengths.
2. **Shared stratified split (seed 42)**: the project was run on a **CPU-only machine (8 cores, no CUDA GPU)**, so DistilBERT is fine-tuned on a reproducible stratified subset: **2,000 train / 500 validation / 1,000 test** reviews, with 0 overlap between them.
3. **Baseline**: `TfidfVectorizer` (unigrams + bigrams, `min_df=2`, `max_df=0.9`, sublinear TF) + `LogisticRegression`. Evaluated on the full cleaned data **and** on the exact same 2,000 / 1,000 split as DistilBERT.
4. **Transformer**: `distilbert-base-uncased` fine-tuned with PyTorch + Hugging Face `transformers`: `max_length=256`, batch size 16, AdamW (lr 2e-5, weight decay 0.01), linear schedule with 10% warm-up, gradient clipping, 3 epochs; the epoch with the lowest validation loss is kept.
5. **Evaluation**: Accuracy, Precision, Recall, F1, ROC-AUC, confusion matrices, ROC curves and error analysis of real misclassified reviews.

## Results
All numbers below come from the executed notebook.

| Model | Train reviews | Test reviews | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| TF-IDF + LogReg (full data) | 24,902 | 24,676 | 0.90 | 0.89 | 0.90 | 0.90 | 0.96 |
| TF-IDF + LogReg (full train, same 1k test) | 24,902 | 1,000 | 0.89 | 0.89 | 0.88 | 0.89 | 0.96 |
| TF-IDF + LogReg (matched split) | 2,000 | 1,000 | 0.85 | 0.84 | 0.85 | 0.85 | 0.93 |
| **DistilBERT fine-tuned (matched split)** | 2,000 | 1,000 | **0.87** | **0.85** | **0.90** | **0.88** | **0.95** |

DistilBERT training history (CPU, 15.30 minutes in total for the final run):

| Epoch | Train loss | Train acc | Val loss | Val acc |
|---:|---:|---:|---:|---:|
| 1 | 0.52 | 0.73 | 0.31 | 0.87 |
| 2 | 0.26 | 0.90 | 0.28 | 0.88 |
| 3 | 0.16 | 0.95 | 0.31 | 0.89 |

Best epoch by validation loss: **2** (restored before testing).

**Key findings**
- On the same 2,000 training reviews and the same 1,000 test reviews, DistilBERT beats the baseline by 0.03 accuracy, 0.03 F1 and 0.02 ROC-AUC, and makes 126 errors versus 154.
- The baseline trained on all 24,902 reviews scores 0.89 accuracy and 0.96 ROC-AUC on the same 1,000 test reviews, i.e. more training data helps the simple model a lot. Fine-tuning DistilBERT on the full data needs a GPU and was not run here.
- DistilBERT's error rate was 18.39% on reviews longer than 256 tokens versus 8.96% on shorter ones (an association in this sample; long reviews are truncated).
- Its most confident mistakes include irony ("so bad it's actually good"), reviews that praise a different film before criticising this one, and plot summaries full of negative words about the characters.
- 34 of the 126 wrong predictions had confidence of 0.90 or more, so confidence scores should not be read as guarantees.

## Project Structure
```
imdb-sentiment-transformer/
├── imdb_sentiment_transformer.ipynb   # full analysis, executed end to end with outputs
├── src/
│   ├── __init__.py
│   └── predict.py                     # SentimentPredictor class + command-line tool
├── data/
│   └── README.md                      # dataset source, citation, automatic download
├── models/                            # fine-tuned DistilBERT (created by the notebook, git-ignored)
├── requirements.txt
├── .gitignore
└── README.md
```

## How to Run
```bash
git clone https://github.com/Augsat3/imdb-sentiment-transformer.git
cd imdb-sentiment-transformer
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Run the notebook end to end (downloads the data, trains and saves the model to models/distilbert_imdb)
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 imdb_sentiment_transformer.ipynb
# or open it interactively
jupyter notebook imdb_sentiment_transformer.ipynb
```
On an 8-core CPU the full notebook takes about 20 minutes (most of it DistilBERT fine-tuning). With a CUDA GPU it runs on the GPU automatically; increase `N_TRAIN`, `N_VAL` and `N_TEST` to fine-tune on more data.

### Predict new reviews
```bash
python src/predict.py "An absolute masterpiece. The performances were moving and the score gave me chills." "A complete waste of two hours."
python src/predict.py --file my_reviews.txt     # one review per line
```
```python
from src.predict import SentimentPredictor
predictor = SentimentPredictor("models/distilbert_imdb")
predictor.predict(["Loved every minute of it."])
# [{'text': 'Loved every minute of it.', 'label': 'positive', 'confidence': ..., 'prob_positive': ...}]
```

Example output (real run of the command-line tool):

```text
$ python src/predict.py "An absolute masterpiece. The performances were moving and the score gave me chills." \
      "A complete waste of two hours. The plot made no sense and the acting was wooden." \
      "The first half dragged and the dialogue was clumsy, but the ending was genuinely beautiful." \
      "Great cast, beautiful sets, yet somehow I felt nothing at all by the end." \
      "An instant classic<br /><br />I would watch it again!" "Terrible, boring and predictable."
POSITIVE | confidence 0.95 | P(positive) 0.95 | An absolute masterpiece. The performances were moving and the score gave me c...
NEGATIVE | confidence 0.95 | P(positive) 0.05 | A complete waste of two hours. The plot made no sense and the acting was wooden.
POSITIVE | confidence 0.80 | P(positive) 0.80 | The first half dragged and the dialogue was clumsy, but the ending was genuin...
POSITIVE | confidence 0.87 | P(positive) 0.87 | Great cast, beautiful sets, yet somehow I felt nothing at all by the end.
POSITIVE | confidence 0.91 | P(positive) 0.91 | An instant classic I would watch it again!
NEGATIVE | confidence 0.94 | P(positive) 0.06 | Terrible, boring and predictable.
```

The clear positive and negative reviews are classified correctly with high confidence. The two mixed reviews show a limitation: the review that ends positively is labelled positive (0.80), but "Great cast, beautiful sets, yet somehow I felt nothing at all by the end." is also labelled positive (0.87), although its overall tone is negative. HTML `<br />` tags are stripped before prediction, as in training.

## Limitations
- DistilBERT was fine-tuned on 2,000 reviews because of CPU-only hardware; results on the full training set were not measured.
- Only the first 256 tokens of each review are used (39.75% of training-subset reviews are longer).
- The shared test subset has 1,000 reviews, so small metric differences carry sampling uncertainty.
- IMDB has no neutral reviews; the model always answers positive or negative, and mixed reviews can be misclassified (see the prediction example above).

## References
- Maas, A. L., Daly, R. E., Pham, P. T., Huang, D., Ng, A. Y., & Potts, C. (2011). *Learning Word Vectors for Sentiment Analysis.* ACL-HLT 2011.
- Sanh, V., Debut, L., Chaumond, J., & Wolf, T. (2019). *DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter.* arXiv:1910.01108.
- Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding.* NAACL 2019.
- Vaswani, A., et al. (2017). *Attention Is All You Need.* NeurIPS 2017.

## Author
**Aravinth Rajendran** · [github.com/Augsat3](https://github.com/Augsat3)
