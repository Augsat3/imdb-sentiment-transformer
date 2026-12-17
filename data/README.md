# Data: Stanford IMDB Large Movie Review Dataset

## Source
- **Dataset:** Large Movie Review Dataset v1.0 (IMDB), 50,000 labelled movie reviews (25,000 train + 25,000 test), balanced positive / negative, plus 50,000 unlabelled reviews (not used here).
- **Original page:** https://ai.stanford.edu/~amaas/data/sentiment/
- **Hugging Face Hub copy used by this project:** https://huggingface.co/datasets/stanfordnlp/imdb

## Automatic download
You do **not** need to download anything by hand. The notebook loads the data with:

```python
from datasets import load_dataset
raw = load_dataset("stanfordnlp/imdb")
```

On first run this downloads about 80 MB and caches it in the Hugging Face cache folder (`~/.cache/huggingface/datasets`, or the folder set by `HF_HOME`). Later runs reuse the cache. No data files are committed to this repository (`data/*.csv` and `data/*.parquet` are git-ignored).

## Labels
- `0` = negative review (IMDB rating <= 4 out of 10)
- `1` = positive review (IMDB rating >= 7 out of 10)

## Citation
Andrew L. Maas, Raymond E. Daly, Peter T. Pham, Dan Huang, Andrew Y. Ng, and Christopher Potts. 2011. *Learning Word Vectors for Sentiment Analysis.* In Proceedings of the 49th Annual Meeting of the Association for Computational Linguistics: Human Language Technologies (ACL-HLT 2011), pages 142-150, Portland, Oregon, USA.

```bibtex
@InProceedings{maas-EtAl:2011:ACL-HLT2011,
  author    = {Maas, Andrew L. and Daly, Raymond E. and Pham, Peter T. and Huang, Dan and Ng, Andrew Y. and Potts, Christopher},
  title     = {Learning Word Vectors for Sentiment Analysis},
  booktitle = {Proceedings of the 49th Annual Meeting of the Association for Computational Linguistics: Human Language Technologies},
  month     = {June},
  year      = {2011},
  address   = {Portland, Oregon, USA},
  publisher = {Association for Computational Linguistics},
  pages     = {142--150},
  url       = {http://www.aclweb.org/anthology/P11-1015}
}
```

Please follow the dataset authors' terms and cite the paper above when using the data.
