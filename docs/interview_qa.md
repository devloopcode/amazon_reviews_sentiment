# Interview Q&A

Likely questions and short answers. It grows at every step.

## Setup / project framing

**Q: How did you make your project reproducible?**
A: A virtual environment with pinned versions in `requirements.txt`, one `config.py` for paths and the random seed (42), and seeds set for Python, NumPy and PyTorch. All numbers in the docs and README come from code that was run and are saved to `reports/metrics.json`.

**Q: Why did you build both a classical model and a neural network?**
A: TF-IDF with a linear model is a strong, fast and interpretable baseline for text. A neural net can capture word order and meaning, but it's more expensive. Training both on the same split shows whether the extra complexity pays off.

**Q: Why not use accuracy?**
A: The data is imbalanced toward positive reviews. A model that always predicts "positive" gets high accuracy but catches no negative reviews. That's why I report precision, recall and F1 for the negative class, plus PR-AUC.
