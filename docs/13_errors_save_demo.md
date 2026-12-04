# 13 — Error analysis, saving the models, demo app

## What we did (plain language)
1. Read a sample of the final model's **test errors** (from the predictions cached in Step 12, so the test set wasn't scored again) and grouped them by cause.
2. **Saved both final models** to `models/`, reloaded them, and checked that they give exactly the same predictions.
3. Wrote `models/metadata.json` (versions, data, split, thresholds, test metrics) and a dataset summary in `metrics.json`, all by code.
4. Built a **Streamlit demo app** that uses the saved models, plus a smoke test for it.
5. Re-measured the BiLSTM vs CNN speed and saved the result, so the README number comes from a saved run.

## Why
- **Error analysis** explains the model's limits in plain words. It's analysis only: changing the model after looking at test errors would make the test score optimistic.
- **Saving + reloading check:** a model that can't be reloaded exactly is useless to anyone else. *Tiny example:* if the vocabulary weren't saved, "delicious" might get a different id after reloading and the CNN would see different words.
- **Metadata:** a model file alone doesn't say which threshold or library version it needs.

## How
| File / function | What it does |
|---|---|
| `notebooks/13_errors_save_demo.ipynb` | Error sample + groups, save/reload check, metadata, prediction demo, speed benchmark |
| `src/reviews/predict.py` | `load_classical`, `classical_proba`, `explain_classical` (TF-IDF value × coefficient per term), `load_cnn`, `cnn_proba`, `load_metadata`. Same cleaning as training |
| `app/streamlit_app.py` | Text box → P(negative) and label from both models + words that pushed the TF-IDF model. Run: `.venv/bin/streamlit run app/streamlit_app.py` |
| `tests/test_app.py` | Runs the app headless (Streamlit `AppTest`): a clearly negative review → NEGATIVE from both models; "Not bad at all, my kids love it." → positive (classical) |
| `models/` | `classical_tfidf_logreg.joblib`, `cnn_state_dict.pt`, `cnn_vocab.json`, `cnn_config.json`, `metadata.json` |
| `reports/metrics.json` | New keys: `dataset`, test confusion counts, `step11_speed_benchmark` |

## Results (real output)
- Final model test errors: **1,797** (711 missed negatives, 1,086 false alarms). The CNN also gets **1,090 (60.7%)** of them wrong.
- Stars of missed negatives: 1★ 331, 2★ 380. Stars of false alarms: 4★ 500, 5★ 586.
- Hand-grouped sample of 15 errors: price/shipping/seller 5, mixed review 4, mild/factual complaint 2, not a real review 2, sarcasm 1, negative words used positively 1.
- Saved files: classical 17.4 MB, CNN 13.6 MB. Reloaded models reproduce validation probabilities exactly (max abs difference 0). Reloaded CNN on CPU: validation PR-AUC 0.8942 (0.8941 on MPS in Step 11).
- Demo examples: "Not bad at all, my kids love it." → classical P(neg) 0.000, CNN 0.217 (both positive). The bigram "not bad" (−3.84) outweighs "bad" (+1.57) and "not" (+1.54).
- Speed (MPS, batch 128 × 212 tokens): CNN 0.0383 s/batch (~87 s/epoch), BiLSTM 1.0724 s/batch (~41 min/epoch), **28× slower**.
- Tests: 21 passed.

## Notes
- The BiLSTM epoch time in Step 11 (~72 min) came from a quick test that wasn't saved. The saved re-measurement (~41 min) is now used in the README and interview answers. Either way the BiLSTM is far too slow on this laptop.
- Error groups are human judgment on 15 examples, not a statistic about all errors.
