# VA-ASTE (Aspect-Opinion-Valence-Arousal)

This implementation extends ASTE to predict continuous Valence-Arousal scores.

## Run
```bash
bash scripts/run_va_train.sh
bash scripts/run_va_infer.sh
```

## Config
`va_config.yaml` uses both domains:
- train: `data/lap/train_triplets.txt` + `data/res16/train_triplets.txt`
- dev: `data/lap/dev_triplets.txt` + `data/res16/dev_triplets.txt`
- test: `data/lap/test_triplets.txt` + `data/res16/test_triplets.txt`

## Modules
- `va_aste/dataset.py`: multi-domain loading, span generation, NRC-VAD lexicon support
- `va_aste/model.py`: encoder + span/pair layers + triplet transformer + VA regression + lexicon fusion
- `va_aste/losses.py`: MSE + focal + dice + contrastive
- `va_aste/eval.py`: exact match F1 + MAE/RMSE
- `va_aste/train.py`: training/validation/testing, tau tuning, early stopping, plotting
- `va_aste/infer.py`: inference output in required `{ID, Triplet[{Aspect, Opinion, VA}]}` format
