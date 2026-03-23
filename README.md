# ASTE-Transformer (End-to-End)

Complete transformer-based ASTE system with:
- span construction
- aspect-opinion matching via similarity matrix
- pair-level transformer decoding
- strict triplet exact-match evaluation

## Dataset Input (TXT)
This project now uses ASTE benchmark TXT files directly.

Expected format per line:
```text
sentence tokens ...####[([aspect_token_indices], [opinion_token_indices], 'POS'|'NEG'|'NEU'), ...]
```

Current defaults (in `config.yaml`):
- `train_path: data/train_triplets.txt`
- `val_path: data/dev_triplets.txt`
- `test_path: data/test_triplets.txt`

If `data/dev_triplets.txt` is missing, the loader auto-splits dev from train using `dev_split_ratio`.

## Run with Config
Install dependencies:
```bash
pip install -r requirements.txt
```

Train:
```bash
bash scripts/run_train.sh
```

Test:
```bash
bash scripts/run_test.sh
```

Inference:
```bash
bash scripts/run_infer.sh
```

Or directly:
```bash
python3 -m aste.run --config config.yaml --mode train
python3 -m aste.run --config config.yaml --mode test
python3 -m aste.run --config config.yaml --mode infer --sentence "The room was fine but the staff was rude"
```

## Main Files
- `config.yaml`: central model/training/dataset config
- `aste/run.py`: YAML launcher (`train`/`test`/`infer`)
- `aste/data.py`: TXT/JSON parsing + span generation + dataloaders
- `aste/model.py`: ASTE architecture
- `aste/losses.py`: CE + Focal + Dice + Contrastive
- `aste/train.py`: training loop, AMP, scheduler, early stopping
- `aste/evaluate.py`: validation/test metrics and tau tuning
- `aste/metrics.py`: exact-match triplet-level scoring

## Notes
- Sentiment mapping from TXT is handled automatically: `POS/NEG/NEU` -> `positive/negative/neutral`.
- Evaluation is strict triplet exact match (aspect span + opinion span + sentiment).
