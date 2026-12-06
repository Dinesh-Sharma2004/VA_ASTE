# VA-ASTE: Aspect–Opinion–Valence–Arousal Extraction

VA-ASTE extracts **what is being discussed (aspect)**, **the opinion expressed about it**, and the opinion's two emotional dimensions: **Valence** and **Arousal**.

> Example: “The food was excellent, but the service was disappointing.”  
> `food → excellent` and `service → disappointing`

This repository contains two related implementations:

| Package | Task | Prediction |
|---|---|---|
| `va_aste/` | VA-ASTE | Aspect, opinion, Valence and Arousal scores |
| `aste/` | Categorical ASTE | Aspect, opinion and POS/NEG/NEU sentiment |

The architecture and tensor dimensions below describe **`va_aste/`**.

## 1. Architecture at a glance

```mermaid
flowchart TD
    A[Input sentence] --> B[BERT encoder]
    B --> C[Word alignment and subword max-pooling]
    C --> D[Candidate span generation]
    D --> E[Span max-pooling]
    E --> F1[Aspect projection: K × 512]
    E --> F2[Opinion projection: K × 512]
    F1 --> G[Cosine similarity matrix: K × K]
    F2 --> G
    G --> H[Threshold τ and top-pair filtering]
    H --> I[Pair feature construction: M × 3073]
    I --> J[Pair projector: M × 512]
    J --> K[2-layer pair Transformer]
    K --> L1[Selection head: M logits]
    K --> L2[VA regression head: M × 2]
    L1 --> N[Accept/reject candidate pairs]
    L2 --> O[Neural VA scores]
    P[NRC-VAD opinion lookup] --> Q[60:40 VA fusion]
    O --> Q
    N --> R[Output accepted triplets]
    Q --> R
```

### What happens at each stage?

1. **BERT encoder** creates contextual token representations: each token is represented using its surrounding words.
2. **Word alignment** maps BERT subwords back to the original whitespace-separated words. Max-pooling combines subwords belonging to one word.
3. **Span generation** enumerates contiguous word groups up to `max_span_len`. Span max-pooling creates one vector for each candidate group.
4. **Aspect/opinion projections** map each span into two separate learned spaces: one for aspect candidates and one for opinion candidates.
5. **Similarity matrix** compares every aspect-space vector with every opinion-space vector using cosine similarity. Pairs with score at least `tau` are retained as candidates.
6. **Pair features and pair Transformer** combine each candidate's aspect, opinion, their element-wise difference, their element-wise product and similarity score. A Transformer then contextualizes the candidate-pair representations together.
7. **Selection head** predicts whether each candidate pair is a valid aspect–opinion relationship.
8. **VA head and NRC-VAD** predict Valence/Arousal from the pair representation and optionally blend it with word-level lexicon scores from the opinion span.

## 2. Tensor dimensions

The default VA configuration uses `bert-base-uncased` (hidden size 768), a 512-dimensional pair representation, at most 200 spans and at most 256 candidate pairs.

| Stage | Example shape | Meaning |
|---|---:|---|
| Tokenized input | `[1, T]` | One sentence; `T` includes tokenizer special tokens |
| BERT output | `[1, T, 768]` | Contextual token vectors |
| Word embeddings | `[N, 768]` | One vector per original word |
| Span indices | `[K, 2]` | Start/end word positions; end is exclusive |
| Span embeddings | `[K, 768]` | One vector per candidate span |
| Aspect projection | `[K, 512]` | Aspect-space vectors |
| Opinion projection | `[K, 512]` | Opinion-space vectors |
| Similarity matrix | `[K, K]` | Every aspect candidate compared with every opinion candidate |
| Pair indices | `[M, 2]` | Retained candidate span-index pairs |
| Pair features | `[M, 3073]` | `aspect + opinion + |aspect-opinion| + aspect*opinion + similarity` |
| Pair projector / Transformer | `[M, 512]` | Contextualized candidate-pair vectors |
| Selection logits | `[M]` | One validity score per pair |
| VA prediction / lexicon / fusion | `[M, 2]` | One Valence/Arousal pair per candidate pair |

`T` = token count, `N` = word count, `K` = spans after pruning, and `M` = candidate pairs after thresholding and pair capping. The values vary by sentence.

**Small shape calculation:** for an 8-word sentence and `max_span_len=5`, span generation creates `8 + 7 + 6 + 5 + 4 = 30` spans. Before pruning, the similarity matrix is therefore `30 × 30`. The model then keeps only pairs above the configured similarity threshold, up to `max_pairs_per_sample=256`.

## 3. Worked example

Input:

```text
The food was excellent but the service was disappointing.
```

For explanation, imagine the span generator has identified these candidates:

| ID | Candidate span |
|---|---|
| S1 | `food` |
| S2 | `excellent` |
| S3 | `service` |
| S4 | `disappointing` |

### A. Similarity proposes possible pairs

The table below uses **illustrative values**, not scores from a trained checkpoint.

| Aspect candidate ↓ | `excellent` | `disappointing` |
|---|---:|---:|
| `food` | **0.85** | 0.12 |
| `service` | 0.18 | **0.91** |

With `tau=0.15`, the model keeps `food → excellent`, `service → excellent` and `service → disappointing`. Similarity is a candidate-generation step; it can retain an incorrect pair.

### B. Pair Transformer + selection head validate candidates

The pair Transformer receives the retained pair vectors as a sequence and uses self-attention to contextualize them with respect to the other candidate pairs. The selection head then produces one binary-validity logit per pair. After sigmoid, an example set of probabilities could be:

| Candidate pair | Example probability | Decision at 0.5 |
|---|---:|---|
| `food → excellent` | 0.96 | Keep |
| `service → excellent` | 0.08 | Reject |
| `service → disappointing` | 0.94 | Keep |

During training, gold aspect–opinion pairs are labelled `1` and invalid candidate pairs `0`; focal binary loss trains the selection head. At inference, it predicts validity without seeing gold labels. It does not enforce a one-to-one matching constraint.

### C. Predict and fuse Valence/Arousal

The VA regression head produces two scores for each candidate pair:

- **Valence:** how negative or positive the emotion is.
- **Arousal:** how emotionally activated or intense it is.

If an NRC-VAD file is supplied, the model also looks up words in the **opinion span** and averages the available word-level Valence/Arousal scores. The configured fusion is:

```text
VA_final = 0.6 × VA_model + 0.4 × VA_lexicon
```

For example, if the neural head predicts `(8, 6)` and the lexicon gives `(7, 7)`, the fused result is `(7.6, 6.4)`. These are made-up values to demonstrate the calculation, not measured predictions.

A conceptual output might look like:

```json
{
  "ID": "example-1",
  "Triplet": [
    {"Aspect": "food", "Opinion": "excellent", "VA": "7.60#6.40"},
    {"Aspect": "service", "Opinion": "disappointing", "VA": "2.40#7.60"}
  ]
}
```

The actual output values depend on the trained checkpoint and whether the NRC-VAD lexicon is configured.

## 4. Training objective

VA-ASTE combines four losses:

```text
Total loss = 1.0 × MSE
           + 0.3 × Focal loss
           + 0.2 × Dice loss
           + 0.2 × Contrastive loss
```

| Loss | Purpose |
|---|---|
| MSE | Fits Valence/Arousal targets for gold pairs |
| Focal | Learns valid versus invalid candidate-pair selection |
| Dice | Encourages overlap between predicted and gold pair-matching matrices |
| Contrastive | Encourages gold pairs to score above non-gold pairs |

Training uses AdamW, a linear warmup/decay schedule, gradient clipping, optional CUDA mixed precision, validation threshold search and early stopping.

## 5. Dataset and supervision

The VA configuration loads both LAP and Res16 train/dev/test files from `va_config.yaml`. Each TXT line follows the ASTE benchmark convention:

```text
sentence tokens ...####[([aspect_token_indices], [opinion_token_indices], 'POS'|'NEG'|'NEU'), ...]
```

Indices refer to **0-based whitespace-separated words**. The current VA dataset converts sentiment labels to fixed VA targets:

| Label | Valence | Arousal |
|---|---:|---:|
| POS | 7.5 | 6.2 |
| NEG | 2.5 | 6.6 |
| NEU | 5.0 | 5.0 |

**Research note:** these are sentiment-derived proxy targets, not independently collected continuous VA annotations. The regression head is trained to fit the mapped values.

The NRC-VAD path is `null` by default in `va_config.yaml`. Set `training.nrc_vad_path` to a compatible tab-separated lexicon file to enable lookup. The loader reads the first three columns as word, Valence and Arousal. Without a lexicon file, it returns the neutral fallback `(5.0, 5.0)`. The current lexicon lookup averages word scores; it does not model negation, word order or phrase context.

## 6. Quick start

The supplied VA shell scripts expect a project-local `.venv` environment.

```bash
# Create and activate the environment (Linux/macOS)
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Train VA-ASTE
bash scripts/run_va_train.sh

# Run the example VA-ASTE inference command
bash scripts/run_va_infer.sh
```

The inference script uses `outputs_va/best_va_aste.pt` and the example sentence defined in `scripts/run_va_infer.sh`. After training, that checkpoint should be present. For a different sentence, edit the `--text` argument in the script or run:

```bash
python -m va_aste.infer \
  --checkpoint outputs_va/best_va_aste.pt \
  --text "The food was excellent but the service was disappointing" \
  --id example-1
```

To use NRC-VAD during inference, also pass `--nrc_vad_path path/to/your_lexicon.tsv`. The supplied `run_va_infer.sh` does not pass this optional argument by default.

The categorical ASTE implementation is separate:

```bash
bash scripts/run_train.sh
bash scripts/run_test.sh
bash scripts/run_infer.sh
```

## 7. Main files

| File | Responsibility |
|---|---|
| `va_aste/dataset.py` | TXT/JSONL parsing, word alignment, span generation, VA targets and NRC-VAD lookup |
| `va_aste/model.py` | BERT, span projections, similarity matching, pair Transformer, selection and VA heads |
| `va_aste/losses.py` | MSE, focal, Dice and contrastive losses |
| `va_aste/train.py` | Training, validation, threshold tuning, checkpoints and plots |
| `va_aste/eval.py` | Triplet precision/recall/F1 and VA MAE/RMSE |
| `va_aste/infer.py` | Single-sentence inference and JSON output |
| `va_config.yaml` | VA-ASTE model and training configuration |
| `aste/` | Categorical POS/NEG/NEU ASTE implementation |
| `config.yaml` | Categorical ASTE configuration |

## 8. Important implementation notes

- Similarity thresholding is a **hard candidate-selection step**; downstream losses do not backpropagate through the discrete pair-index operation.
- Span pruning may remove a gold span if it is not ranked in the retained top spans. The current top-k span scorer has no explicit span-level training loss, so its ranking should be evaluated carefully.
- VA scores are clamped to `[1, 9]` during decoding; the regression head itself has no output-range constraint.
- The fixed 60:40 neural/lexicon fusion is not context-adaptive.
- VA evaluation matches the exact aspect and opinion spans and allows each VA coordinate to differ from gold by at most `0.5`.
