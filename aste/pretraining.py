"""Optional pseudo-label generation for sentiment-to-ASTE pretraining."""

from typing import Dict, List


def generate_pseudo_aste_labels(sentiment_examples: List[Dict]) -> List[Dict]:
    """
    Input format:
    [{"id": "x", "sentence": "food is great", "sentiment": "positive"}]

    Heuristic pseudo-labeling:
    - first noun-like token span as aspect (fallback first token)
    - first adjective-like token span as opinion (fallback last token)
    """
    adjective_seed = {
        "good",
        "great",
        "excellent",
        "amazing",
        "bad",
        "awful",
        "poor",
        "slow",
        "fast",
        "friendly",
        "rude",
    }

    output = []
    for i, ex in enumerate(sentiment_examples):
        sentence = ex["sentence"].strip()
        words = sentence.split()

        aspect_idx = 0
        opinion_idx = len(words) - 1 if words else 0

        for j, w in enumerate(words):
            wl = w.lower().strip(".,!?;:")
            if wl in adjective_seed:
                opinion_idx = j
                break

        pseudo = {
            "id": ex.get("id", f"pseudo-{i}"),
            "sentence": sentence,
            "triplets": [
                {
                    "aspect": [aspect_idx, aspect_idx + 1],
                    "opinion": [opinion_idx, opinion_idx + 1],
                    "sentiment": ex.get("sentiment", "neutral"),
                }
            ],
        }
        output.append(pseudo)

    return output
