from collections import defaultdict
from dataclasses import dataclass
import re
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from .dataset import load_records


TripletPrediction = Tuple[Tuple[int, int], Tuple[int, int], float, float]

STOPWORDS = {
    "a", "an", "the", "this", "that", "these", "those", "it", "its", "i", "we", "you", "he", "she", "they",
    "them", "my", "our", "your", "his", "her", "their", "is", "am", "are", "was", "were", "be", "been",
    "being", "do", "does", "did", "have", "has", "had", "of", "for", "to", "in", "on", "at", "with", "by",
    "from", "as", "if", "then", "than", "so", "because", "about", "into", "through", "during", "before",
    "after", "above", "below", "up", "down", "out", "over", "under", "again", "further", "once", "here",
    "there", "when", "where", "why", "how", "all", "any", "both", "each", "few", "more", "most", "other",
    "some", "such", "no", "nor", "only", "own", "same", "too", "very", "can", "will", "just", "should",
    "now", "not", "but", "and", "or", "than", "also", "'s", "s", "-", "--", ",", ".", "!", "?", ";", ":",
    "(", ")", "[", "]", "{", "}", "/", "&", "'", "''", "``",
}
CLAUSE_BREAKS = {".", "!", "?", ";", "but", "however", "though", "although", "yet"}
INTENSIFIERS = {"very", "really", "so", "too", "quite", "pretty", "rather", "extremely", "super", "more", "most", "less", "least"}
NEGATORS = {"not", "never", "no", "hardly", "barely", "without"}
POSITIVE_PRIORS = {
    "excellent": (8.50, 7.00),
    "great": (8.20, 6.70),
    "awesome": (8.25, 8.38),
    "amazing": (8.40, 7.60),
    "good": (7.00, 5.50),
    "nice": (7.10, 5.40),
    "love": (8.10, 7.10),
    "worth": (7.20, 6.20),
    "best": (8.40, 7.50),
    "fine": (6.75, 6.38),
    "average": (5.50, 4.50),
}
NEGATIVE_PRIORS = {
    "bad": (3.00, 6.00),
    "terrible": (2.50, 7.00),
    "awful": (2.20, 7.20),
    "poor": (3.20, 5.80),
    "worst": (1.90, 7.30),
    "rude": (2.88, 6.62),
    "crazy": (2.00, 7.50),
    "disappointment": (2.50, 6.00),
    "slow": (3.80, 4.80),
}


@dataclass
class PhraseMatch:
    start: int
    end: int


class HeuristicTripletExtractor:
    def __init__(self, train_paths: Sequence[str]):
        records = load_records(train_paths)
        self.aspect_map: Dict[str, str] = {}
        self.opinion_map: Dict[str, str] = {}
        self.aspect_by_len: Dict[int, set] = defaultdict(set)
        self.opinion_by_len: Dict[int, set] = defaultdict(set)
        self.opinion_va: Dict[str, Tuple[float, float]] = {}
        self.word_va: Dict[str, Tuple[float, float]] = {}
        self.max_aspect_len = 1
        self.max_opinion_len = 1
        self._build_phrase_tables(records)

    @staticmethod
    def _text_from_span(words: Sequence[str], span: Tuple[int, int]) -> str:
        return " ".join(words[span[0] : span[1]])

    @staticmethod
    def tokenize_text(text: str) -> List[str]:
        return re.findall(r"[A-Za-z0-9]+(?:'[A-Za-z0-9]+)?|[^\w\s]", text)

    def _build_phrase_tables(self, records: Sequence[Dict]) -> None:
        opinion_buckets: Dict[str, List[Tuple[float, float]]] = defaultdict(list)
        unigram_buckets: Dict[str, List[Tuple[float, float]]] = defaultdict(list)

        for record in records:
            words = record["Text"].split()
            for triplet in record.get("Triplet", []):
                aspect = self._text_from_span(words, tuple(triplet["aspect"]))
                opinion = self._text_from_span(words, tuple(triplet["opinion"]))
                va = tuple(float(x) for x in triplet["va"])

                aspect_lower = aspect.lower()
                opinion_lower = opinion.lower()
                aspect_tokens = aspect_lower.split()
                if not any(any(ch.isalnum() for ch in token) for token in aspect_tokens):
                    continue
                if not any(any(ch.isalnum() for ch in token) for token in opinion_lower.split()):
                    continue
                if aspect_tokens and all(token in POSITIVE_PRIORS or token in NEGATIVE_PRIORS or token in {"good", "bad", "great", "terrible"} for token in aspect_tokens):
                    continue

                self.aspect_map.setdefault(aspect_lower, aspect)
                self.opinion_map.setdefault(opinion_lower, opinion)
                self.aspect_by_len[len(aspect_lower.split())].add(aspect_lower)
                self.opinion_by_len[len(opinion_lower.split())].add(opinion_lower)
                self.max_aspect_len = max(self.max_aspect_len, len(aspect_lower.split()))
                self.max_opinion_len = max(self.max_opinion_len, len(opinion_lower.split()))
                opinion_buckets[opinion_lower].append(va)

                for token in opinion_lower.split():
                    if token.isalpha():
                        unigram_buckets[token].append(va)

        for phrase, values in opinion_buckets.items():
            self.opinion_va[phrase] = (
                sum(item[0] for item in values) / len(values),
                sum(item[1] for item in values) / len(values),
            )
        for token, values in unigram_buckets.items():
            self.word_va[token] = (
                sum(item[0] for item in values) / len(values),
                sum(item[1] for item in values) / len(values),
            )

        for word, score in POSITIVE_PRIORS.items():
            self.word_va.setdefault(word, score)
        for word, score in NEGATIVE_PRIORS.items():
            self.word_va.setdefault(word, score)

    @staticmethod
    def _is_content_token(token: str) -> bool:
        lowered = token.lower()
        return any(ch.isalnum() for ch in token) and lowered not in STOPWORDS

    @staticmethod
    def _clause_ids(words: Sequence[str]) -> List[int]:
        clause_ids = []
        current = 0
        for word in words:
            clause_ids.append(current)
            if word.lower() in CLAUSE_BREAKS:
                current += 1
        return clause_ids

    def _match_phrases(self, words: Sequence[str], table: Dict[int, set], max_len: int) -> List[PhraseMatch]:
        lowered = [word.lower() for word in words]
        matches: List[PhraseMatch] = []
        occupied = [False] * len(words)

        for length in range(max_len, 0, -1):
            vocab = table.get(length)
            if not vocab:
                continue
            for start in range(0, len(words) - length + 1):
                end = start + length
                if any(occupied[start:end]):
                    continue
                phrase = " ".join(lowered[start:end])
                if phrase in vocab:
                    matches.append(PhraseMatch(start, end))
                    for idx in range(start, end):
                        occupied[idx] = True
        matches.sort(key=lambda item: (item.start, item.end))
        return matches

    def _extend_opinion_span(self, words: Sequence[str], span: PhraseMatch) -> PhraseMatch:
        start, end = span.start, span.end
        while start > 0 and words[start - 1].lower() in INTENSIFIERS | NEGATORS:
            start -= 1

        while start > 0 and words[start - 1].lower() == "to" and start - 1 > 0 and self._is_opinion_word(words[start - 2].lower()):
            start -= 2

        while end < len(words) and words[end - 1].lower() == "to" and end < len(words) and self._is_opinion_word(words[end].lower()):
            end += 1
        return PhraseMatch(start, end)

    def _is_opinion_word(self, token: str) -> bool:
        return token in self.word_va or token in POSITIVE_PRIORS or token in NEGATIVE_PRIORS

    def _find_opinions(self, words: Sequence[str]) -> List[PhraseMatch]:
        matches = self._match_phrases(words, self.opinion_by_len, self.max_opinion_len)
        if matches:
            return [self._extend_opinion_span(words, item) for item in matches]

        opinions: List[PhraseMatch] = []
        for index, word in enumerate(words):
            lowered = word.lower()
            if self._is_opinion_word(lowered):
                opinions.append(self._extend_opinion_span(words, PhraseMatch(index, index + 1)))
            elif lowered in NEGATORS and index + 1 < len(words) and self._is_opinion_word(words[index + 1].lower()):
                opinions.append(self._extend_opinion_span(words, PhraseMatch(index, index + 2)))

        deduped: Dict[Tuple[int, int], PhraseMatch] = {(item.start, item.end): item for item in opinions}
        return [
            item
            for item in sorted(deduped.values(), key=lambda item: (item.start, item.end))
            if any(any(ch.isalnum() for ch in token) for token in words[item.start : item.end])
        ]

    def _find_aspects(self, words: Sequence[str]) -> List[PhraseMatch]:
        matches = self._match_phrases(words, self.aspect_by_len, self.max_aspect_len)
        if matches:
            return matches

        candidates: List[PhraseMatch] = []
        for index, word in enumerate(words):
            if self._is_content_token(word) and not self._is_opinion_word(word.lower()):
                start = index
                end = index + 1
                while end < len(words) and self._is_content_token(words[end]) and not self._is_opinion_word(words[end].lower()):
                    end += 1
                    if end - start >= 3:
                        break
                candidates.append(PhraseMatch(start, end))
        return candidates

    def _nearest_aspect(self, opinion: PhraseMatch, aspects: Sequence[PhraseMatch], clause_ids: Sequence[int], words: Sequence[str]) -> Optional[PhraseMatch]:
        if aspects:
            same_clause = [item for item in aspects if clause_ids[item.start] == clause_ids[opinion.start]]
            pool = same_clause if same_clause else list(aspects)
            after = [item for item in pool if item.start >= opinion.end]
            if after:
                return min(after, key=lambda item: (item.start - opinion.end, item.end - item.start))
            before = [item for item in pool if item.end <= opinion.start]
            if before:
                return min(before, key=lambda item: (opinion.start - item.end, item.end - item.start))
            opinion_mid = 0.5 * (opinion.start + opinion.end)
            return min(pool, key=lambda item: (abs(0.5 * (item.start + item.end) - opinion_mid), abs(item.start - opinion.start)))

        for direction in (-1, 1):
            indices = range(opinion.start - 1, -1, -1) if direction < 0 else range(opinion.end, len(words))
            for index in indices:
                if self._is_content_token(words[index]) and not self._is_opinion_word(words[index].lower()):
                    start = index
                    end = index + 1
                    while start > 0 and self._is_content_token(words[start - 1]) and start - 1 >= 0:
                        start -= 1
                        if end - start >= 3:
                            break
                    while end < len(words) and self._is_content_token(words[end]):
                        end += 1
                        if end - start >= 3:
                            break
                    return PhraseMatch(start, end)
        return None

    def _estimate_va(self, words: Sequence[str], opinion: PhraseMatch) -> Tuple[float, float]:
        phrase = " ".join(words[opinion.start : opinion.end]).lower()
        if phrase in self.opinion_va:
            return self.opinion_va[phrase]

        scores = [self.word_va[token.lower()] for token in words[opinion.start : opinion.end] if token.lower() in self.word_va]
        if not scores:
            return 5.0, 5.0

        valence = sum(item[0] for item in scores) / len(scores)
        arousal = sum(item[1] for item in scores) / len(scores)

        lowered_tokens = [token.lower() for token in words[opinion.start : opinion.end]]
        if any(token in NEGATORS for token in lowered_tokens):
            valence = 10.0 - valence
            arousal = min(9.0, arousal + 0.4)
        if any(token in INTENSIFIERS for token in lowered_tokens):
            arousal = min(9.0, arousal + 0.5)
        return max(1.0, min(9.0, valence)), max(1.0, min(9.0, arousal))

    def extract(self, words: Sequence[str]) -> List[TripletPrediction]:
        opinions = self._find_opinions(words)
        if not opinions:
            return []

        aspects = self._find_aspects(words)
        clause_ids = self._clause_ids(words)
        predictions: List[TripletPrediction] = []
        seen = set()

        for opinion in opinions:
            aspect = self._nearest_aspect(opinion, aspects, clause_ids, words)
            if aspect is None:
                continue
            key = (aspect.start, aspect.end, opinion.start, opinion.end)
            if key in seen:
                continue
            seen.add(key)
            valence, arousal = self._estimate_va(words, opinion)
            predictions.append(((aspect.start, aspect.end), (opinion.start, opinion.end), valence, arousal))

        return predictions


def build_heuristic_extractor(train_paths: Sequence[str]) -> HeuristicTripletExtractor:
    return HeuristicTripletExtractor(train_paths)
