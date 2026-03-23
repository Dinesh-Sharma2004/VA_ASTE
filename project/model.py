from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn
from transformers import AutoModel

from .config import ModelConfig
from .dataset import NRCVADLexicon


class VAASTEModel(nn.Module):
    def __init__(self, config: ModelConfig, lexicon: NRCVADLexicon):
        super().__init__()
        self.config = config
        self.lexicon = lexicon

        self.encoder = AutoModel.from_pretrained(
            config.encoder_name,
            output_hidden_states=config.output_hidden_states,
            local_files_only=config.local_files_only,
        )
        if config.use_gradient_checkpointing:
            self.encoder.gradient_checkpointing_enable()

        hidden_size = self.encoder.config.hidden_size

        self.feature_refinement = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.GELU(),
            nn.Dropout(config.feature_dropout),
            nn.Linear(hidden_size, hidden_size),
        )

        self.pair_scorer = nn.Sequential(
            nn.Linear(hidden_size * 2, config.pair_score_hidden),
            nn.ReLU(),
            nn.Linear(config.pair_score_hidden, 1),
        )

        self.pair_feature_projection = nn.Linear(hidden_size * 2, hidden_size)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_size,
            nhead=config.pair_transformer_heads,
            dim_feedforward=config.pair_transformer_ffn,
            dropout=config.feature_dropout,
            batch_first=True,
            activation="gelu",
        )
        self.pair_transformer = nn.TransformerEncoder(encoder_layer, num_layers=config.pair_transformer_layers)

        self.va_regressor = nn.Sequential(
            nn.Linear(hidden_size, config.va_head_hidden),
            nn.GELU(),
            nn.Linear(config.va_head_hidden, 2),
        )

        self.fusion_mlp = nn.Linear(4, 2)

    @staticmethod
    def tokens_to_words(
        token_embeddings: torch.Tensor,
        word_ids_batch: List[List[int]],
        word_lengths: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size, seq_len, hidden_size = token_embeddings.shape
        max_words = int(word_lengths.max().item()) if batch_size > 0 else 0

        word_index = torch.full(
            (batch_size, seq_len),
            -1,
            dtype=torch.long,
            device=token_embeddings.device,
        )
        for batch_index, word_ids in enumerate(word_ids_batch):
            row = torch.tensor(
                [idx if idx is not None else -1 for idx in word_ids],
                dtype=torch.long,
                device=token_embeddings.device,
            )
            word_index[batch_index, : row.numel()] = row

        word_mask = torch.arange(max_words, device=token_embeddings.device).unsqueeze(0) < word_lengths.unsqueeze(1)
        pooled = torch.full(
            (batch_size, max_words, hidden_size),
            -1e9,
            dtype=token_embeddings.dtype,
            device=token_embeddings.device,
        )

        valid_tokens = word_index >= 0
        scatter_index = word_index.clamp_min(0).unsqueeze(-1).expand(-1, -1, hidden_size)
        token_source = token_embeddings.masked_fill(~valid_tokens.unsqueeze(-1), -1e9)
        pooled = pooled.scatter_reduce(1, scatter_index, token_source, reduce="amax", include_self=True)
        pooled = torch.where(word_mask.unsqueeze(-1), pooled, torch.zeros_like(pooled))
        return pooled, word_mask

    @staticmethod
    def spans_from_words(word_embeddings: torch.Tensor, spans: torch.Tensor, span_valid: torch.Tensor) -> torch.Tensor:
        batch_size, max_words, hidden_size = word_embeddings.shape
        span_count = spans.size(1)

        word_positions = torch.arange(max_words, device=word_embeddings.device).view(1, 1, max_words)
        span_starts = spans[:, :, 0].unsqueeze(-1)
        span_ends = spans[:, :, 1].unsqueeze(-1)
        membership = (word_positions >= span_starts) & (word_positions < span_ends) & span_valid.unsqueeze(-1)

        expanded_words = word_embeddings.unsqueeze(1).expand(-1, span_count, -1, -1)
        expanded_words = expanded_words.masked_fill(~membership.unsqueeze(-1), -1e9)
        pooled = expanded_words.amax(dim=2)
        pooled = torch.where(span_valid.unsqueeze(-1), pooled, torch.zeros_like(pooled))
        return pooled

    def _lookup_lexicon(self, batch_words: List[List[str]], spans: torch.Tensor, pair_indices: torch.Tensor) -> torch.Tensor:
        opinion_terms: List[List[str]] = []
        for batch_index, _, opinion_index in pair_indices.tolist():
            start, end = spans[batch_index, opinion_index].tolist()
            opinion_terms.append(batch_words[batch_index][start:end])
        lexicon_values = self.lexicon.lookup_batch(opinion_terms)
        return lexicon_values.to(spans.device)

    def _fuse(self, va_model: torch.Tensor, va_lexicon: torch.Tensor) -> torch.Tensor:
        if self.config.fusion_mode == "mlp":
            fused = self.fusion_mlp(torch.cat([va_model, va_lexicon], dim=-1))
        else:
            fused = self.config.fusion_alpha * va_model + (1.0 - self.config.fusion_alpha) * va_lexicon
        return torch.clamp(fused, min=self.config.va_min, max=self.config.va_max)

    def forward(self, batch: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        input_ids = batch["input_ids"]
        attention_mask = batch["attention_mask"]
        spans = batch["spans"].to(input_ids.device)
        span_valid = batch["span_valid"].to(input_ids.device)

        token_embeddings = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
        ).last_hidden_state

        word_embeddings, word_mask = self.tokens_to_words(
            token_embeddings=token_embeddings,
            word_ids_batch=batch["word_ids"],
            word_lengths=batch["word_lengths"].to(input_ids.device),
        )
        span_embeddings = self.spans_from_words(word_embeddings, spans, span_valid)
        refined_span_embeddings = self.feature_refinement(span_embeddings)
        refined_span_embeddings = torch.where(
            span_valid.unsqueeze(-1),
            refined_span_embeddings,
            torch.zeros_like(refined_span_embeddings),
        )

        batch_size, span_count, hidden_size = refined_span_embeddings.shape

        left = refined_span_embeddings.unsqueeze(2).expand(-1, -1, span_count, -1)
        right = refined_span_embeddings.unsqueeze(1).expand(-1, span_count, -1, -1)
        pair_tensor = torch.cat([left, right], dim=-1)
        pair_scores = self.pair_scorer(pair_tensor).squeeze(-1)

        valid_pair_mask = span_valid.unsqueeze(2) & span_valid.unsqueeze(1)
        masked_pair_scores = pair_scores.masked_fill(~valid_pair_mask, -1e9)

        top_k = min(self.config.top_k_pairs, span_count * span_count)
        top_scores, flat_indices = torch.topk(masked_pair_scores.view(batch_size, -1), k=top_k, dim=-1)
        aspect_indices = flat_indices // span_count
        opinion_indices = flat_indices % span_count
        top_pair_mask = top_scores > -1e8

        gather_aspect = aspect_indices.unsqueeze(-1).expand(-1, -1, hidden_size)
        gather_opinion = opinion_indices.unsqueeze(-1).expand(-1, -1, hidden_size)
        aspect_embeddings = torch.gather(refined_span_embeddings, 1, gather_aspect)
        opinion_embeddings = torch.gather(refined_span_embeddings, 1, gather_opinion)

        pair_features = torch.cat([aspect_embeddings, opinion_embeddings], dim=-1)
        pair_features = self.pair_feature_projection(pair_features)
        pair_features = torch.where(top_pair_mask.unsqueeze(-1), pair_features, torch.zeros_like(pair_features))

        pair_context = self.pair_transformer(pair_features, src_key_padding_mask=~top_pair_mask)
        va_model = self.va_regressor(pair_context)
        va_model = torch.where(top_pair_mask.unsqueeze(-1), va_model, torch.zeros_like(va_model))

        batch_indices = torch.arange(batch_size, device=input_ids.device).unsqueeze(1).expand(-1, top_k)
        pair_indices = torch.stack([batch_indices, aspect_indices, opinion_indices], dim=-1)
        flat_pair_indices = pair_indices[top_pair_mask]

        if flat_pair_indices.numel() == 0:
            va_lexicon_flat = torch.zeros((0, 2), dtype=va_model.dtype, device=input_ids.device)
        else:
            va_lexicon_flat = self._lookup_lexicon(batch["words"], spans, flat_pair_indices)
            va_lexicon_flat = va_lexicon_flat.to(dtype=va_model.dtype)

        va_lexicon = torch.full_like(va_model, 5.0)
        va_lexicon[top_pair_mask] = va_lexicon_flat

        va_final = self._fuse(va_model, va_lexicon)
        va_final = torch.where(top_pair_mask.unsqueeze(-1), va_final, torch.zeros_like(va_final))

        return {
            "word_embeddings": word_embeddings,
            "word_mask": word_mask,
            "span_embeddings": refined_span_embeddings,
            "pair_scores": pair_scores,
            "valid_pair_mask": valid_pair_mask,
            "top_pair_scores": top_scores,
            "top_pair_mask": top_pair_mask,
            "aspect_indices": aspect_indices,
            "opinion_indices": opinion_indices,
            "pair_indices": pair_indices,
            "pair_features": pair_features,
            "pair_context": pair_context,
            "va_model": va_model,
            "va_lexicon": va_lexicon,
            "va_final": va_final,
            "spans": spans,
        }
