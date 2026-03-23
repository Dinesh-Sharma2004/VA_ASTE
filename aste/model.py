from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel

from .config import ASTEConfig


class ASTETransformerModel(nn.Module):
    def __init__(self, cfg: ASTEConfig):
        super().__init__()
        self.cfg = cfg
        self.encoder = AutoModel.from_pretrained(cfg.encoder_name)
        hidden = self.encoder.config.hidden_size

        self.aspect_proj = nn.Linear(hidden, cfg.pair_hidden_size)
        self.opinion_proj = nn.Linear(hidden, cfg.pair_hidden_size)
        self.span_scorer = nn.Linear(hidden, 1)

        pair_input_dim = hidden * 4 + 1
        self.pair_projector = nn.Sequential(
            nn.Linear(pair_input_dim, cfg.pair_hidden_size),
            nn.GELU(),
            nn.Dropout(cfg.pair_dropout),
            nn.Linear(cfg.pair_hidden_size, cfg.pair_hidden_size),
        )

        enc_layer = nn.TransformerEncoderLayer(
            d_model=cfg.pair_hidden_size,
            nhead=cfg.pair_transformer_heads,
            dim_feedforward=cfg.pair_hidden_size * 4,
            dropout=cfg.pair_dropout,
            batch_first=True,
        )
        self.triplet_transformer = nn.TransformerEncoder(
            enc_layer,
            num_layers=cfg.pair_transformer_layers,
        )

        self.classifier = nn.Linear(cfg.pair_hidden_size, 4)

    @staticmethod
    def _words_from_tokens(token_embeddings: torch.Tensor, word_to_token_spans: List[Tuple[int, int]]):
        word_embs = []
        for s, e in word_to_token_spans:
            if s < 0 or e <= s:
                word_embs.append(torch.zeros(token_embeddings.size(-1), device=token_embeddings.device))
            else:
                word_embs.append(token_embeddings[s:e].max(dim=0).values)
        if not word_embs:
            return torch.zeros((0, token_embeddings.size(-1)), device=token_embeddings.device)
        return torch.stack(word_embs, dim=0)

    @staticmethod
    def _span_embeddings(word_embeddings: torch.Tensor, spans: torch.Tensor):
        if spans.numel() == 0:
            return torch.zeros((0, word_embeddings.size(-1)), device=word_embeddings.device)
        embs = []
        for s, e in spans.tolist():
            embs.append(word_embeddings[s:e].max(dim=0).values)
        return torch.stack(embs, dim=0)

    def _prune_spans(self, span_emb: torch.Tensor, spans: torch.Tensor):
        if span_emb.numel() == 0:
            return span_emb, spans
        if self.cfg.span_prune_topk is None or span_emb.size(0) <= self.cfg.span_prune_topk:
            return span_emb, spans

        scores = self.span_scorer(span_emb).squeeze(-1)
        topk = min(self.cfg.span_prune_topk, span_emb.size(0))
        keep = torch.topk(scores, k=topk, dim=0).indices
        return span_emb[keep], spans[keep]

    def _build_pairs(self, span_emb: torch.Tensor, sim: torch.Tensor, tau: float):
        cand = (sim >= tau).nonzero(as_tuple=False)
        if cand.numel() == 0:
            return torch.zeros((0, span_emb.size(-1) * 4 + 1), device=span_emb.device), cand

        a_idx = cand[:, 0]
        o_idx = cand[:, 1]
        a = span_emb[a_idx]
        o = span_emb[o_idx]
        pair_feat = torch.cat(
            [a, o, torch.abs(a - o), a * o, sim[a_idx, o_idx].unsqueeze(-1)],
            dim=-1,
        )
        return pair_feat, cand

    def forward(self, batch: Dict, tau: float = None) -> Dict:
        tau = self.cfg.tau if tau is None else tau

        enc = self.encoder(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
        ).last_hidden_state

        sample_outputs = []
        for i in range(enc.size(0)):
            token_emb = enc[i]
            word_emb = self._words_from_tokens(token_emb, batch["word_to_token_spans"][i])

            spans = batch["all_spans"][i].to(enc.device)
            span_emb = self._span_embeddings(word_emb, spans)
            span_emb, spans = self._prune_spans(span_emb, spans)

            if span_emb.size(0) == 0:
                sample_outputs.append(
                    {
                        "pair_logits": torch.zeros((0, 4), device=enc.device),
                        "pair_indices": torch.zeros((0, 2), dtype=torch.long, device=enc.device),
                        "sim": torch.zeros((0, 0), device=enc.device),
                        "spans": spans,
                        "span_emb": span_emb,
                    }
                )
                continue

            a_space = F.normalize(self.aspect_proj(span_emb), p=2, dim=-1)
            o_space = F.normalize(self.opinion_proj(span_emb), p=2, dim=-1)
            sim = a_space @ o_space.transpose(0, 1)

            pair_feat, pair_indices = self._build_pairs(span_emb, sim, tau=tau)

            if pair_feat.size(0) > self.cfg.max_pairs_per_sample:
                pair_scores = pair_feat[:, -1]
                keep = torch.topk(pair_scores, k=self.cfg.max_pairs_per_sample, dim=0).indices
                pair_feat = pair_feat[keep]
                pair_indices = pair_indices[keep]

            if pair_feat.size(0) == 0:
                pair_logits = torch.zeros((0, 4), device=enc.device)
            else:
                pair_hidden = self.pair_projector(pair_feat)
                joint = self.triplet_transformer(pair_hidden.unsqueeze(0)).squeeze(0)
                pair_logits = self.classifier(joint)

            sample_outputs.append(
                {
                    "pair_logits": pair_logits,
                    "pair_indices": pair_indices,
                    "sim": sim,
                    "spans": spans,
                    "span_emb": span_emb,
                }
            )

        return {"samples": sample_outputs}
