from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel

from .config import VAConfig
from .dataset import NRCVADLexicon


class VAASTEModel(nn.Module):
    def __init__(self, cfg: VAConfig, lexicon: NRCVADLexicon):
        super().__init__()
        self.cfg = cfg
        self.lexicon = lexicon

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
            batch_first=True,
            dropout=cfg.pair_dropout,
        )
        self.triplet_transformer = nn.TransformerEncoder(enc_layer, num_layers=cfg.pair_transformer_layers)

        self.selection_head = nn.Linear(cfg.pair_hidden_size, 1)
        self.va_head = nn.Sequential(
            nn.Linear(cfg.pair_hidden_size, cfg.pair_hidden_size),
            nn.ReLU(),
            nn.Linear(cfg.pair_hidden_size, 2),
        )

    @staticmethod
    def _word_emb(token_emb, word_to_token):
        out = []
        for s, e in word_to_token:
            if s < 0 or e <= s:
                out.append(torch.zeros(token_emb.size(-1), device=token_emb.device))
            else:
                out.append(token_emb[s:e].max(dim=0).values)
        return torch.stack(out, dim=0) if out else torch.zeros((0, token_emb.size(-1)), device=token_emb.device)

    @staticmethod
    def _span_emb(word_emb, spans):
        out = []
        for s, e in spans.tolist():
            seg = word_emb[s:e]
            if seg.size(0) == 0:
                out.append(torch.zeros(word_emb.size(-1), device=word_emb.device))
            else:
                out.append(seg.max(dim=0).values)
        return torch.stack(out, dim=0) if out else torch.zeros((0, word_emb.size(-1)), device=word_emb.device)

    def _prune(self, span_emb, spans):
        if self.cfg.span_prune_topk is None or span_emb.size(0) <= self.cfg.span_prune_topk:
            return span_emb, spans
        score = self.span_scorer(span_emb).squeeze(-1)
        keep = torch.topk(score, k=self.cfg.span_prune_topk).indices
        return span_emb[keep], spans[keep]

    def _lexicon_va(self, words: List[str], spans: torch.Tensor, pair_indices: torch.Tensor, device):
        if pair_indices.numel() == 0:
            return torch.zeros((0, 2), device=device)
        vals = []
        for ai, oi in pair_indices.tolist():
            o_s, o_e = spans[oi].tolist()
            v, a = self.lexicon.lookup_phrase(words[o_s:o_e])
            vals.append([v, a])
        return torch.tensor(vals, dtype=torch.float, device=device)

    def forward(self, batch: Dict, tau: float = None):
        tau = self.cfg.tau if tau is None else tau
        enc = self.encoder(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).last_hidden_state

        sample_outputs = []
        for i in range(enc.size(0)):
            token_emb = enc[i]
            spans = batch["spans"][i].to(enc.device)

            word_emb = self._word_emb(token_emb, batch["word_to_token"][i])
            span_emb = self._span_emb(word_emb, spans)
            span_emb, spans = self._prune(span_emb, spans)

            if span_emb.size(0) == 0:
                sample_outputs.append({
                    "spans": spans,
                    "sim": torch.zeros((0, 0), device=enc.device),
                    "pair_indices": torch.zeros((0, 2), dtype=torch.long, device=enc.device),
                    "selection_logits": torch.zeros((0,), device=enc.device),
                    "va_model": torch.zeros((0, 2), device=enc.device),
                    "va_lex": torch.zeros((0, 2), device=enc.device),
                    "va_fused": torch.zeros((0, 2), device=enc.device),
                })
                continue

            a_space = F.normalize(self.aspect_proj(span_emb), p=2, dim=-1)
            o_space = F.normalize(self.opinion_proj(span_emb), p=2, dim=-1)
            sim = a_space @ o_space.transpose(0, 1)
            pair_indices = (sim >= tau).nonzero(as_tuple=False)

            if pair_indices.size(0) > self.cfg.max_pairs_per_sample:
                scores = sim[pair_indices[:, 0], pair_indices[:, 1]]
                keep = torch.topk(scores, k=self.cfg.max_pairs_per_sample).indices
                pair_indices = pair_indices[keep]

            if pair_indices.numel() == 0:
                selection_logits = torch.zeros((0,), device=enc.device)
                va_model = torch.zeros((0, 2), device=enc.device)
                va_lex = torch.zeros((0, 2), device=enc.device)
                va_fused = torch.zeros((0, 2), device=enc.device)
            else:
                ai = pair_indices[:, 0]
                oi = pair_indices[:, 1]
                a = span_emb[ai]
                o = span_emb[oi]
                feat = torch.cat([a, o, torch.abs(a - o), a * o, sim[ai, oi].unsqueeze(-1)], dim=-1)

                hidden = self.pair_projector(feat)
                hidden = self.triplet_transformer(hidden.unsqueeze(0)).squeeze(0)

                selection_logits = self.selection_head(hidden).squeeze(-1)
                va_model = self.va_head(hidden)
                va_lex = self._lexicon_va(batch["words"][i], spans, pair_indices, enc.device)
                va_fused = self.cfg.va_fusion_alpha * va_model + (1 - self.cfg.va_fusion_alpha) * va_lex

            sample_outputs.append({
                "spans": spans,
                "sim": sim,
                "pair_indices": pair_indices,
                "selection_logits": selection_logits,
                "va_model": va_model,
                "va_lex": va_lex,
                "va_fused": va_fused,
            })

        return {"samples": sample_outputs}
