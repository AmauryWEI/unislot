"""Aloe-style VQA Transformer over slots.

Ported from SlotFormer (https://github.com/pairlab/SlotFormer, MIT license, see
THIRD_PARTY_NOTICES.md): `slotformer/clevrer_vqa/models/transformer.py` and `aloe.py`, with the
encoder builder from `nerv` (https://github.com/Wuziyi616/nerv, MIT license). Changes:
  - no `nerv` dependency; the masked-object loss (unused with slots) is removed;
  - accuracy is accumulated as counts over the whole evaluation set (`VQAMetrics`).
Architecture and losses are unchanged.
"""

from collections import defaultdict
from typing import Dict, Optional

import torch
from torch import nn
import torch.nn.functional as F

from vqa.dataset import Q_SUBTYPE2ID


def cat_vec(tensor: torch.Tensor, vec: torch.Tensor) -> torch.Tensor:
    """Append the same vector to the last dimension of every element of `tensor`."""
    return torch.cat([tensor, vec.to(tensor).expand(*tensor.shape[:-1], vec.shape[-1])], dim=-1)


class TransformerEncoderWithPosEnc(nn.TransformerEncoder):
    """nn.TransformerEncoder with a zero-initialized learnable positional embedding."""

    def __init__(self, input_len: int, d_model: int, encoder_layer: nn.Module, num_layers: int):
        super().__init__(encoder_layer, num_layers, norm=None)
        self.pos_embedding = nn.Parameter(torch.zeros(1, input_len, d_model))

    def forward(self, src, mask=None, src_key_padding_mask=None):
        return super().forward(src + self.pos_embedding, mask, src_key_padding_mask)


class CLEVRERAloe(nn.Module):
    """Aloe (Ding et al. 2021) over pre-computed slots, as used in SlotFormer.

    Each slot at each sampled frame is one token: [slot features; vision flag] -> linear -> d_model.
    Question (and choice) words are embedded with a type flag. A [CLS] token is classified into
    one of the answers (descriptive) or correct/wrong per choice (multiple choice).
    """

    def __init__(
        self,
        vision_dim: int,
        num_slots: int,
        n_sample_frames: int,
        max_question_len: int = 20,
        max_choice_len: int = 12,
        input_dim: int = 16,
        num_layers: int = 12,
        num_heads: int = 8,
        ffn_dim: int = 512,
        cls_mlp_size: int = 128,
        question_vocab_size: int = 82,
        answer_vocab_size: int = 22,
    ):
        super().__init__()
        self.question_len = max_question_len
        lang_emb_dim = input_dim - 2
        self.input_dim = input_dim + 2
        self.d_model = self.input_dim * num_heads  # from Aloe
        self.input_len = num_slots * n_sample_frames + max_question_len + max_choice_len + 1  # + CLS

        # fixed type flags concatenated to text / vision tokens (from Aloe)
        self.register_buffer("text_token", torch.tensor([1.0, 0.0]))
        self.register_buffer("vision_token", torch.tensor([0.0, 1.0]))
        self.register_buffer("cls_token", torch.tensor([0.0, 1.0]))
        self.register_buffer("mc_question_token", torch.tensor([1.0, 0.0]))
        self.register_buffer("mc_choice_token", torch.tensor([0.0, 1.0]))

        layer = nn.TransformerEncoderLayer(
            d_model=self.d_model, nhead=num_heads, dim_feedforward=ffn_dim, norm_first=True, batch_first=True
        )
        self.transformer_encoder = TransformerEncoderWithPosEnc(self.input_len, self.d_model, layer, num_layers)

        self.q_embedding = nn.Embedding(question_vocab_size, lang_emb_dim)
        self.q_in_proj = nn.Linear(self.input_dim, self.d_model)
        self.vision_in_proj = nn.Linear(vision_dim + 2, self.d_model)
        self.CLS = nn.Parameter(torch.zeros(1, 1, self.d_model))  # zero-init (Aloe)

        self.cls_answer_mlp = nn.Sequential(
            nn.Linear(self.d_model, cls_mlp_size), nn.ReLU(), nn.Linear(cls_mlp_size, answer_vocab_size)
        )
        self.mc_answer_mlp = nn.Sequential(nn.Linear(self.d_model, cls_mlp_size), nn.ReLU(), nn.Linear(cls_mlp_size, 1))

    def _encode(self, v_embedding: torch.Tensor, q_embedding: torch.Tensor, q_pad_mask: torch.Tensor) -> torch.Tensor:
        """[CLS; vision tokens; text tokens] -> Transformer -> [CLS] output, shape [B, d_model]."""
        batch_size = q_embedding.shape[0]
        v_embedding = self.vision_in_proj(cat_vec(v_embedding.flatten(1, 2), self.vision_token))  # [B, T*K, C]
        q_embedding = self.q_in_proj(cat_vec(q_embedding, self.text_token))  # [B, L, C]
        tokens = torch.cat([self.CLS.expand(batch_size, -1, -1), v_embedding, q_embedding], dim=1)
        if tokens.shape[1] != self.input_len:
            raise ValueError(f"Got {tokens.shape[1]} tokens, model built for {self.input_len}.")
        no_pad = torch.zeros(batch_size, self.input_len - q_pad_mask.shape[1], dtype=torch.bool, device=q_pad_mask.device)
        out = self.transformer_encoder(tokens, src_key_padding_mask=torch.cat([no_pad, q_pad_mask], dim=1))
        return out[:, 0]

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, Optional[torch.Tensor]]:
        cls_logits = mc_logits = None
        if len(batch["cls_q_tokens"]):
            q_embedding = cat_vec(self.q_embedding(batch["cls_q_tokens"]), self.cls_token)
            cls_logits = self.cls_answer_mlp(self._encode(batch["cls_video_emb"], q_embedding, batch["cls_q_pad_mask"]))
        if len(batch["mc_q_tokens"]):
            v_embedding = batch["mc_video_emb"][batch["mc_flag"]]  # one copy per choice
            q_embedding = self.q_embedding(batch["mc_q_tokens"])
            q_embedding = torch.cat(
                [
                    cat_vec(q_embedding[:, : self.question_len], self.mc_question_token),
                    cat_vec(q_embedding[:, self.question_len :], self.mc_choice_token),
                ],
                dim=1,
            )
            mc_logits = self.mc_answer_mlp(self._encode(v_embedding, q_embedding, batch["mc_q_pad_mask"])).view(-1)
        return {"cls_answer_logits": cls_logits, "mc_answer_logits": mc_logits}

    @staticmethod
    def loss(batch: Dict[str, torch.Tensor], out: Dict[str, Optional[torch.Tensor]]) -> Dict[str, torch.Tensor]:
        """Cross-entropy on descriptive answers + per-choice BCE on multiple choice (weights 1, 1)."""
        device = batch["cls_label"].device
        cls_loss = (
            F.cross_entropy(out["cls_answer_logits"].float(), batch["cls_label"])
            if out["cls_answer_logits"] is not None
            else torch.zeros((), device=device)
        )
        mc_loss = (
            F.binary_cross_entropy_with_logits(out["mc_answer_logits"].float(), batch["mc_label"].float())
            if out["mc_answer_logits"] is not None
            else torch.zeros((), device=device)
        )
        return {"cls_answer_loss": cls_loss, "mc_answer_loss": mc_loss, "loss": cls_loss + mc_loss}


class VQAMetrics:
    """Per-question accuracy per question type, accumulated over a whole evaluation set.

    A multiple-choice question counts as correct only if every choice is classified correctly
    (CLEVRER per-question accuracy). Per-option accuracy is also reported, overall and per question type
    (`<type>_option_acc`).
    """

    ID2SUBTYPE = {v: k for k, v in Q_SUBTYPE2ID.items()}

    def __init__(self):
        self.correct = defaultdict(int)
        self.total = defaultdict(int)

    @torch.no_grad()
    def update(self, batch: Dict[str, torch.Tensor], out: Dict[str, Optional[torch.Tensor]]) -> None:
        if out["cls_answer_logits"] is not None:
            correct = (out["cls_answer_logits"].argmax(-1) == batch["cls_label"]).cpu()
            self.correct["descriptive"] += int(correct.sum())
            self.total["descriptive"] += len(correct)

        if out["mc_answer_logits"] is not None:
            option_correct = ((out["mc_answer_logits"] > 0).long() == batch["mc_label"]).cpu()
            self.correct["option"] += int(option_correct.sum())
            self.total["option"] += len(option_correct)

            flag = batch["mc_flag"].cpu()
            num_questions = len(batch["mc_subtype"])
            # Per-choice accuracy per question type (each choice belongs to question flag[i])
            for subtype_id, correct in zip(batch["mc_subtype"].cpu()[flag].tolist(), option_correct.tolist()):
                self.correct[f"{self.ID2SUBTYPE[subtype_id]}_option"] += int(correct)
                self.total[f"{self.ID2SUBTYPE[subtype_id]}_option"] += 1
            wrong = torch.zeros(num_questions, dtype=torch.long).index_add_(0, flag, (~option_correct).long())
            question_correct = wrong == 0
            for subtype_id, correct in zip(batch["mc_subtype"].cpu().tolist(), question_correct.tolist()):
                name = self.ID2SUBTYPE[subtype_id]
                self.correct[name] += int(correct)
                self.total[name] += 1
                self.correct["multiple_choice"] += int(correct)
                self.total["multiple_choice"] += 1

    def compute(self) -> Dict[str, float]:
        results = {f"{k}_acc": self.correct[k] / self.total[k] for k in self.total if self.total[k]}
        results.update({f"{k}_count": self.total[k] for k in self.total})
        return results
