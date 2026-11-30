"""CLEVRER VQA dataset over pre-extracted slots.

Ported from SlotFormer (https://github.com/pairlab/SlotFormer, MIT license, see
THIRD_PARTY_NOTICES.md): `slotformer/clevrer_vqa/datasets/clevrer.py`. Changes:
  - slots come from `vqa/extract_slots.py` / `vqa/rollout_slots.py`
    (64 frames at stride 2, optionally + 16 predicted frames), not SlotFormer's .pkl;
  - feature columns are selected by name (e.g. [v, p, s, z]) from the file's `meta`;
  - no `nerv` dependency, no frame loading;
  - deterministic frame sampling at evaluation (start at 0) instead of random;
  - questions whose video has no slots are dropped at load time (logged).
"""

import json
import pickle
import random
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

Q_SUBTYPE2ID = {"descriptive": 0, "explanatory": 1, "predictive": 2, "counterfactual": 3}
PREDICTIVE = Q_SUBTYPE2ID["predictive"]


def load_slots(path: str, features: Optional[Sequence[str]] = None) -> tuple[Dict[str, np.ndarray], dict]:
    """Load a slot file and keep the requested feature groups (in the given order).

    Args:
        path: .pkl written by extract_vqa_slots.py or rollout_vqa_slots.py.
        features: names of feature groups to keep, e.g. ["v", "p", "s", "z"]. None keeps all.
    Returns:
        ({video_filename: float16 array [T, K, F]}, meta)
    """
    with open(path, "rb") as f:
        slots = pickle.load(f)
    meta = slots.pop("meta")

    # meta["features"] is e.g. ["v:128", "p:2", "s:2", "z:1"] -> column ranges per name
    ranges, start = {}, 0
    for entry in meta["features"]:
        name, size = entry.split(":")
        ranges[name] = (start, start + int(size))
        start += int(size)

    if features is not None:
        missing = [f for f in features if f not in ranges]
        if missing:
            raise ValueError(f"Features {missing} not in {path} (available: {list(ranges)})")
        columns = np.concatenate([np.arange(*ranges[f]) for f in features])
        if len(columns) != start:
            slots = {k: np.ascontiguousarray(v[..., columns]) for k, v in slots.items()}
    return slots, meta


class CLEVRERSlotsVQADataset(Dataset):
    """CLEVRER questions paired with pre-extracted slots.

    Args:
        question_file: CLEVRER question json (train.json / validation.json).
        vocab_file: SlotFormer vocabulary json ({"q_vocab", "a_vocab"}).
        slots: {video_filename: [T_total, K, F]} slots. With rollout, T_total = video_len + rollout frames.
        rollout: whether `slots` contain predicted frames after `video_len` observed frames. If so,
            predictive questions read a window shifted to the end of the sequence (SlotFormer's
            `_get_slots`), and all other questions only see the observed frames.
        video_len: number of observed frames per video (64 at stride 2).
        n_sample_frames: frames passed to Aloe per question.
        frame_offset: stride between sampled frames.
        train: random start frame if True, start at 0 otherwise.
        zero_slots: replace all slots by zeros (question-only lower bound).
    """

    def __init__(
        self,
        question_file: str,
        vocab_file: str,
        slots: Dict[str, np.ndarray],
        rollout: bool = False,
        video_len: int = 64,
        n_sample_frames: int = 32,
        frame_offset: int = 2,
        max_question_len: int = 20,
        max_choice_len: int = 12,
        train: bool = True,
        zero_slots: bool = False,
    ):
        super().__init__()
        self.slots = slots
        self.rollout = rollout
        self.video_len = video_len
        self.n_sample_frames = n_sample_frames
        self.frame_offset = frame_offset
        self.max_question_len = max_question_len
        self.max_choice_len = max_choice_len
        self.train = train
        self.zero_slots = zero_slots

        self.max_start_idx = video_len - (n_sample_frames - 1) * frame_offset
        if self.max_start_idx < 1:
            raise ValueError("n_sample_frames * frame_offset exceeds the observed video length.")

        with open(vocab_file) as f:
            vocabs = json.load(f)
        self.q_vocab = vocabs["q_vocab"]
        self.answer2label = vocabs["a_vocab"]
        self.label2answer = {v: k for k, v in self.answer2label.items()}

        self.cls_questions, self.mc_questions = self._load_questions(question_file)
        self.num_cls_questions = len(self.cls_questions)
        self.num_mc_questions = len(self.mc_questions)

    def __len__(self) -> int:
        return self.num_cls_questions + self.num_mc_questions

    # ------------------------------------------------------------------ questions
    def _tokenize_text(self, text: str, pad_num: int):
        """Convert a question/choice string to padded int tokens and a pad mask (True = pad)."""
        words = text.lower().replace("?", "").split(" ")
        tokens = [self.q_vocab[w] for w in words if w]
        pad_mask = np.ones(pad_num, dtype=bool)
        pad_mask[: len(tokens)] = False
        tokens += [self.q_vocab["PAD"]] * (pad_num - len(tokens))
        return np.array(tokens, dtype=np.int64), pad_mask

    def _load_questions(self, question_file: str):
        with open(question_file) as f:
            scenes = json.load(f)

        cls_questions, mc_questions, dropped = [], [], 0
        for scene in scenes:
            if scene["video_filename"] not in self.slots:
                dropped += len(scene["questions"])
                continue
            for q in scene["questions"]:
                q_dict = {
                    "scene_index": scene["scene_index"],
                    "video_filename": scene["video_filename"],
                    "question_id": q["question_id"],
                    "q_subtype": Q_SUBTYPE2ID[q["question_type"]],
                }
                if q["question_type"] == "descriptive":
                    # pad to question + choice length so that cls and mc tokens have the same length
                    q_dict["q_tokens"], q_dict["q_pad_mask"] = self._tokenize_text(
                        q["question"], self.max_question_len + self.max_choice_len
                    )
                    q_dict["a_label"] = int(self.answer2label[q["answer"]]) if "answer" in q else -1
                    cls_questions.append(q_dict)
                else:
                    q_dict["q_tokens"], q_dict["q_pad_mask"] = self._tokenize_text(q["question"], self.max_question_len)
                    q_dict["c_tokens"], q_dict["c_pad_mask"], q_dict["c_label"], q_dict["choice_id"] = [], [], [], []
                    for choice in q["choices"]:
                        c_tokens, c_pad_mask = self._tokenize_text(choice["choice"], self.max_choice_len)
                        q_dict["c_tokens"].append(c_tokens)
                        q_dict["c_pad_mask"].append(c_pad_mask)
                        q_dict["c_label"].append(choice.get("answer", "correct") == "correct")
                        q_dict["choice_id"].append(choice["choice_id"])
                    mc_questions.append(q_dict)

        if dropped:
            print(f"[{question_file}] dropped {dropped} questions whose video has no slots")
        return cls_questions, mc_questions

    def _get_question_dict(self, idx: int):
        if idx < self.num_cls_questions:
            return self.cls_questions[idx], 0
        return self.mc_questions[idx - self.num_cls_questions], 1

    # ------------------------------------------------------------------ slots
    def _get_slots(self, video_filename: str, q_subtype: int) -> torch.Tensor:
        embs = self.slots[video_filename]  # [T_total, K, F]
        start_idx = random.randrange(self.max_start_idx) if self.train else 0
        if self.rollout and q_subtype == PREDICTIVE:
            # SlotFormer: predictive questions read a window shifted to the end (observed + predicted)
            start_idx += embs.shape[0] - self.video_len
        sample_idx = start_idx + self.frame_offset * np.arange(self.n_sample_frames)
        embs = torch.from_numpy(embs[sample_idx].astype(np.float32))
        return torch.zeros_like(embs) if self.zero_slots else embs

    def __getitem__(self, idx: int) -> dict:
        question, q_type = self._get_question_dict(idx)
        data = {
            "scene_index": question["scene_index"],
            "question_id": question["question_id"],
            "q_subtype": question["q_subtype"],
            "q_type": q_type,
            "video_emb": self._get_slots(question["video_filename"], question["q_subtype"]),
        }
        if q_type == 0:
            data["q_tokens"] = question["q_tokens"]
            data["q_pad_mask"] = question["q_pad_mask"]
            data["a_label"] = question["a_label"]
        else:
            # question + choice concatenated, one row per choice
            data["q_tokens"] = np.stack([np.concatenate([question["q_tokens"], c]) for c in question["c_tokens"]])
            data["q_pad_mask"] = np.stack(
                [np.concatenate([question["q_pad_mask"], c]) for c in question["c_pad_mask"]]
            )
            data["a_label"] = np.array(question["c_label"], dtype=np.int64)
            data["mc_flag"] = np.zeros(len(question["c_label"]), dtype=np.int64)
            data["mc_choice_id"] = np.array(question["choice_id"], dtype=np.int64)
        return data


def clevrer_collate_fn(list_data: List[dict]) -> dict:
    """Batch descriptive (cls) and multiple-choice (mc) questions separately.

    Returns a dict with keys:
        cls_video_emb [B1, T, K, F], cls_q_tokens [B1, L], cls_q_pad_mask [B1, L], cls_label [B1],
        cls_subtype [B1]; mc_video_emb [B2, T, K, F], mc_q_tokens [B2n, L], mc_q_pad_mask [B2n, L],
        mc_label [B2n], mc_flag [B2n] (index of the question each choice belongs to),
        mc_choice_id [B2n], mc_subtype [B2].
    """
    cls_data = [d for d in list_data if d["q_type"] == 0]
    mc_data = [d for d in list_data if d["q_type"] == 1]
    some = list_data[0]["video_emb"]
    empty_emb = some.new_zeros((0, *some.shape))
    seq_len = len(list_data[0]["q_tokens"]) if list_data[0]["q_type"] == 0 else list_data[0]["q_tokens"].shape[1]

    def stack(arrs, dtype, empty_shape=(0,)):
        return torch.as_tensor(np.stack(arrs), dtype=dtype) if arrs else torch.zeros(empty_shape, dtype=dtype)

    def concat(arrs, dtype, empty_shape=(0,)):
        return torch.as_tensor(np.concatenate(arrs), dtype=dtype) if arrs else torch.zeros(empty_shape, dtype=dtype)

    return {
        "cls_video_emb": torch.stack([d["video_emb"] for d in cls_data]) if cls_data else empty_emb,
        "cls_q_tokens": stack([d["q_tokens"] for d in cls_data], torch.long, (0, seq_len)),
        "cls_q_pad_mask": stack([d["q_pad_mask"] for d in cls_data], torch.bool, (0, seq_len)),
        "cls_label": stack([d["a_label"] for d in cls_data], torch.long),
        "cls_subtype": stack([d["q_subtype"] for d in cls_data], torch.long),
        "mc_video_emb": torch.stack([d["video_emb"] for d in mc_data]) if mc_data else empty_emb,
        "mc_q_tokens": concat([d["q_tokens"] for d in mc_data], torch.long, (0, seq_len)),
        "mc_q_pad_mask": concat([d["q_pad_mask"] for d in mc_data], torch.bool, (0, seq_len)),
        "mc_label": concat([d["a_label"] for d in mc_data], torch.long),
        "mc_flag": concat([d["mc_flag"] + i for i, d in enumerate(mc_data)], torch.long),
        "mc_choice_id": concat([d["mc_choice_id"] for d in mc_data], torch.long),
        "mc_subtype": stack([d["q_subtype"] for d in mc_data], torch.long),
    }
