"""Offline retrieval check on the archived 847 passages, independent of the Lambda endpoint."""

import json
import math
import os
from collections.abc import Callable
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from transformers import AutoModel, AutoTokenizer

# Each question targets one specific passage. Fixed before computing any ranks.
CASES = [
    ("What was missing inside the jar that Alice took from a shelf?", 143),
    ("Who shook a timepiece and asked for the date?", 304),
    ("Which seasoning spoiled the soup?", 349),
    ("What sweet food in the courtroom made Alice hungry?", 466),
    ("What did the rabbit do before reading out the charge?", 484),
    ("Which animals were used instead of croquet balls and mallets?", 524),
    ("What did Alice find difficult to manage about her flamingo?", 525),
    ("What happened to the cat's head after the executioner left?", 555),
    ("Where did Alice find the blue caterpillar?", 200),
    ("What color were the flowers before the gardeners painted them?", 756),
    ("Who wore a royal crown on top of a judge's wig?", 469),
    ("What two objects was the returning rabbit carrying?", 17),
]
MODEL = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
ROOT = Path(__file__).parent


def scorers(passages: list[str]) -> dict[str, Callable[[str], np.ndarray]]:
    """Build both offline scorers for the original and extended evaluations."""
    torch.set_num_threads(4)
    vectorizer = TfidfVectorizer()
    words = vectorizer.fit_transform(passages)
    name = os.environ.get("MINILM_DIR", MODEL)
    tokenizer = AutoTokenizer.from_pretrained(name, revision=REVISION)
    model = AutoModel.from_pretrained(
        name, revision=REVISION, use_safetensors=True
    ).eval()

    @torch.inference_mode()
    def encode(batch: list[str]) -> np.ndarray:
        inputs = tokenizer(
            batch, return_tensors="pt", padding=True, truncation=True, max_length=256
        )
        hidden = model(**inputs).last_hidden_state
        mask = inputs.attention_mask.unsqueeze(-1)
        return torch.nn.functional.normalize(
            (hidden * mask).sum(1) / mask.sum(1)
        ).numpy()

    embeddings = np.concatenate(
        [encode(passages[i : i + 16]) for i in range(0, len(passages), 16)]
    )
    return {
        "tfidf": lambda q: (words @ vectorizer.transform([q]).T).toarray().ravel(),
        "minilm": lambda q: embeddings @ encode([q])[0],
    }


def run() -> None:
    """Record the original twelve single-target comparisons."""
    passages = json.loads(
        (ROOT / "artifacts/snowflake_arctic_v2/sentences.json").read_text(
            encoding="utf-8"
        )
    )
    assert len(passages) == 847
    result = {}
    for label, score in scorers(passages).items():
        ranks, times = [], []
        score("warmup")
        for q, target in CASES:
            start = perf_counter()
            order = np.argsort(-score(q), kind="stable")
            times.append(1000 * (perf_counter() - start))
            ranks.append(int(np.flatnonzero(order == target)[0]) + 1)
        result[label] = {
            "target_ranks": ranks,
            "hits_at_5": sum(r <= 5 for r in ranks),
            "ndcg_at_5": round(
                sum(1 / math.log2(1 + r) for r in ranks if r <= 5) / len(ranks), 4
            ),
        }
        print(label, result[label], "median warm CPU ms", round(median(times), 2))
    (ROOT / "retrieval_results.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    run()
