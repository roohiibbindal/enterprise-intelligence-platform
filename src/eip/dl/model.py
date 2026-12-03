"""The hybrid relief-risk network.

Architecture (one complaint -> one logit):

    TF-IDF-weighted bag of learned word embeddings ----\\
    learned embedding per category (product, company..) --> concat -> MLP -> logit
    scaled narrative statistics ------------------------/
    [optional] frozen MiniLM sentence embedding --------/

Why this design:

* **Text:** ``nn.EmbeddingBag`` with TF-IDF weights is a weighted average of word
  vectors learned for this task. It uses the same 30,000-term vocabulary as the logistic
  regression, so the comparison isolates what a learned dense representation plus a
  non-linear model adds. It is fast enough to train on a CPU in minutes.
* **Categories:** small learned embeddings (size grows with the number of values, capped)
  let companies or issues with similar outcomes end up close together, which one-hot
  encoding cannot express.
* **MLP:** two hidden layers with BatchNorm and dropout; enough capacity for interactions
  (e.g. this company with this issue) while staying regularized on 60,000 rows.
"""

from __future__ import annotations

import torch
from torch import nn


def embedding_dim(cardinality: int, cap: int) -> int:
    """Common rule of thumb: about half the number of values, capped."""
    return int(min(cap, max(2, (cardinality + 1) // 2)))


class ReliefNet(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        text_dim: int,
        category_cardinalities: list[int],
        category_max_dim: int,
        n_numeric: int,
        hidden_sizes: list[int],
        dropout: float,
        sentence_dim: int = 0,
    ) -> None:
        super().__init__()
        self.text = nn.EmbeddingBag(vocab_size, text_dim, mode="sum")
        self.categories = nn.ModuleList(
            nn.Embedding(card, embedding_dim(card, category_max_dim))
            for card in category_cardinalities
        )
        self.sentence_dim = sentence_dim
        in_dim = text_dim + sum(e.embedding_dim for e in self.categories) + n_numeric + sentence_dim
        layers: list[nn.Module] = []
        for size in hidden_sizes:
            layers += [
                nn.Linear(in_dim, size),
                nn.BatchNorm1d(size),
                nn.ReLU(),
                nn.Dropout(dropout),
            ]
            in_dim = size
        layers.append(nn.Linear(in_dim, 1))
        self.mlp = nn.Sequential(*layers)

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        # TF-IDF rows are L2-normalized, so the weighted sum is a weighted average.
        parts = [
            self.text(batch["token_ids"], batch["offsets"], per_sample_weights=batch["weights"]),
            *[emb(batch["categories"][:, i]) for i, emb in enumerate(self.categories)],
            batch["numeric"],
        ]
        if self.sentence_dim:
            parts.append(batch["sentence"])
        return self.mlp(torch.cat(parts, dim=1)).squeeze(1)
