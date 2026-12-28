"""ESM-2-based pathogenicity prediction architecture."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn
from transformers import EsmModel

from .data_loader import MODEL_NAME


class MutationPredictor(nn.Module):
    """Pretrained ESM-2 encoder with a trainable mutation-effect head."""

    def __init__(
        self,
        model_name: str = MODEL_NAME,
        mlp_dims: Sequence[int] = (512, 128),
        dropout: float = 0.2,
        freeze_backbone: bool = True,
        pooling_mode: str = "mean",
    ) -> None:
        super().__init__()
        if not mlp_dims:
            raise ValueError("mlp_dims must contain at least one layer.")
        if not 0 <= dropout < 1:
            raise ValueError("dropout must be in [0, 1).")
        if pooling_mode not in {"mean", "mutation"}:
            raise ValueError("pooling_mode must be 'mean' or 'mutation'.")

        self.model_name = model_name
        self.mlp_dims = tuple(int(dim) for dim in mlp_dims)
        self.dropout = float(dropout)
        self.freeze_backbone = freeze_backbone
        self.pooling_mode = pooling_mode
        self.encoder = EsmModel.from_pretrained(model_name)
        hidden_dim = self.encoder.config.hidden_size

        layers: list[nn.Module] = []
        input_dim = hidden_dim * 3
        for output_dim in self.mlp_dims:
            layers.extend(
                [
                    nn.Linear(input_dim, output_dim),
                    nn.ReLU(),
                    nn.Dropout(self.dropout),
                ]
            )
            input_dim = output_dim
        layers.append(nn.Linear(input_dim, 1))
        self.classifier = nn.Sequential(*layers)

        if freeze_backbone:
            for parameter in self.encoder.parameters():
                parameter.requires_grad = False

    def _encode(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        mutation_position: torch.Tensor | None,
    ) -> torch.Tensor:
        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True,
        )
        embeddings = outputs.last_hidden_state
        if self.pooling_mode == "mean":
            mask = attention_mask.unsqueeze(-1).to(embeddings.dtype)
            return (embeddings * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)

        if mutation_position is None:
            raise ValueError(
                "mutation_position is required when pooling_mode='mutation'."
            )
        batch_indices = torch.arange(
            embeddings.shape[0], device=embeddings.device
        )
        return embeddings[batch_indices, mutation_position]

    def forward(
        self,
        wild_type_input_ids: torch.Tensor,
        wild_type_attention_mask: torch.Tensor,
        mutated_input_ids: torch.Tensor,
        mutated_attention_mask: torch.Tensor,
        mutation_position: torch.Tensor,
    ) -> torch.Tensor:
        """Return one classification logit per mutation pair."""
        wild_type_embedding = self._encode(
            wild_type_input_ids,
            wild_type_attention_mask,
            mutation_position,
        )
        mutated_embedding = self._encode(
            mutated_input_ids,
            mutated_attention_mask,
            mutation_position,
        )
        return self.forward_embeddings(wild_type_embedding, mutated_embedding)

    def forward_embeddings(
        self,
        wild_type_embedding: torch.Tensor,
        mutated_embedding: torch.Tensor,
    ) -> torch.Tensor:
        """Return classification logits from precomputed sequence embeddings."""
        difference = mutated_embedding - wild_type_embedding
        features = torch.cat(
            [wild_type_embedding, mutated_embedding, difference], dim=-1
        )
        return self.classifier(features).squeeze(-1)

    def predict_proba(
        self,
        wild_type_input_ids: torch.Tensor,
        wild_type_attention_mask: torch.Tensor,
        mutated_input_ids: torch.Tensor,
        mutated_attention_mask: torch.Tensor,
        mutation_position: torch.Tensor,
    ) -> torch.Tensor:
        """Return pathogenicity probabilities in [0, 1]."""
        return torch.sigmoid(
            self.forward(
                wild_type_input_ids,
                wild_type_attention_mask,
                mutated_input_ids,
                mutated_attention_mask,
                mutation_position,
            )
        )

    def get_config(self) -> dict[str, object]:
        """Return constructor arguments for checkpoint restoration."""
        return {
            "model_name": self.model_name,
            "mlp_dims": self.mlp_dims,
            "dropout": self.dropout,
            "freeze_backbone": self.freeze_backbone,
            "pooling_mode": self.pooling_mode,
        }


# Compatibility name matching the architecture vision.
ProteinMutationModel = MutationPredictor