"""Training-only cross-batch memory for Broad PLACE residual representations."""

from __future__ import annotations

import torch


class BroadPlaceCrossBatchMemory:
    """A detached FIFO queue kept on the Trainer, outside the model state dict."""

    def __init__(self, capacity: int, feature_dim: int) -> None:
        if capacity <= 0 or feature_dim <= 0:
            raise ValueError("XBM capacity and feature_dim must be positive.")
        self.capacity = int(capacity)
        self.feature_dim = int(feature_dim)
        self._entries: dict[str, torch.Tensor] | None = None

    def __len__(self) -> int:
        return 0 if self._entries is None else int(self._entries["features"].size(0))

    def entries(self, device: torch.device | str | None = None) -> dict[str, torch.Tensor]:
        if self._entries is None:
            target = torch.device(device or "cpu")
            return {
                "features": torch.empty(0, self.feature_dim, device=target),
                "norms": torch.empty(0, device=target),
                "entity_hashes": torch.empty(0, dtype=torch.long, device=target),
                "roles": torch.empty(0, dtype=torch.long, device=target),
                "sample_hashes": torch.empty(0, dtype=torch.long, device=target),
            }
        if device is None:
            return {key: value for key, value in self._entries.items()}
        return {key: value.to(device) for key, value in self._entries.items()}

    def enqueue(
        self,
        features: torch.Tensor,
        norms: torch.Tensor,
        entity_hashes: torch.Tensor,
        roles: torch.Tensor,
        sample_hashes: torch.Tensor,
    ) -> None:
        if features.ndim != 2 or features.size(1) != self.feature_dim:
            raise ValueError(
                f"Expected XBM features [N, {self.feature_dim}], got {tuple(features.shape)}."
            )
        count = int(features.size(0))
        values = (norms, entity_hashes, roles, sample_hashes)
        if any(value.ndim != 1 or int(value.size(0)) != count for value in values):
            raise ValueError("Every XBM metadata tensor must have shape [N].")
        if count == 0:
            return
        incoming = {
            "features": features.detach(),
            "norms": norms.detach(),
            "entity_hashes": entity_hashes.detach().to(dtype=torch.long),
            "roles": roles.detach().to(dtype=torch.long),
            "sample_hashes": sample_hashes.detach().to(dtype=torch.long),
        }
        if self._entries is None:
            combined = incoming
        else:
            combined = {
                key: torch.cat((self._entries[key].to(value.device), value), dim=0)
                for key, value in incoming.items()
            }
        self._entries = {
            key: value[-self.capacity :].detach()
            for key, value in combined.items()
        }


def trim_padded_gathered_entries(
    gathered: dict[str, torch.Tensor], valid_mask: torch.Tensor
) -> dict[str, torch.Tensor]:
    """Flatten fixed-width rank gathers and discard padding by an explicit mask."""
    if valid_mask.ndim != 2:
        raise ValueError("valid_mask must have shape [world_size, padded_count].")
    flat_mask = valid_mask.reshape(-1).to(dtype=torch.bool)
    output = {}
    for key, value in gathered.items():
        if value.shape[:2] != valid_mask.shape:
            raise ValueError(f"Gathered {key} does not match valid_mask.")
        flattened = value.reshape((-1,) + value.shape[2:])
        output[key] = flattened[flat_mask]
    return output


def gather_detached_memory_entries(
    entries: dict[str, torch.Tensor], distributed=None
) -> dict[str, torch.Tensor]:
    """All-gather variable-count detached entries using padded fixed-shape tensors."""
    features = entries["features"].detach()
    device = features.device
    distributed = torch.distributed if distributed is None else distributed
    if not distributed.is_available() or not distributed.is_initialized():
        return {key: value.detach() for key, value in entries.items()}

    world_size = distributed.get_world_size()
    local_count = torch.tensor([features.size(0)], device=device, dtype=torch.long)
    gathered_counts = [torch.zeros_like(local_count) for _ in range(world_size)]
    distributed.all_gather(gathered_counts, local_count)
    max_count = max(int(count.item()) for count in gathered_counts)
    if max_count == 0:
        return {key: value[:0].detach() for key, value in entries.items()}

    valid = torch.arange(max_count, device=device)[None, :] < torch.stack(gathered_counts)
    gathered: dict[str, torch.Tensor] = {}
    for key, value in entries.items():
        detached = value.detach()
        padding_shape = (max_count - detached.size(0),) + detached.shape[1:]
        padded = torch.cat(
            (detached, torch.zeros(padding_shape, dtype=detached.dtype, device=device)),
            dim=0,
        )
        rank_values = [torch.empty_like(padded) for _ in range(world_size)]
        distributed.all_gather(rank_values, padded)
        gathered[key] = torch.stack(rank_values, dim=0)
    return trim_padded_gathered_entries(gathered, valid)


def xbm_cross_lexeme_loss(
    queries: torch.Tensor,
    query_entity_hashes: torch.Tensor,
    query_roles: torch.Tensor,
    query_sample_hashes: torch.Tensor,
    memory: dict[str, torch.Tensor],
    temperature: float,
    cross_role_weight: float = 2.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """InfoNCE against memory with different-lexeme PLACE positives."""
    zero = queries.sum() * 0.0
    if queries.numel() == 0 or memory["features"].numel() == 0:
        return zero, {
            "xbm_positive_query_count": 0.0,
            "cross_role_positive_count": 0.0,
            "cross_lexeme_positive_count": 0.0,
        }
    memory_features = memory["features"].to(queries.device)
    memory_roles = memory["roles"].to(queries.device)
    memory_entities = memory["entity_hashes"].to(queries.device)
    memory_samples = memory["sample_hashes"].to(queries.device)
    logits = torch.matmul(queries.float(), memory_features.float().T) / max(float(temperature), 1e-6)
    losses = []
    positive_queries = 0
    cross_role_count = 0
    cross_lexeme_count = 0
    for index in range(queries.size(0)):
        role = int(query_roles[index].item())
        if role not in (1, 2):
            continue
        place_memory = memory_roles.eq(1) | memory_roles.eq(2)
        positives = (
            place_memory
            & memory_entities.ne(query_entity_hashes[index])
            & memory_samples.ne(query_sample_hashes[index])
        )
        negatives = memory_roles.eq(3) & memory_samples.ne(query_sample_hashes[index])
        denominator = positives | negatives
        if not positives.any() or not denominator.any():
            continue
        row = logits[index]
        log_probability = row - torch.logsumexp(row[denominator], dim=0)
        cross_role = positives & memory_roles.ne(role)
        weights = torch.ones_like(row)
        weights[cross_role] = float(cross_role_weight)
        positive_weights = weights[positives]
        losses.append(-(log_probability[positives] * positive_weights).sum() / positive_weights.sum())
        positive_queries += 1
        cross_role_count += int(cross_role.sum().item())
        cross_lexeme_count += int(positives.sum().item())
    loss = torch.stack(losses).mean() if losses else zero
    return loss, {
        "xbm_positive_query_count": float(positive_queries),
        "cross_role_positive_count": float(cross_role_count),
        "cross_lexeme_positive_count": float(cross_lexeme_count),
    }
