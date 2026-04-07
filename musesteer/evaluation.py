"""Evaluation metrics for SAE quality and steering effectiveness."""
import torch
import numpy as np
import json
from sae_lens import SAE
from sae_components.musicgen_hooked import HookedMusicGen


def compute_reconstruction_metrics(
    model: HookedMusicGen,
    sae: SAE,
    dataloader: torch.utils.data.DataLoader,
    device: str = "mps",
    n_batches: int = 10
) -> dict:
    """Compute SAE reconstruction quality metrics."""
    total_mse = 0.0
    total_variance = 0.0
    total_l0 = 0.0
    n_samples = 0

    for i, batch in enumerate(dataloader):
        if i >= n_batches:
            break

        _, cache = model.run_with_cache(
            batch.to(device),
            names_filter=[sae.cfg.hook_name]
        )
        activations = cache[sae.cfg.hook_name]

        with torch.no_grad():
            feature_acts = sae.encode(activations)
            reconstructed = sae.decode(feature_acts)

        mse = ((activations - reconstructed) ** 2).mean().item()
        total_mse += mse

        var = activations.var().item()
        total_variance += var

        l0 = (feature_acts > 0).float().sum(dim=-1).mean().item()
        total_l0 += l0

        n_samples += 1

        del cache, activations, feature_acts, reconstructed
        if device == "mps":
            torch.mps.empty_cache()

    avg_mse = total_mse / n_samples
    avg_var = total_variance / n_samples
    explained_var = 1.0 - (avg_mse / avg_var) if avg_var > 0 else 0.0

    return {
        "mse": avg_mse,
        "explained_variance": explained_var,
        "mean_l0": total_l0 / n_samples,
        "n_batches": n_samples
    }


def compute_feature_stats(features_path: str) -> dict:
    """Compute statistics about discovered features."""
    features = torch.load(features_path, weights_only=True)
    activation_rates = (features > 0).float().mean(dim=0)

    return {
        "total_features": features.shape[1],
        "active_features": int((activation_rates > 0).sum().item()),
        "valid_features": int(((activation_rates >= 0.01) & (activation_rates <= 0.25)).sum().item()),
        "mean_activation_rate": float(activation_rates.mean().item()),
        "median_activation_rate": float(activation_rates.median().item()),
    }


def save_metrics(metrics: dict, path: str):
    """Save metrics to JSON file."""
    with open(path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Metrics saved to {path}")
