"""Track SAE feature activations over time during autoregressive generation."""
import torch
import numpy as np
from sae_lens import SAE
from sae_components.musicgen_hooked import HookedMusicGen


class TemporalFeatureTracker:
    """Capture feature activations at each generation timestep."""

    def __init__(self, model: HookedMusicGen, sae: SAE, device: str = "mps"):
        self.model = model
        self.sae = sae
        self.device = device
        self.hook_name = sae.cfg.hook_name
        self.timestep_features = []

    def _capture_hook(self, activations, hook):
        with torch.no_grad():
            latents = self.sae.encode(activations)
            self.timestep_features.append(latents[0].cpu())
        return activations

    def generate_and_track(self, prompts: list[str], duration: float = 10.0) -> tuple[torch.Tensor, np.ndarray]:
        self.timestep_features = []
        self.model.model.set_generation_params(duration=duration)
        with self.model.hooks(fwd_hooks=[(self.hook_name, self._capture_hook)]):
            audio = self.model.generate(prompts, progress=True)
        if self.timestep_features:
            timeline = torch.cat(self.timestep_features, dim=0).numpy()
        else:
            timeline = np.array([])
        return audio, timeline

    def get_top_features_over_time(self, timeline: np.ndarray, top_k: int = 20) -> tuple[np.ndarray, list[int]]:
        mean_activation = timeline.mean(axis=0)
        top_indices = np.argsort(mean_activation)[::-1][:top_k]
        return timeline[:, top_indices], top_indices.tolist()
