"""Multi-layer compositional steering: steer different concepts at different layers simultaneously."""
import functools
import torch
import torchaudio
from sae_lens import SAE
from sae_components.musicgen_hooked import HookedMusicGen


def make_steering_hook(steering_vector: torch.Tensor, strength: float, max_act: float):
    """Create a hook function that adds a scaled steering vector to activations."""
    def hook(activations, hook):
        return activations + max_act * strength * steering_vector
    return hook


class MultiLayerSteerer:
    """Steer MusicGen generation across multiple layers simultaneously."""

    def __init__(self, model: HookedMusicGen, saes: dict[str, SAE], device: str = "mps"):
        self.model = model
        self.saes = saes
        self.device = device
        self.active_steerings = []

    def add_steering(self, hook_name: str, feature_idx: int, strength: float = 1.0, max_act: float = 1.0):
        self.active_steerings.append({
            "hook_name": hook_name,
            "feature_idx": feature_idx,
            "strength": strength,
            "max_act": max_act
        })

    def clear_steerings(self):
        self.active_steerings = []

    def generate(self, prompts: list[str], duration: float = 10.0) -> torch.Tensor:
        self.model.model.set_generation_params(duration=duration)
        hooks = []
        for s in self.active_steerings:
            sae = self.saes[s["hook_name"]]
            steering_vec = sae.W_dec[s["feature_idx"]].to(self.device)
            hook_fn = make_steering_hook(steering_vec, s["strength"], s["max_act"])
            hooks.append((s["hook_name"], hook_fn))
        with self.model.hooks(fwd_hooks=hooks):
            audio = self.model.generate(prompts, progress=True)
        return audio

    def generate_with_config(self, prompts: list[str], config: list[dict], duration: float = 10.0) -> torch.Tensor:
        self.clear_steerings()
        for c in config:
            self.add_steering(**c)
        return self.generate(prompts, duration)
