"""Concept arithmetic: combine SAE decoder columns to create new steering directions."""
import torch
import torchaudio
from sae_lens import SAE
from sae_components.musicgen_hooked import HookedMusicGen
from musesteer.multi_layer_steering import make_steering_hook


class ConceptArithmetic:
    """Perform vector arithmetic on SAE decoder columns."""

    def __init__(self, model: HookedMusicGen, sae: SAE, device: str = "mps"):
        self.model = model
        self.sae = sae
        self.device = device
        self.hook_name = sae.cfg.hook_name

    def get_concept_vector(self, feature_idx: int) -> torch.Tensor:
        return self.sae.W_dec[feature_idx].clone()

    def combine(self, additions: list[tuple[int, float]], subtractions: list[tuple[int, float]] = None) -> torch.Tensor:
        result = torch.zeros(self.sae.cfg.d_in, device="cpu")
        for feat_idx, weight in additions:
            result += weight * self.get_concept_vector(feat_idx).cpu()
        if subtractions:
            for feat_idx, weight in subtractions:
                result -= weight * self.get_concept_vector(feat_idx).cpu()
        avg_norm = self.sae.W_dec.norm(dim=1).mean().item()
        result = result / result.norm() * avg_norm
        return result

    def generate_with_arithmetic(self, prompts: list[str], combined_vector: torch.Tensor, strength: float = 1.0, max_act: float = 5.0, duration: float = 10.0) -> torch.Tensor:
        self.model.model.set_generation_params(duration=duration)
        steering_vec = combined_vector.to(self.device)
        hook_fn = make_steering_hook(steering_vec, strength, max_act)
        with self.model.hooks(fwd_hooks=[(self.hook_name, hook_fn)]):
            audio = self.model.generate(prompts, progress=True)
        return audio
