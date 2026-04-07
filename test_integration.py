"""End-to-end integration test for MuseSteer pipeline."""
import os
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

import torch
import torchaudio

import audiocraft.modules.transformer as tf
tf.set_efficient_attention_backend('torch')

from sae_components.musicgen_hooked import HookedMusicGen
from sae_lens import SAE

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


def test_model_loads():
    print("1. Testing model loading...")
    model = HookedMusicGen("facebook/musicgen-small", device=DEVICE)
    print(f"   Model loaded on {DEVICE}")
    return model


def test_generation(model):
    print("2. Testing generation...")
    model.model.set_generation_params(duration=5)
    audio = model.generate(["Simple melody"], progress=True)
    assert audio.shape[0] == 1
    assert audio.shape[2] > 0
    torchaudio.save("/tmp/musesteer_test_baseline.wav", audio[0].cpu(), 32000)
    print(f"   Generated: {audio.shape}")
    return model


def test_activation_cache(model):
    print("3. Testing activation caching...")
    test_audio = torch.randn(1, 160000, device=DEVICE)
    _, cache = model.run_with_cache(test_audio, names_filter=["hook_layers.21"])
    acts = cache["hook_layers.21"]
    assert acts.shape[-1] == 1024
    print(f"   Cached activations: {acts.shape}")


def test_sae_loading():
    print("4. Testing SAE loading...")
    checkpoint_dir = "checkpoints/hook_layers.21/facebook/musicgen-small/"
    if not os.path.exists(checkpoint_dir):
        print("   SKIP: No checkpoint found (train SAEs first)")
        return None
    sae = SAE.load_from_pretrained(checkpoint_dir, device=DEVICE)
    print(f"   SAE: d_in={sae.cfg.d_in}, d_sae={sae.cfg.d_sae}")
    return sae


def test_steering(model, sae):
    print("5. Testing steering...")
    if sae is None:
        print("   SKIP: No SAE available")
        return

    from musesteer.multi_layer_steering import MultiLayerSteerer
    steerer = MultiLayerSteerer(model, {sae.cfg.hook_name: sae}, device=DEVICE)
    steerer.add_steering(sae.cfg.hook_name, feature_idx=0, strength=0.5, max_act=3.0)
    audio = steerer.generate(["Simple melody"], duration=5.0)
    assert audio.shape[2] > 0
    torchaudio.save("/tmp/musesteer_test_steered.wav", audio[0].cpu(), 32000)
    print(f"   Steered: {audio.shape}")


def test_concept_arithmetic(model, sae):
    print("6. Testing concept arithmetic...")
    if sae is None:
        print("   SKIP: No SAE available")
        return

    from musesteer.concept_arithmetic import ConceptArithmetic
    arith = ConceptArithmetic(model, sae, device=DEVICE)
    combined = arith.combine(additions=[(0, 1.0), (1, 1.0)], subtractions=[(2, 0.5)])
    assert combined.shape == (1024,)
    print(f"   Combined vector norm: {combined.norm().item():.4f}")


def test_temporal_tracking(model, sae):
    print("7. Testing temporal tracking...")
    if sae is None:
        print("   SKIP: No SAE available")
        return

    from musesteer.temporal_dynamics import TemporalFeatureTracker
    tracker = TemporalFeatureTracker(model, sae, device=DEVICE)
    audio, timeline = tracker.generate_and_track(["Jazz"], duration=5.0)
    print(f"   Timeline: {timeline.shape}")


def test_concept_registry():
    print("8. Testing concept registry...")
    import json
    from musesteer.concept_registry import ConceptRegistry

    os.makedirs("/tmp/test_checkpoints", exist_ok=True)
    test_data = {"hook_layers.21": {"valid_indices": [0, 5, 10, 42], "total": 16384, "valid_count": 4}}
    with open("/tmp/test_checkpoints/filtered_features.json", "w") as f:
        json.dump(test_data, f)

    reg = ConceptRegistry()
    reg.load_from_essentia("nonexistent.jsonl", "/tmp/test_checkpoints/filtered_features.json")
    assert len(reg.concepts) == 4
    assert len(reg.get_all_layers()) == 1
    print(f"   Registry: {len(reg.concepts)} concepts, {len(reg.get_all_layers())} layers")


def test_evaluation():
    print("9. Testing evaluation module...")
    from musesteer.evaluation import compute_feature_stats, save_metrics
    print("   Evaluation imports OK")


def test_gui_imports():
    print("10. Testing GUI imports...")
    from musesteer.app import create_spectrogram, create_temporal_heatmap
    import numpy as np
    spec = create_spectrogram(np.random.randn(32000))
    print(f"   Spectrogram figure: {type(spec).__name__}")


if __name__ == "__main__":
    print("=" * 60)
    print("MuseSteer Integration Test")
    print("=" * 60)

    model = test_model_loads()
    test_generation(model)
    test_activation_cache(model)
    sae = test_sae_loading()
    test_steering(model, sae)
    test_concept_arithmetic(model, sae)
    test_temporal_tracking(model, sae)
    test_concept_registry()
    test_evaluation()
    test_gui_imports()

    print("=" * 60)
    print("ALL TESTS PASSED")
    print("=" * 60)
