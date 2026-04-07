"""Auto-label SAE features by generating steered audio and classifying with CLAP.

For each feature, generates a short audio clip steered by that feature,
then uses CLAP to find the closest musical description.
"""
import os
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

import json
import torch
import torchaudio
import numpy as np

import audiocraft.modules.transformer as tf
tf.set_efficient_attention_backend('torch')

from sae_lens import SAE
from sae_components.musicgen_hooked import HookedMusicGen
from musesteer.multi_layer_steering import make_steering_hook

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"

# Musical concept candidates for CLAP matching
CONCEPT_CANDIDATES = [
    # Genres
    "jazz music", "classical piano", "electronic dance music", "rock guitar",
    "hip hop beat", "ambient atmosphere", "folk acoustic guitar", "blues harmonica",
    "reggae rhythm", "country western", "metal heavy distortion", "pop melody",
    "funk bass groove", "soul R&B vocals", "latin percussion", "world music ethnic",

    # Instruments
    "piano solo", "guitar strumming", "drum beat percussion", "bass line",
    "violin strings", "synthesizer electronic", "trumpet brass", "flute woodwind",
    "organ church", "harp gentle", "saxophone smooth", "choir vocals",

    # Mood / Energy
    "calm relaxing peaceful", "energetic fast upbeat", "dark moody intense",
    "happy cheerful bright", "sad melancholic slow", "mysterious suspenseful",
    "romantic gentle soft", "aggressive powerful loud", "dreamy ethereal floating",
    "groovy rhythmic danceable",

    # Texture / Production
    "reverb spacious echo", "distorted noisy gritty", "clean clear crisp",
    "low bass deep rumble", "high pitched bright treble", "rhythmic percussive pattern",
    "sustained pad drone", "staccato short plucked", "silence quiet empty",
    "full orchestral rich",
]


def label_features(
    checkpoint_dir: str = "checkpoints/hook_layers.21/facebook/musicgen-small/",
    filtered_path: str = "checkpoints/filtered_features.json",
    output_path: str = "checkpoints/feature_labels.json",
    duration: float = 3.0,
    strength: float = 1.0,
    max_act: float = 8.0,
):
    print("Loading models...")
    model = HookedMusicGen("facebook/musicgen-small", device=DEVICE)
    model.model.set_generation_params(duration=duration)
    sae = SAE.load_from_pretrained(checkpoint_dir, device=DEVICE)
    hook_name = sae.cfg.hook_name

    print("Loading CLAP...")
    import laion_clap
    clap = laion_clap.CLAP_Module(enable_fusion=False)
    clap.load_ckpt()

    # Pre-compute text embeddings for all candidates
    print(f"Embedding {len(CONCEPT_CANDIDATES)} concept candidates...")
    text_embeds = clap.get_text_embedding(CONCEPT_CANDIDATES, use_tensor=True)
    text_embeds = text_embeds / text_embeds.norm(dim=-1, keepdim=True)

    # Generate baseline (no steering)
    print("Generating baseline...")
    baseline_audio = model.generate(["Simple melody"], progress=False)
    baseline_np = baseline_audio[0, 0].cpu().numpy()
    torchaudio.save("/tmp/musesteer_baseline.wav", baseline_audio[0].cpu(), 32000)

    # Get baseline CLAP embedding
    baseline_embed = clap.get_audio_embedding_from_filelist(["/tmp/musesteer_baseline.wav"], use_tensor=True)
    baseline_embed = baseline_embed / baseline_embed.norm(dim=-1, keepdim=True)

    # Load filtered features
    with open(filtered_path) as f:
        filtered = json.load(f)

    hook_key = [k for k in filtered.keys() if "hook_layers" in k][0]
    feature_indices = filtered[hook_key]["valid_indices"]
    print(f"\nLabeling {len(feature_indices)} features...")

    results = {}
    for i, feat_idx in enumerate(feature_indices):
        # Generate steered audio
        steering_vec = sae.W_dec[feat_idx].to(DEVICE)
        hook_fn = make_steering_hook(steering_vec, strength, max_act)

        with model.hooks(fwd_hooks=[(hook_name, hook_fn)]):
            steered_audio = model.generate(["Simple melody"], progress=False)

        # Save temp file for CLAP
        temp_path = f"/tmp/musesteer_feat_{feat_idx}.wav"
        torchaudio.save(temp_path, steered_audio[0].cpu(), 32000)

        # Get CLAP embedding
        audio_embed = clap.get_audio_embedding_from_filelist([temp_path], use_tensor=True)
        audio_embed = audio_embed / audio_embed.norm(dim=-1, keepdim=True)

        # Compute similarity to all concepts
        similarities = (audio_embed @ text_embeds.T).squeeze(0)

        # Also compute delta from baseline (what changed)
        baseline_sims = (baseline_embed @ text_embeds.T).squeeze(0)
        delta_sims = similarities - baseline_sims

        # Top matches by absolute similarity
        top_abs_idx = similarities.argmax().item()
        top_abs_score = similarities[top_abs_idx].item()

        # Top matches by delta (what the feature ADDS)
        top_delta_idx = delta_sims.argmax().item()
        top_delta_score = delta_sims[top_delta_idx].item()

        # Use delta-based label (more meaningful — what the feature changes)
        label = CONCEPT_CANDIDATES[top_delta_idx]
        # Clean up the label
        label_clean = label.split(" ")[0].capitalize()
        if len(label.split(" ")) > 1:
            label_clean = " ".join(w.capitalize() for w in label.split(" ")[:2])

        results[str(feat_idx)] = {
            "feature_idx": feat_idx,
            "label": label_clean,
            "full_description": CONCEPT_CANDIDATES[top_delta_idx],
            "delta_score": round(top_delta_score, 4),
            "abs_label": CONCEPT_CANDIDATES[top_abs_idx],
            "abs_score": round(top_abs_score, 4),
            "top5_deltas": [
                {"label": CONCEPT_CANDIDATES[j], "score": round(delta_sims[j].item(), 4)}
                for j in delta_sims.argsort(descending=True)[:5].tolist()
            ],
        }

        print(f"  [{i+1}/{len(feature_indices)}] Feature {feat_idx}: {label_clean} (delta={top_delta_score:.3f})")

        # Cleanup temp file
        os.remove(temp_path)

    # Save results
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nLabels saved to {output_path}")

    # Also update filtered_features.json with labels
    filtered[hook_key]["labels"] = {
        str(idx): results[str(idx)]["label"]
        for idx in feature_indices
        if str(idx) in results
    }
    with open(filtered_path, "w") as f:
        json.dump(filtered, f, indent=2)
    print(f"Updated {filtered_path} with labels")


if __name__ == "__main__":
    label_features()
