"""Filter SAE features by activation rate: remove inactive, ubiquitous, and obscure."""
import torch
import json
import argparse
import glob
import os

def filter_features(features_path: str, min_rate: float = 0.01, max_rate: float = 0.25):
    features = torch.load(features_path, weights_only=True)
    activation_rates = (features > 0).float().mean(dim=0)

    valid_mask = (activation_rates >= min_rate) & (activation_rates <= max_rate)
    valid_indices = torch.where(valid_mask)[0].tolist()

    print(f"Total features: {features.shape[1]}")
    print(f"Valid features (rate {min_rate}-{max_rate}): {len(valid_indices)}")
    print(f"Filtered out: {features.shape[1] - len(valid_indices)}")

    return valid_indices, activation_rates

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoints_dir", default="checkpoints")
    parser.add_argument("--min_rate", type=float, default=0.01)
    parser.add_argument("--max_rate", type=float, default=0.25)
    args = parser.parse_args()

    results = {}
    for features_file in glob.glob(os.path.join(args.checkpoints_dir, "**", "validation-features.pt"), recursive=True):
        # Path: checkpoints/hook_layers.21/facebook/musicgen-small/validation-features.pt
        parts = features_file.split("/")
        layer_name = parts[-4] if len(parts) >= 4 else parts[-3]
        valid_indices, rates = filter_features(features_file, args.min_rate, args.max_rate)
        results[layer_name] = {
            "valid_indices": valid_indices,
            "total": len(rates),
            "valid_count": len(valid_indices)
        }
        print(f"\n{layer_name}: {len(valid_indices)}/{len(rates)} valid features")

    output_path = os.path.join(args.checkpoints_dir, "filtered_features.json")
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved to {output_path}")
