"""Registry mapping SAE features to human-readable concept labels."""
import json
import os
from dataclasses import dataclass


@dataclass
class Concept:
    feature_idx: int
    hook_name: str
    label: str
    category: str  # genre, mood, instrument, texture
    confidence: float
    activation_rate: float


class ConceptRegistry:
    """Load and query concept labels from Essentia labeling output."""

    def __init__(self):
        self.concepts: list[Concept] = []
        self._by_layer: dict[str, list[Concept]] = {}
        self._by_category: dict[str, list[Concept]] = {}

    def load_from_essentia(self, labels_path: str, features_json_path: str):
        """Load concepts from Essentia labels and filtered features."""
        with open(features_json_path) as f:
            filtered = json.load(f)

        if not os.path.exists(labels_path):
            print(f"Warning: {labels_path} not found, using placeholder labels")
            self._create_placeholder_concepts(filtered)
            return

        labels = {}
        with open(labels_path) as f:
            for line in f:
                data = json.loads(line)
                labels[data["example"]] = data

        for hook_name, info in filtered.items():
            for feat_idx in info["valid_indices"]:
                label_key = f"{hook_name}/feature_{feat_idx}"
                if label_key in labels:
                    label_data = labels[label_key]
                    top_label = self._extract_top_label(label_data)
                    concept = Concept(
                        feature_idx=feat_idx,
                        hook_name=hook_name,
                        label=top_label["description"],
                        category=top_label["category"],
                        confidence=top_label["score"],
                        activation_rate=0.0
                    )
                else:
                    concept = Concept(
                        feature_idx=feat_idx,
                        hook_name=hook_name,
                        label=f"Feature {feat_idx}",
                        category="unknown",
                        confidence=0.0,
                        activation_rate=0.0
                    )
                self.concepts.append(concept)

        self._build_indices()

    def _create_placeholder_concepts(self, filtered: dict):
        """Create concepts from CLAP labels if available, else use placeholders."""
        for hook_name, info in filtered.items():
            clap_labels = info.get("labels", {})
            for i, feat_idx in enumerate(info["valid_indices"][:50]):
                label = clap_labels.get(str(feat_idx), f"Feature {feat_idx}")
                concept = Concept(
                    feature_idx=feat_idx,
                    hook_name=hook_name,
                    label=label,
                    category="auto" if str(feat_idx) in clap_labels else "unknown",
                    confidence=0.0,
                    activation_rate=0.0
                )
                self.concepts.append(concept)
        self._build_indices()

    def _extract_top_label(self, label_data: dict) -> dict:
        """Extract the highest-confidence label from Essentia output."""
        best = {"description": "Unknown", "category": "unknown", "score": 0.0}
        for model_name, predictions in label_data.items():
            if model_name == "example":
                continue
            if isinstance(predictions, list):
                for pred in predictions:
                    if pred["score"] > best["score"]:
                        best = {
                            "description": pred["description"],
                            "category": model_name,
                            "score": pred["score"]
                        }
        return best

    def _build_indices(self):
        """Build lookup indices."""
        self._by_layer = {}
        self._by_category = {}
        for c in self.concepts:
            self._by_layer.setdefault(c.hook_name, []).append(c)
            self._by_category.setdefault(c.category, []).append(c)

    def get_by_layer(self, hook_name: str) -> list[Concept]:
        return self._by_layer.get(hook_name, [])

    def get_by_category(self, category: str) -> list[Concept]:
        return self._by_category.get(category, [])

    def get_all_categories(self) -> list[str]:
        return sorted(self._by_category.keys())

    def get_all_layers(self) -> list[str]:
        return sorted(self._by_layer.keys())
