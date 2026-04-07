"""Patch musicdiscovery codebase for Apple Silicon MPS support."""
import os

PATCHES = [
    {
        "file": "sae_components/musicgen_hooked.py",
        "old": 'with torch.amp.autocast("cuda"):',
        "new": 'with torch.amp.autocast("cuda", enabled=(self.device == "cuda")):'
    },
    {
        "file": "steering_concepts.py",
        "old": 'DEVICE = "cuda" if torch.cuda.is_available() else "cpu"',
        "new": 'DEVICE = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")'
    },
    {
        "file": "evaluate_steering.py",
        "old": 'DEVICE = "cuda" if torch.cuda.is_available() else "cpu"',
        "new": 'DEVICE = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")'
    },
    {
        "file": "extract_concepts.py",
        "old": '            if cfg.system.device == "cuda":\n                torch.cuda.empty_cache()',
        "new": '            if cfg.system.device == "cuda":\n                torch.cuda.empty_cache()\n            elif cfg.system.device == "mps":\n                torch.mps.empty_cache()'
    },
    {
        "file": "scripts/concept_embeddings.py",
        "old": ".cuda()",
        "new": '.to("mps" if __import__("torch").backends.mps.is_available() else "cpu")',
        "all": True
    },
    {
        "file": "scripts/compute_clapscore.py",
        "old": 'device="cuda"',
        "new": 'device="cuda" if __import__("torch").cuda.is_available() else ("mps" if __import__("torch").backends.mps.is_available() else "cpu")'
    },
]

for patch in PATCHES:
    filepath = patch["file"]
    if not os.path.exists(filepath):
        print(f"SKIP (not found): {filepath}")
        continue

    with open(filepath, "r") as f:
        content = f.read()

    if patch.get("all"):
        new_content = content.replace(patch["old"], patch["new"])
    else:
        new_content = content.replace(patch["old"], patch["new"], 1)

    if content != new_content:
        with open(filepath, "w") as f:
            f.write(new_content)
        print(f"PATCHED: {filepath}")
    else:
        print(f"NO CHANGE (already patched or pattern not found): {filepath}")
