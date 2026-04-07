"""MuseSteer: Real-time interactive music concept steering GUI."""
import os
import tempfile
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

import torch
import torchaudio
import numpy as np
import gradio as gr
import plotly.graph_objects as go

import audiocraft.modules.transformer as tf
tf.set_efficient_attention_backend('torch')

from sae_lens import SAE
from sae_components.musicgen_hooked import HookedMusicGen
from musesteer.multi_layer_steering import MultiLayerSteerer
from musesteer.concept_arithmetic import ConceptArithmetic
from musesteer.temporal_dynamics import TemporalFeatureTracker
from musesteer.concept_registry import ConceptRegistry

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
SAMPLE_RATE = 32000
LAYERS = {
    "hook_layers.5": "Layer 6 — Texture",
    "hook_layers.11": "Layer 12 — Mood",
    "hook_layers.17": "Layer 18 — Instrument",
    "hook_layers.21": "Layer 22 — Genre",
}

# ── Design System: Dark OLED Music Aesthetic ──────────────────────────
# Colors from ui-ux-pro-max design system
COLORS = {
    "bg": "#0A0A1A",
    "surface": "#12122A",
    "surface_hover": "#1A1A3A",
    "border": "#2D2B6B",
    "primary": "#7C3AED",
    "primary_glow": "#8B5CF6",
    "accent": "#22C55E",
    "accent_dim": "#16A34A",
    "text": "#F1F5F9",
    "text_muted": "#94A3B8",
    "destructive": "#EF4444",
    "warm": "#F59E0B",
}

PLOTLY_LAYOUT = dict(
    paper_bgcolor="rgba(10,10,26,0)",
    plot_bgcolor="rgba(18,18,42,0.6)",
    font=dict(color="#94A3B8", family="Poppins, sans-serif", size=11),
    margin=dict(l=50, r=20, t=40, b=40),
    xaxis=dict(gridcolor="rgba(45,43,107,0.3)", zerolinecolor="rgba(45,43,107,0.3)"),
    yaxis=dict(gridcolor="rgba(45,43,107,0.3)", zerolinecolor="rgba(45,43,107,0.3)"),
)

CSS = """
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;500;600;700&family=Righteous&display=swap');

/* ── Global Reset ── */
:root {
    --bg: #0A0A1A;
    --surface: #12122A;
    --surface-hover: #1A1A3A;
    --border: #2D2B6B;
    --primary: #7C3AED;
    --primary-glow: #8B5CF6;
    --accent: #22C55E;
    --text: #F1F5F9;
    --text-muted: #94A3B8;
}

body, .gradio-container {
    background: var(--bg) !important;
    font-family: 'Poppins', sans-serif !important;
    color: var(--text) !important;
}

.gradio-container {
    max-width: 1200px !important;
    margin: 0 auto !important;
}

/* ── Header ── */
.hero-title {
    font-family: 'Righteous', sans-serif !important;
    font-size: 3.2rem !important;
    background: linear-gradient(135deg, #8B5CF6 0%, #7C3AED 40%, #22C55E 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    text-align: center;
    margin: 0 !important;
    padding: 0.5rem 0 0 0 !important;
    line-height: 1.2 !important;
    text-shadow: 0 0 40px rgba(124, 58, 237, 0.3);
    letter-spacing: -0.02em;
}

.hero-subtitle {
    text-align: center;
    color: var(--text-muted) !important;
    font-size: 0.95rem !important;
    font-weight: 300 !important;
    margin: 0.25rem 0 1.5rem 0 !important;
    letter-spacing: 0.04em;
}

.hero-badge {
    text-align: center;
    margin-bottom: 1.5rem !important;
}

.hero-badge span {
    background: linear-gradient(135deg, rgba(124,58,237,0.15), rgba(34,197,94,0.1));
    border: 1px solid rgba(124,58,237,0.3);
    border-radius: 100px;
    padding: 6px 18px;
    font-size: 0.75rem;
    color: var(--primary-glow);
    letter-spacing: 0.06em;
    font-weight: 500;
    text-transform: uppercase;
}

/* ── Tabs ── */
.tabs > .tab-nav {
    background: var(--surface) !important;
    border: 1px solid var(--border) !important;
    border-radius: 12px !important;
    padding: 4px !important;
    gap: 4px !important;
    margin-bottom: 1.5rem !important;
}

.tabs > .tab-nav > button {
    background: transparent !important;
    color: var(--text-muted) !important;
    border: none !important;
    border-radius: 8px !important;
    padding: 10px 20px !important;
    font-family: 'Poppins', sans-serif !important;
    font-weight: 500 !important;
    font-size: 0.85rem !important;
    transition: all 0.2s ease !important;
    letter-spacing: 0.02em;
}

.tabs > .tab-nav > button.selected {
    background: linear-gradient(135deg, var(--primary), rgba(124,58,237,0.7)) !important;
    color: white !important;
    box-shadow: 0 4px 20px rgba(124,58,237,0.3) !important;
}

.tabs > .tab-nav > button:hover:not(.selected) {
    background: var(--surface-hover) !important;
    color: var(--text) !important;
}

/* ── Panels ── */
.panel {
    background: var(--surface) !important;
    border: 1px solid var(--border) !important;
    border-radius: 16px !important;
    padding: 1.5rem !important;
}

/* ── Input Styling ── */
.gradio-textbox textarea,
.gradio-textbox input,
.gradio-dropdown select,
.gradio-dropdown input {
    background: var(--bg) !important;
    border: 1px solid var(--border) !important;
    border-radius: 10px !important;
    color: var(--text) !important;
    font-family: 'Poppins', sans-serif !important;
    padding: 10px 14px !important;
    transition: border-color 0.2s ease !important;
}

.gradio-textbox textarea:focus,
.gradio-textbox input:focus {
    border-color: var(--primary) !important;
    box-shadow: 0 0 0 3px rgba(124,58,237,0.15) !important;
    outline: none !important;
}

/* ── Sliders ── */
.gradio-slider input[type="range"] {
    accent-color: var(--primary) !important;
}

.gradio-slider label span {
    color: var(--text-muted) !important;
    font-size: 0.82rem !important;
}

/* ── Buttons ── */
.primary-btn, button.primary {
    background: linear-gradient(135deg, #7C3AED, #6D28D9) !important;
    border: none !important;
    border-radius: 12px !important;
    color: white !important;
    font-family: 'Poppins', sans-serif !important;
    font-weight: 600 !important;
    font-size: 0.95rem !important;
    padding: 12px 28px !important;
    cursor: pointer !important;
    transition: all 0.25s ease !important;
    box-shadow: 0 4px 20px rgba(124,58,237,0.25) !important;
    letter-spacing: 0.02em;
}

.primary-btn:hover, button.primary:hover {
    transform: translateY(-1px) !important;
    box-shadow: 0 8px 30px rgba(124,58,237,0.4) !important;
}

.primary-btn:active, button.primary:active {
    transform: translateY(0) !important;
}

/* ── Accordion ── */
.gradio-accordion {
    background: rgba(18,18,42,0.5) !important;
    border: 1px solid var(--border) !important;
    border-radius: 12px !important;
    margin-bottom: 8px !important;
    overflow: hidden;
}

.gradio-accordion > .label-wrap {
    padding: 12px 16px !important;
    cursor: pointer;
}

.gradio-accordion > .label-wrap span {
    color: var(--text) !important;
    font-weight: 500 !important;
    font-size: 0.88rem !important;
}

/* ── Audio Player ── */
.gradio-audio {
    background: var(--surface) !important;
    border: 1px solid var(--border) !important;
    border-radius: 12px !important;
}

/* ── Section Labels ── */
.section-label {
    font-family: 'Righteous', sans-serif !important;
    font-size: 1.3rem !important;
    color: var(--text) !important;
    margin-bottom: 0.5rem !important;
    padding-bottom: 0.5rem;
    border-bottom: 1px solid rgba(45,43,107,0.4);
}

.section-desc {
    color: var(--text-muted) !important;
    font-size: 0.82rem !important;
    font-weight: 300 !important;
    margin-bottom: 1rem !important;
    line-height: 1.5;
}

/* ── Footer ── */
.footer-text {
    text-align: center;
    color: rgba(148,163,184,0.5) !important;
    font-size: 0.75rem !important;
    padding: 2rem 0 1rem 0;
    letter-spacing: 0.04em;
}

/* ── Plot Container ── */
.gradio-plot {
    border-radius: 12px !important;
    overflow: hidden;
}

/* ── Markdown ── */
.gradio-markdown p, .gradio-markdown h3 {
    color: var(--text) !important;
}

.gradio-markdown em {
    color: var(--text-muted) !important;
}

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: var(--bg); }
::-webkit-scrollbar-thumb { background: var(--border); border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: var(--primary); }

/* ── Warning Box ── */
.warning-box {
    background: rgba(245,158,11,0.08) !important;
    border: 1px solid rgba(245,158,11,0.25) !important;
    border-radius: 10px;
    padding: 12px 16px !important;
    color: #FBBF24 !important;
    font-size: 0.82rem !important;
}
"""


def load_models():
    """Load MusicGen and all SAEs."""
    model = HookedMusicGen("facebook/musicgen-small", device=DEVICE)
    saes = {}
    for hook_name in LAYERS:
        checkpoint_dir = f"checkpoints/{hook_name}/facebook/musicgen-small/"
        if os.path.exists(checkpoint_dir):
            saes[hook_name] = SAE.load_from_pretrained(checkpoint_dir, device=DEVICE)
            print(f"  Loaded SAE for {hook_name}")
        else:
            print(f"  WARNING: No checkpoint for {hook_name}")
    return model, saes


def create_spectrogram(audio_np: np.ndarray, sr: int = SAMPLE_RATE) -> go.Figure:
    """Create a styled plotly spectrogram."""
    from scipy import signal
    f, t, Sxx = signal.spectrogram(audio_np, fs=sr, nperseg=1024, noverlap=512)
    fig = go.Figure(data=go.Heatmap(
        z=10 * np.log10(Sxx + 1e-10),
        x=t, y=f,
        colorscale=[
            [0, "#0A0A1A"],
            [0.2, "#1A1A3A"],
            [0.4, "#312E81"],
            [0.6, "#7C3AED"],
            [0.8, "#8B5CF6"],
            [1.0, "#22C55E"],
        ],
        colorbar=dict(
            title=dict(text="dB", font=dict(size=10, color="#94A3B8")),
            tickfont=dict(size=9, color="#64748B"),
            bgcolor="rgba(0,0,0,0)",
            borderwidth=0,
        ),
        showscale=True,
    ))
    layout = {**PLOTLY_LAYOUT}
    layout["yaxis"] = dict(range=[0, 8000], gridcolor="rgba(45,43,107,0.2)")
    fig.update_layout(
        **layout,
        title=dict(text="Spectrogram", font=dict(size=13, color="#F1F5F9")),
        xaxis_title="Time (s)",
        yaxis_title="Frequency (Hz)",
        height=280,
    )
    return fig


def _load_feature_labels() -> dict[int, str]:
    """Load CLAP-based feature labels if available."""
    import json
    try:
        with open("checkpoints/feature_labels.json") as f:
            data = json.load(f)
        return {int(k): v.get("display_label", f"F{k}") for k, v in data.items()}
    except FileNotFoundError:
        return {}

_FEATURE_LABELS = _load_feature_labels()


def create_temporal_heatmap(timeline: np.ndarray, feature_indices: list[int]) -> go.Figure:
    """Create a styled plotly heatmap of feature activations over time."""
    y_labels = [_FEATURE_LABELS.get(idx, f"F{idx}") for idx in feature_indices]
    fig = go.Figure(data=go.Heatmap(
        z=timeline.T,
        x=list(range(timeline.shape[0])),
        y=y_labels,
        colorscale=[
            [0, "#0A0A1A"],
            [0.3, "#312E81"],
            [0.5, "#7C3AED"],
            [0.7, "#D946EF"],
            [1.0, "#F59E0B"],
        ],
        colorbar=dict(
            title=dict(text="Activation", font=dict(size=10, color="#94A3B8")),
            tickfont=dict(size=9, color="#64748B"),
            bgcolor="rgba(0,0,0,0)",
            borderwidth=0,
        ),
    ))
    fig.update_layout(
        **PLOTLY_LAYOUT,
        title=dict(text="Feature Activations Over Time", font=dict(size=13, color="#F1F5F9")),
        xaxis_title="Generation Timestep",
        yaxis_title="Feature",
        height=380,
    )
    return fig


def empty_plot(title: str = "") -> go.Figure:
    """Create an empty styled plot placeholder."""
    fig = go.Figure()
    fig.update_layout(
        **PLOTLY_LAYOUT,
        title=dict(text=title, font=dict(size=13, color="#64748B")),
        height=280,
        annotations=[dict(
            text="Generate audio to see visualization",
            xref="paper", yref="paper", x=0.5, y=0.5,
            showarrow=False,
            font=dict(size=13, color="#4B5563"),
        )],
    )
    return fig


def build_app(model, saes, registry):
    """Build the Gradio interface."""
    steerer = MultiLayerSteerer(model, saes, device=DEVICE)

    tracking_sae = saes.get("hook_layers.21") or (list(saes.values())[0] if saes else None)
    tracker = TemporalFeatureTracker(model, tracking_sae, device=DEVICE) if tracking_sae else None

    def generate_audio(prompt, duration, *slider_values):
        steerer.clear_steerings()
        slider_idx = 0
        for hook_name in LAYERS:
            if hook_name not in saes:
                continue
            concepts = registry.get_by_layer(hook_name)[:10]
            for concept in concepts:
                if slider_idx < len(slider_values):
                    strength = slider_values[slider_idx]
                    if abs(strength) > 0.05:
                        steerer.add_steering(
                            hook_name=hook_name,
                            feature_idx=concept.feature_idx,
                            strength=strength,
                            max_act=5.0
                        )
                slider_idx += 1

        audio = steerer.generate([prompt], duration=duration)
        audio_np = audio[0, 0].cpu().numpy()
        temp_path = os.path.join(tempfile.gettempdir(), "musesteer_output.wav")
        torchaudio.save(temp_path, audio[0].cpu(), SAMPLE_RATE)
        return temp_path, create_spectrogram(audio_np)

    def generate_with_tracking(prompt, duration):
        if tracker is None:
            return None, empty_plot("Spectrogram"), empty_plot("Timeline")
        audio, timeline = tracker.generate_and_track([prompt], duration=duration)
        audio_np = audio[0, 0].cpu().numpy()
        temp_path = os.path.join(tempfile.gettempdir(), "musesteer_tracked.wav")
        torchaudio.save(temp_path, audio[0].cpu(), SAMPLE_RATE)
        if timeline.size > 0:
            filtered, indices = tracker.get_top_features_over_time(timeline, top_k=15)
            heatmap = create_temporal_heatmap(filtered, indices)
        else:
            heatmap = empty_plot("Timeline")
        return temp_path, create_spectrogram(audio_np), heatmap

    def do_arithmetic(prompt, hook_name, add_str, sub_str, strength):
        if hook_name not in saes:
            return None, empty_plot("Result")
        arith = ConceptArithmetic(model, saes[hook_name], device=DEVICE)
        additions = [(int(x.strip()), 1.0) for x in add_str.split(",") if x.strip()]
        subtractions = [(int(x.strip()), 1.0) for x in sub_str.split(",") if x.strip()] if sub_str.strip() else []
        combined = arith.combine(additions, subtractions)
        audio = arith.generate_with_arithmetic(
            [prompt], combined, strength=strength, max_act=5.0, duration=10.0
        )
        temp_path = os.path.join(tempfile.gettempdir(), "musesteer_arithmetic.wav")
        torchaudio.save(temp_path, audio[0].cpu(), SAMPLE_RATE)
        return temp_path, create_spectrogram(audio[0, 0].cpu().numpy())

    # ── Build UI ──────────────────────────────────────────────────────
    with gr.Blocks(title="MuseSteer") as app:

        # Header

        if not saes:
            gr.HTML('<div class="warning-box">No SAE checkpoints found. Train SAEs first to enable steering.</div>')

        with gr.Tabs():

            # ══ Tab 1: Concept Steering ══════════════════════════════
            with gr.Tab("Concept Steering"):
                with gr.Row(equal_height=False):
                    with gr.Column(scale=2):
                        gr.HTML('<div class="section-label">Controls</div>')
                        gr.HTML('<div class="section-desc">Steer musical concepts at different layers of MusicGen\'s neural network. Each slider controls how strongly a discovered concept influences generation.</div>')

                        prompt = gr.Textbox(
                            label="Text Prompt",
                            value="Simple melody",
                            lines=1,
                            placeholder="Describe the music you want to generate...",
                        )
                        duration = gr.Slider(3, 30, value=10, step=1, label="Duration (seconds)")

                        sliders = []
                        for hook_name, layer_label in LAYERS.items():
                            if hook_name not in saes:
                                continue
                            with gr.Accordion(layer_label, open=(hook_name == "hook_layers.21")):
                                concepts = registry.get_by_layer(hook_name)[:10]
                                for concept in concepts:
                                    s = gr.Slider(
                                        -1.0, 1.0, value=0.0, step=0.05,
                                        label=f"{concept.label}"
                                    )
                                    sliders.append(s)

                        generate_btn = gr.Button(
                            "Generate",
                            variant="primary",
                            size="lg",
                        )

                    with gr.Column(scale=3):
                        gr.HTML('<div class="section-label">Output</div>')
                        audio_out = gr.Audio(label="Generated Audio", type="filepath")
                        spectrogram = gr.Plot(value=empty_plot("Spectrogram"))

                generate_btn.click(
                    fn=generate_audio,
                    inputs=[prompt, duration] + sliders,
                    outputs=[audio_out, spectrogram]
                )

            # ══ Tab 2: Temporal Dynamics ═════════════════════════════
            with gr.Tab("Temporal Dynamics"):
                gr.HTML('<div class="section-label">Neural Compositional Arc</div>')
                gr.HTML('<div class="section-desc">Watch which SAE features activate over time during generation. Reveals how MusicGen\'s internal representations evolve as it composes — the AI\'s "creative process" made visible.</div>')

                with gr.Row(equal_height=False):
                    with gr.Column(scale=1):
                        track_prompt = gr.Textbox(
                            label="Text Prompt",
                            value="Jazz piano solo",
                            lines=1,
                            placeholder="Try different genres to see different patterns...",
                        )
                        track_duration = gr.Slider(3, 30, value=10, step=1, label="Duration (seconds)")
                        track_btn = gr.Button("Generate & Track", variant="primary")

                    with gr.Column(scale=2):
                        track_audio = gr.Audio(label="Generated Audio", type="filepath")

                track_spec = gr.Plot(value=empty_plot("Spectrogram"))
                track_heatmap = gr.Plot(value=empty_plot("Feature Activation Timeline"))

                track_btn.click(
                    fn=generate_with_tracking,
                    inputs=[track_prompt, track_duration],
                    outputs=[track_audio, track_spec, track_heatmap]
                )

            # ══ Tab 3: Concept Arithmetic ════════════════════════════
            with gr.Tab("Concept Arithmetic"):
                gr.HTML('<div class="section-label">Vector Arithmetic on Musical Concepts</div>')
                # Build concept reference for arithmetic
                concept_ref_lines = []
                for idx, label in sorted(_FEATURE_LABELS.items(), key=lambda x: x[1]):
                    concept_ref_lines.append(f"**{idx}** = {label}")
                concept_ref = " | ".join(concept_ref_lines[:20]) if concept_ref_lines else "No labels available"

                gr.HTML(f'<div class="section-desc">Combine discovered concept directions via addition and subtraction. Like word2vec arithmetic but for music: <em>"Jazz + Electronic - Acoustic = ?"</em></div>')
                gr.Markdown(f"*Available concepts:* {concept_ref}")

                with gr.Row(equal_height=False):
                    with gr.Column(scale=1):
                        arith_prompt = gr.Textbox(
                            label="Base Prompt",
                            value="Simple melody",
                            placeholder="Starting point for generation...",
                        )
                        arith_hook = gr.Dropdown(
                            choices=list(LAYERS.keys()),
                            value="hook_layers.21",
                            label="Layer",
                        )

                        with gr.Row():
                            add_features = gr.Textbox(
                                label="Add concepts (indices)",
                                value="1060,7348",
                                placeholder="e.g. 1060,7348 (Electronic + Jazz)",
                                scale=1,
                            )
                            sub_features = gr.Textbox(
                                label="Subtract concepts (indices)",
                                value="647",
                                placeholder="e.g. 647 (Dreamy)",
                                scale=1,
                            )

                        arith_strength = gr.Slider(0.0, 2.0, value=0.8, step=0.1, label="Strength")
                        arith_btn = gr.Button("Generate", variant="primary")

                    with gr.Column(scale=2):
                        arith_audio = gr.Audio(label="Result", type="filepath")
                        arith_spec = gr.Plot(value=empty_plot("Result Spectrogram"))

                arith_btn.click(
                    fn=do_arithmetic,
                    inputs=[arith_prompt, arith_hook, add_features, sub_features, arith_strength],
                    outputs=[arith_audio, arith_spec]
                )

        # Footer
        gr.HTML('<div class="footer-text">MUSESTEER \u00b7 Mechanistic Interpretability \u00d7 Generative Music \u00b7 Built with SAEs on MusicGen-Small</div>')

    return app


def main():
    print("\n  \033[35m\u2588\u2588\u2588\u2588\u2588\u2588\u2588\u2588\033[0m  MuseSteer")
    print("  Loading models...")
    model, saes = load_models()

    print("  Loading concept registry...")
    registry = ConceptRegistry()
    filtered_path = "checkpoints/filtered_features.json"
    labels_path = "labels_essentia.jsonl"
    if os.path.exists(filtered_path):
        registry.load_from_essentia(labels_path, filtered_path)
    else:
        print("  Warning: No filtered features found.")

    print(f"  {len(registry.concepts)} concepts across {len(registry.get_all_layers())} layers")
    print("  Launching UI...\n")

    app = build_app(model, saes, registry)
    app.launch(share=False, server_name="0.0.0.0", server_port=7860, css=CSS, theme=gr.themes.Base())


if __name__ == "__main__":
    main()
