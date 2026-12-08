"""Describe models, corpora, budgets and hardware for the README from run records and corpus manifests.

Every number comes from a recorded run configuration, a prepared-corpus manifest or a constant that the
training code itself uses, so the table cannot drift from what was actually trained.
"""

from .models import LORA_SETTINGS, PYTHIA, REVISION, StoryConfig
from .readme_comparisons import STAGES
from .report_records import completed, markdown_table


def _record(study, stage, phase, method=None):
    """Use the lowest-seed completed run of a phase (and optionally one method) as the record of that stage's setup."""
    runs = [r for r in study["runs"] if r.get("stage") == stage and r.get("phase") == phase and completed(r)
            and method in (None, r.get("method"))]
    return min(runs, key=lambda r: (r["seed"], r["id"])) if runs else None


def _model(stage):
    """State the architecture from the constructors' own settings."""
    if stage == "stories":
        c = StoryConfig()
        return (f"Decoder-only Transformer trained from scratch: {c.layers} layers, width {c.width}, {c.heads} heads, "
                f"gated SiLU MLP width {c.hidden}, RMSNorm, rotary attention, context {c.context}")
    return (f"[Pythia-410M](https://huggingface.co/{PYTHIA}/tree/{REVISION}) with a frozen backbone and LoRA rank "
            f"{LORA_SETTINGS['r']}, alpha {LORA_SETTINGS['lora_alpha']} on `{', '.join(LORA_SETTINGS['target_modules'])}`")


def setup_table(study):
    """Return a two-stage Markdown table of what was trained, on which data, with which budget and hardware."""
    columns, rows = [], {}
    for stage, name in STAGES.items():
        confirm, pilot = _record(study, stage, "confirm"), _record(study, stage, "pilot")
        third = _record(study, stage, "confirm", "third") or confirm
        data = study["context"][stage].get("datasets", {})
        if not confirm or not data:
            continue
        columns.append(name)
        source = data["sources"][0]
        splits = data["splits"]
        selection = study["context"][stage].get("selection", {})
        candidates = sorted({c["ratio"] for c in selection.get("candidates", {}).get("third", [])})
        chosen = selection.get("ratios", {})
        # Third-order runs without a recorded derivative dtype computed derivatives in float32 on the training device.
        arithmetic = f"{third.get('derivative_dtype') or 'float32'} on {third.get('derivative_device') or third['device']}"
        values = {
            "Model": _model(stage),
            "Trainable parameters": f"{confirm['trainable_parameters']:,}",
            "Corpus": f"[{source['repo']}](https://huggingface.co/datasets/{source['repo']}/tree/{source['revision']})",
            "Documents (train / dev / test)": " / ".join(f"{splits[s]['documents']:,}" for s in ("train", "dev", "test")),
            "Tokens (train / dev / test)": " / ".join(f"{splits[s]['tokens']:,}" for s in ("train", "dev", "test")),
            "Training targets per run (pilot / full)": f"{pilot['token_budget']:,} / {confirm['token_budget']:,}" if pilot
                                                        else f"— / {confirm['token_budget']:,}",
            "Batch": f"{confirm['batch_windows']} windows × {confirm['context']} tokens",
            "Penalty strengths tried / selected": (", ".join(f"{r:.0%}" for r in candidates) + " / "
                                                   + ", ".join(f"{k} {v:.0%}" for k, v in sorted(chosen.items()))),
            "Paired confirmation seeds": f"{study['stages'][stage].get('n_expected_seeds', 0)}",
            "Third-order derivative arithmetic": arithmetic,
            "Hardware and software": f"{confirm['gpu']} · PyTorch {confirm['torch']}",
        }
        for key, value in values.items():
            rows.setdefault(key, []).append(value)
    if not columns:
        return "The setup table appears after the first full-budget run of each stage."
    return markdown_table([[key, *values] for key, values in rows.items()], ["Setting", *columns])
