"""Describe models, corpora, budgets, hardware and software for the README from records and project files.

Every number comes from a recorded run configuration, a prepared-corpus manifest, a constant that the
training code itself uses, or the project's dependency files, so the tables cannot drift from what was run.
"""

import re
import tomllib
from pathlib import Path

from .models import LORA_SETTINGS, PYTHIA, REVISION, StoryConfig
from .readme_comparisons import STAGES
from .report_records import completed, markdown_table

# What each dependency does in this project, with its documentation. Versions come from pyproject.toml and uv.lock.
ROLES = {
    "torch": ("Training, nested Hessian-vector products and the fourth-order penalty gradient", "https://pytorch.org/docs/stable/autograd.html"),
    "transformers": ("Pinned Pythia-410M model", "https://huggingface.co/docs/transformers"),
    "peft": ("LoRA adapters on the attention projections", "https://huggingface.co/docs/peft"),
    "huggingface-hub": ("Pinned corpus and model downloads, and publication", "https://huggingface.co/docs/huggingface_hub"),
    "tokenizers": ("TinyStories tokenizer trained on training documents", "https://huggingface.co/docs/tokenizers"),
    "safetensors": ("Fitted weight files", "https://huggingface.co/docs/safetensors"),
    "pyarrow": ("Reading the TinyStories parquet shards", "https://arrow.apache.org/docs/python/"),
    "numpy": ("Seeded window and gate sampling, token arrays", "https://numpy.org/doc/stable/"),
    "scipy": ("Independent re-check of the sign tests in the scientific audit", "https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.binomtest.html"),
    "matplotlib": ("Figures, the animation, the summary card and the poster", "https://matplotlib.org/stable/"),
    "pillow": ("GIF encoding for the animation (installed with Matplotlib)", "https://pillow.readthedocs.io/"),
    "reportlab": ("Paper PDF", "https://docs.reportlab.com/"),
    "filelock": ("Locks shared by concurrent training, flatness and publication processes", "https://py-filelock.readthedocs.io/"),
    "httpx": ("Verified public HTTPS fallback for corpus downloads", "https://www.python-httpx.org/"),
    "python-dotenv": ("`.env` configuration", "https://saurabh-kumar.com/python-dotenv/"),
    "psutil": ("Process memory measurements", "https://psutil.readthedocs.io/"),
    "pytest": ("Test suite", "https://docs.pytest.org/"),
    "pypdf": ("Reading the generated paper in tests", "https://pypdf.readthedocs.io/"),
}


def technology_table(root):
    """List Python and each dependency with its role, the constraint in pyproject.toml and the version in uv.lock."""
    root = Path(root)
    if not ((root / "pyproject.toml").is_file() and (root / "uv.lock").is_file()):
        return "The technology table needs pyproject.toml and uv.lock in the project root."
    project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    locked = {p["name"]: p["version"] for p in tomllib.loads((root / "uv.lock").read_text(encoding="utf-8"))["package"]}
    declared = project["project"]["dependencies"] + project.get("dependency-groups", {}).get("dev", [])
    # A requirement string is a name followed by its version specifier (PEP 508): https://peps.python.org/pep-0508/
    constraints = {m["name"].lower(): m["spec"] for m in (re.match(r"(?P<name>[A-Za-z0-9_.-]+)\s*(?P<spec>.*)", d) for d in declared)}
    pinned = root / ".python-version"
    rows = [["[Python](https://docs.python.org/3.12/)", "Interpreter, managed by [uv](https://docs.astral.sh/uv/)",
             f"`{project['project']['requires-python']}`",
             pinned.read_text(encoding="utf-8").strip()+" (`.python-version`)" if pinned.is_file() else "—"]]
    for name, (role, url) in ROLES.items():
        spec = constraints.get(name)
        rows.append([f"[{name}]({url})", role, f"`{spec}`" if spec else "via a dependency", locked.get(name, "—")])
    return markdown_table(rows, ["Package", "Role in this project", "Constraint in pyproject.toml", "Locked version (uv.lock)"])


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
