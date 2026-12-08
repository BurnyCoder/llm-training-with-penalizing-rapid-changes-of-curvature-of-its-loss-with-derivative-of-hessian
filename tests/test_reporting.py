"""Check that the public progress views, paper and live feed share the same real records."""

import json
import math

from pypdf import PdfReader

from thirdloss.reporting import build_report, study_snapshot


def test_examples_label_an_eligible_run_and_preserve_the_fixed_sample_order():
    from thirdloss.report_records import example_runs
    fields = {"stage":"abstracts","method":"third","status":"complete","samples":[{"continuation":"example"}]}
    rows = [{**fields,"id":key,"phase":phase} for key,phase in
            [("a-archived","diagnostic"),("c-later","pilot"),("b-corrected","pilot")]]
    assert [r["id"] for r in example_runs(rows)] == ["b-corrected"]


def test_snapshot_keeps_full_score_and_trace_semantics(tmp_path):
    """Distinguish raw derivative size, weighted training contribution and full validation."""
    run = tmp_path / "results" / "stories-pilot-s00-third-r03"
    run.mkdir(parents=True)
    config = {"stage": "stories", "phase": "pilot", "seed": 0, "method": "third", "token_budget": 4096}
    (run / "config.json").write_text(json.dumps(config), encoding="utf-8")
    event = {"step": 1, "tokens": 4096, "loss": 3.2, "penalty": 0.03, "dev_nll": 4.0,
             "derivatives": {"third": {"estimate": 7.0}}, "train_seconds": 1.0}
    (run / "events.jsonl").write_bytes(json.dumps(event).encode() + b'\n{"step":')
    (run / "summary.json").write_text('{"dev_nll":3.9,"status":"complete"}', encoding="utf-8")
    record = study_snapshot(tmp_path)["runs"][0]
    assert record["dev_nll"] == 3.9
    assert record["dev_perplexity"] == math.exp(3.9)
    assert "test_perplexity" not in record
    assert record["target_tokens"] == record["tokens"] == 4096
    assert record["events"][0]["raw_third"] == 7.0
    assert record["events"][0]["penalty"] == 0.03
    assert record["events_total"] == 1
    (run / "summary.json").unlink()
    assert "dev_perplexity" not in study_snapshot(tmp_path)["runs"][0]


def test_report_before_first_run_keeps_readme_and_emits_protocol_paper(tmp_path):
    """A fresh checkout supports an explicit, illustrated preregistration-only publication."""
    readme = tmp_path / "README.md"
    readme.write_text("# Intro\n\nRelated work.\n\n<!-- SETUP:START -->\n<!-- SETUP:END -->\n\n<!-- RESULTS:START -->\n"
                      "<!-- RESULTS:END -->\n\n## Reproduction\n\n<!-- STATUS:START -->\n<!-- STATUS:END -->\n\n"
                      "<!-- MILESTONES:START -->\n<!-- MILESTONES:END -->", encoding="utf-8")
    study = build_report(tmp_path)
    assert not study["runs"]
    # Optional setup and status sections are filled even before the first run.
    assert "The setup table appears after the first full-budget run" in readme.read_text(encoding="utf-8")
    assert "### Current and planned runs" in readme.read_text(encoding="utf-8")
    assert (tmp_path / "docs" / "figures" / "architecture.png").is_file()
    # The geometry examples have exact formulas and can be drawn before any training run.
    assert (tmp_path / "docs" / "figures" / "penalty-directions.png").is_file()
    assert not (tmp_path / "docs" / "figures" / "paired.png").exists()
    # The shareable summary card and poster explain the protocol even before results exist.
    assert (tmp_path / "docs" / "figures" / "summary-card.png").is_file()
    assert (tmp_path / "docs" / "figures" / "poster.png").is_file()
    assert not (tmp_path / "docs" / "figures" / "dev-gap.gif").exists()
    assert "Related work." in readme.read_text(encoding="utf-8")
    assert "## Reproduction" in readme.read_text(encoding="utf-8")
    assert "AI statement" not in readme.read_text(encoding="utf-8")
    tasks = [line for line in readme.read_text(encoding="utf-8").splitlines() if line.startswith("- [")]
    assert tasks[-1].startswith("- [ ] Run the final seed-sensitivity analysis")
    assert all(line.startswith("- [ ]") for line in tasks)
    reader = PdfReader(tmp_path / "reports" / "paper.pdf")
    text = " ".join(page.extract_text() for page in reader.pages)
    assert "AI statement" in text
    assert "Awaiting paired test results" in text
    assert "Libor" in text
    # Check that the PDF font preserves the symbols in the proposed schedule and width test.
    appendix = " ".join(reader.pages[-1].extract_text().split())
    assert "λt = max(λt−1, λmax max(0, 1 − ct/c*))" in appendix
    assert "Lprobe(θ ± re) − Lprobe(θ) ≥ δ" in appendix


def test_development_gap_animation_uses_matched_confirmatory_checkpoints(tmp_path):
    """The animated view needs equal-provenance AdamW, trace and third-order runs with shared checkpoints."""
    from thirdloss.report_figures import build_figures
    from thirdloss.report_records import study_snapshot as snapshot
    study = snapshot(tmp_path)
    study["context"]["stories"]["selection"] = {"ratios": {"third": .01, "trace": .01}}
    for seed in (1, 2):
        for offset, method in enumerate(("ce", "trace", "third")):
            study["runs"].append({
                "id": f"{seed}-{method}", "stage": "stories", "phase": "confirm", "method": method, "seed": seed,
                "ratio": .01 if offset else 0., "tokens": 2**24, "status": "complete", "dev_nll": 3. - offset / 100,
                "initial_trainable_sha256": str(seed), "data_manifest_sha256": "same", "dev_tokens": 256,
                "events": [{"tokens": t, "dev_nll": 4. - t / 2**25 - offset * seed / 1000} for t in (2**22, 2**23, 2**24)]})
    products = build_figures(study, tmp_path / "figures")
    assert products["dev_gap"] == "dev-gap.gif"
    assert (tmp_path / "figures" / "dev-gap.gif").read_bytes()[:6] == b"GIF89a"
    assert {"summary_card", "poster"} <= products.keys()


def test_setup_table_reads_budgets_corpora_and_derivative_precision_from_records():
    """The README setup table states recorded values, taking derivative precision from a third-order run."""
    from thirdloss.readme_setup import setup_table
    splits = {s: {"documents": n, "tokens": 10 * n} for s, n in (("train", 1000), ("dev", 20), ("test", 30))}
    shared = {"stage": "abstracts", "phase": "confirm", "seed": 1, "status": "complete", "trainable_parameters": 786432,
              "token_budget": 524288, "batch_windows": 8, "context": 128, "device": "cuda", "gpu": "GPU", "torch": "2"}
    study = {"runs": [{**shared, "id": "a-ce", "method": "ce"},
                      {**shared, "id": "a-third", "method": "third", "derivative_dtype": "float64", "derivative_device": "cpu"}],
             "context": {"stories": {}, "abstracts": {"datasets": {"sources": [{"repo": "org/data", "revision": "abc"}],
                                                                 "splits": splits},
                                                    "selection": {"candidates": {"third": [{"ratio": .01}, {"ratio": .1}]},
                                                                  "ratios": {"third": .01}}}},
             "stages": {"abstracts": {"n_expected_seeds": 8}}}
    table = setup_table(study)
    assert "Pythia-410M" in table and "TinyStories" not in table
    assert "| 1,000 / 20 / 30 |" in table and "| — / 524,288 |" in table
    assert "| float64 on cpu |" in table and "1%, 10% / third 1%" in table


def test_technology_table_reads_constraints_and_locked_versions(tmp_path):
    """Versions come from pyproject.toml and uv.lock, and transitive packages are labeled as such."""
    from thirdloss.readme_setup import technology_table
    assert "needs pyproject.toml and uv.lock" in technology_table(tmp_path)
    (tmp_path / "pyproject.toml").write_text('[project]\nrequires-python = ">=3.12"\ndependencies = ["torch==9.1.0"]\n',
                                             encoding="utf-8")
    (tmp_path / "uv.lock").write_text('[[package]]\nname = "torch"\nversion = "9.1.0+cu1"\n\n'
                                      '[[package]]\nname = "pillow"\nversion = "4.2"\n', encoding="utf-8")
    table = technology_table(tmp_path)
    assert "| `==9.1.0` | 9.1.0+cu1 |" in table and "| via a dependency | 4.2 |" in table and "`>=3.12`" in table


def test_poster_conclusion_states_each_registered_decision_in_words():
    """The poster's conclusion names significant and non-significant baselines and pending stages."""
    from thirdloss.report_figures import conclusion
    comparisons = {"ce": {"interpretation": "inconclusive"}, "trace": {"interpretation": "improved"}}
    text = conclusion({"stages": {"stories": {"complete": True, "status": "inconclusive", "comparisons": comparisons},
                                  "abstracts": {"complete": False}}})
    assert ("third order was significantly better than Hessian trace, and not significantly better than AdamW on test NLL. "
            "This does not support the preregistered hypothesis.") in text
    assert "Pythia-410M adapters: the registered test is still pending." in text
