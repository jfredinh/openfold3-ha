#!/usr/bin/env python3
"""Checks for sign convention, dedup, output guard, reproducibility, dangling references and duplicated helpers.

    nix develop . --command uv run python tests/run_tests.py"""
import pathlib
import re
import subprocess
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))


def test_sign_convention():
    """A flipped sign would invert every conclusion and nothing else would notice."""
    import matrix

    exp_dg = np.array([-11.0, -10.2, -9.7, -9.1, -8.4, -7.6, -7.0, -6.1])

    for scorer, lower_is_tighter in matrix.LOWER_IS_TIGHTER.items():
        sign = 1.0 if lower_is_tighter else -1.0
        perfect = exp_dg if lower_is_tighter else -exp_dg

        rho = spearmanr(sign * perfect, exp_dg).statistic
        assert abs(rho - 1.0) < 1e-12, (
            f"{scorer}: a predictor that is perfect under its own declared "
            f"convention scores {rho:+.4f}, not +1. LOWER_IS_TIGHTER"
            f"[{scorer}] = {lower_is_tighter} is inconsistent with the sign "
            f"this pipeline applies.")

        rho_inv = spearmanr(sign * -perfect, exp_dg).statistic
        assert abs(rho_inv + 1.0) < 1e-12, (
            f"{scorer}: an exactly inverted predictor scores {rho_inv:+.4f}, "
            f"not -1.")

    per_ligand = pd.read_csv(ROOT / "results" / "per_ligand.csv")
    DECISIVE = 0.30
    anchored = 0

    for scorer, lower_is_tighter in matrix.LOWER_IS_TIGHTER.items():
        rows = per_ligand[per_ligand.scorer == scorer]
        if rows.empty:
            continue
        for target, g in rows.groupby("target"):
            lig = pd.read_csv(ROOT / "data" / "series" / target / "ligands.csv")
            lig = lig.dropna(subset=["exp_dg"]).drop_duplicates("smiles")
            exp = lig.set_index(lig.ligand_id.astype(str))["exp_dg"]

            mean_value = g.groupby(g.ligand.astype(str)).value.mean()
            joined = pd.concat([mean_value.rename("pred"), exp.rename("exp")],
                               axis=1, join="inner").dropna()
            if len(joined) < 8:
                continue

            raw = spearmanr(joined.pred.values, joined.exp.values).statistic
            if abs(raw) < DECISIVE:
                continue                      # no signal; cannot settle a sign
            anchored += 1
            expected_positive = lower_is_tighter
            assert (raw > 0) == expected_positive, (
                f"{scorer} on {target}: raw correlation between the scorer's "
                f"own values and measured dG is {raw:+.3f}, but "
                f"LOWER_IS_TIGHTER[{scorer}] = {lower_is_tighter} implies it "
                f"should be {'positive' if expected_positive else 'negative'}."
                f" One of the two is wrong, and if it is the table then every "
                f"correlation this repository publishes for {scorer} has the "
                f"wrong sign.")

    assert anchored >= 3, (
        f"only {anchored} (scorer, target) pairs had enough signal to anchor a "
        f"direction in the data; this test is not actually checking anything. "
        f"Expected at least 3.")

    reported = set(pd.read_csv(ROOT / "results" / "matrix.csv").scorer.unique())
    declared = set(matrix.LOWER_IS_TIGHTER)
    assert reported == declared, (
        f"matrix.csv reports {sorted(reported)} but LOWER_IS_TIGHTER declares "
        f"{sorted(declared)}; a scorer with no declared direction would be "
        f"scored with whatever the lookup happens to return.")

    return (f"{len(declared)} scorers; {anchored} (scorer, target) directions "
            f"anchored in the data")


def test_mcl1_dedup():
    """mcl1 ships 69 records that are 42 distinct compounds."""
    lig = pd.read_csv(ROOT / "data" / "series" / "mcl1" / "ligands.csv")
    measured = lig.dropna(subset=["exp_dg"])
    distinct = measured.drop_duplicates("smiles")

    assert len(lig) == 69, f"expected 69 mcl1 records, found {len(lig)}"
    assert len(distinct) == 42, (
        f"expected 42 distinct mcl1 compounds, found {len(distinct)}")

    spread = measured.groupby("smiles").exp_dg.agg(lambda v: v.max() - v.min())
    assert spread.max() < 1e-9, (
        f"duplicate SMILES disagree on measured affinity by up to "
        f"{spread.max():.4f} kcal/mol; they are not interchangeable and "
        f"drop_duplicates is the wrong operation")

    matrix = pd.read_csv(ROOT / "results" / "matrix.csv")
    for n in matrix[matrix.target == "mcl1"].n.unique():
        assert n <= 42, f"matrix.csv reports n = {n} for mcl1; the ceiling is 42"

    expected_coverage = {"tyk2": 16, "ptp1b": 23, "mcl1": 42}

    fep = pd.read_csv(ROOT / "data" / "series" / "mcl1" / "fep_reference.csv")
    fep = fep.dropna(subset=["Pred. dG (kcal/mol)"])
    fep["base"] = fep["Ligand name"].astype(str).str.replace(
        r"[ _]flip$", "", regex=True)
    ours = measured.copy()
    ours["base"] = ours.ligand_id.astype(str)
    folded = fep[fep["Ligand name"].astype(str) != fep["base"]]
    assert len(folded) == 8, (
        f"expected 8 flip-aliased FEP+ rows on mcl1, found {len(folded)}")
    joined = folded.merge(ours[["base", "exp_dg"]].drop_duplicates("base"),
                          on="base", how="left")
    assert joined.exp_dg.notna().all(), (
        "a flip-aliased FEP+ row names a compound we do not have: "
        f"{joined[joined.exp_dg.isna()].base.tolist()}")
    gap = (joined["Exp. dG (kcal/mol)"] - joined.exp_dg).abs()
    assert gap.max() < 0.01, (
        f"FEP+ disagrees with us about the measured affinity of a "
        f"flip-aliased compound by up to {gap.max():.3f} kcal/mol. The fold "
        f"assumes '<id> flip' is the SAME molecule as '<id>'; if the "
        f"experimental values differ, that assumption is wrong and the "
        f"three-way comparison is mixing compounds.")
    dataset = pd.read_csv(ROOT / "results" / "dataset.csv").set_index("target")
    for target, expected in expected_coverage.items():
        got = int(dataset.loc[target, "fep_covered"])
        assert got == expected, (
            f"FEP+ coverage on {target} is {got}, expected {expected}. "
            f"Coverage is computed by matching ligand names between "
            f"ligands.csv and fep_reference.csv, so a formatting change on "
            f"either side moves this silently. If the change is intentional, "
            f"update expected_coverage here AND every reported n for the "
            f"FEP+ comparison.")

    return ("69 records, 42 compounds, 27 duplicate poses; "
            "FEP+ coverage 16/23/42, 8 flip aliases value-checked")


def test_step_metrics_guard():
    """Re-running the study must not be able to delete its own best result."""
    import step_metrics

    committed = pd.read_csv(ROOT / "results" / "summary.csv")
    reduced = committed[committed.steps.isin([200, 15])]
    assert len(reduced) < len(committed), (
        "this test assumes summary.csv holds arms beyond 200 and 15; it now "
        "holds only those, so the guard can no longer be exercised this way")

    try:
        step_metrics.guard_overwrite(
            ROOT / "results" / "summary.csv", reduced, force=False)
    except SystemExit as exc:
        message = str(exc)
        assert "would be LOST" in message, (
            f"the guard fired but its message does not name the lost arms: "
            f"{message!r}")
    else:
        raise AssertionError(
            "guard_overwrite accepted a table missing "
            f"{len(committed) - len(reduced)} arms. Re-running "
            "analysis/step_metrics.py would silently discard them and rewrite "
            "the headline figure from what is left.")

    step_metrics.guard_overwrite(
        ROOT / "results" / "summary.csv", reduced, force=True)

    return f"guard rejects a {len(reduced)}-arm table where 18 are committed"


REPRODUCIBLE = [
    ("analysis/export_per_ligand.py", ["results/per_ligand.csv"]),
    ("analysis/matrix.py", ["results/matrix.csv"]),
    ("figures/steps_vs_quality.py", ["results/steps_vs_quality_all.csv"]),
    ("analysis/compare_scorers.py", ["results/rankers.csv"]),
    ("figures/throughput.py", ["results/throughput.csv"]),
    ("analysis/step_metrics.py", ["results/summary.csv"]),
]


def test_committed_outputs():
    """Regenerate each committed table and assert git sees no change."""
    checked, skipped = [], []
    for script, outputs in REPRODUCIBLE:
        dirty = [o for o in outputs if subprocess.run(
            ["git", "status", "--porcelain", "--", o],
            cwd=ROOT, capture_output=True, text=True).stdout.strip()]
        if dirty:
            skipped.append(f"{script} (uncommitted: {', '.join(dirty)})")
            continue

        proc = subprocess.run([sys.executable, script], cwd=ROOT,
                              capture_output=True, text=True)
        assert proc.returncode == 0, (
            f"{script} exited {proc.returncode}\n{proc.stderr[-2000:]}")

        for out in outputs:
            diff = subprocess.run(["git", "diff", "--quiet", "--", out],
                                  cwd=ROOT)
            if diff.returncode != 0:
                subprocess.run(["git", "checkout", "--", out], cwd=ROOT)
                raise AssertionError(
                    f"{script} no longer reproduces {out}. The committed file "
                    f"and the regenerated one differ, so at least one number "
                    f"in the README cannot be traced to the code. (The file "
                    f"has been restored.)")
            checked.append(out)

    if skipped:
        print("      SKIPPED, working tree not clean: " + "; ".join(skipped))
    if not checked:
        raise AssertionError(
            "nothing was checked -- every target file was already modified, "
            "so this test proved nothing. Commit or revert them and re-run.")
    return f"{len(checked)} committed table(s) reproduce byte-identically"


_SKIP = ("aq_repo/", ".venv", "site-packages", "../", "runs/", "build/lib")

_OURS = ("analysis/", "figures/", "data_prep/", "scorers/", "tests/")

_UPSTREAM = {
    "runner.py", "utils.py", "run.py", "score.py", "boltz2.py",
    "model_helpers.py", "affinity_writer.py", "affinity_prediction_head.py",
    "diffusionv2.py", "main.py", "model.py", "chunk_utils.py", "msa.sh",
    "setup.py", "parse_msa_files.py", "colabfold_msa_server.py",
}


def test_no_dangling_file_references():
    """Every path into THIS repository that its prose names must exist."""
    pattern = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_./-]*\.(?:py|sh)\b")
    missing, checked = [], 0

    for path in sorted(ROOT.rglob("*")):
        if path.suffix not in (".py", ".sh", ".md") or not path.is_file():
            continue
        rel = path.relative_to(ROOT).as_posix()
        if any(skip in rel for skip in _SKIP) or rel == "tests/run_tests.py":
            continue
        for raw in pattern.findall(path.read_text(errors="ignore")):
            if any(skip in raw for skip in _SKIP) or "*" in raw:
                continue
            if "/" in raw:
                if not raw.startswith(_OURS):
                    continue
            elif raw in _UPSTREAM:
                continue
            if (ROOT / raw).exists() or (path.parent / raw).exists():
                checked += 1
                continue
            if "/" not in raw and any(ROOT.rglob(raw)):
                checked += 1
                continue
            missing.append(f"{rel} -> {raw}")

    assert checked > 40, (
        f"only {checked} references were resolved; the pattern is probably not "
        f"matching anything and this test is proving nothing")
    assert not missing, (
        "references to files that do not exist:\n  "
        + "\n  ".join(sorted(set(missing)))
        + "\n(a renamed file whose prose did not follow -- one of these was a "
          "dead launcher, not a typo)")

    return f"{checked} file references into this repo, all resolve"


_TWINS = [
    ("figures/trajectory.py", "figures/schedule_compare.py",
     ["align_residues", "assigned_rmsd", "kabsch", "read_crystal_ca",
      "read_sdf_ligand", "_sigma"]),
]


def test_duplicated_helpers_agree():
    """The copies that are SUPPOSED to be identical still are."""
    import ast as _ast
    checked = 0
    for left, right, names in _TWINS:
        trees = {}
        for rel in (left, right):
            tree = _ast.parse((ROOT / rel).read_text())
            trees[rel] = {n.name: _ast.dump(n)
                          for n in _ast.walk(tree)
                          if isinstance(n, _ast.FunctionDef)}
        for name in names:
            a = trees[left].get(name)
            b = trees[right].get(name)
            assert a is not None, f"{left} no longer defines {name}()"
            assert b is not None, f"{right} no longer defines {name}()"
            assert a == b, (
                f"{name}() has DRIFTED between {left} and {right}. These are "
                f"deliberate verbatim copies -- each file in this repository "
                f"stands alone rather than importing a shared module -- so a "
                f"change to one must be made to both. If the divergence is "
                f"intentional, rename them so the difference is visible, the "
                f"way matrix.py's _per_seed and compare_scorers.py's _mean "
                f"were renamed.")
            checked += 1
    assert checked, "no twins were compared; _TWINS is empty"
    return f"{checked} duplicated helpers, all still identical"


TESTS = [test_sign_convention, test_mcl1_dedup, test_step_metrics_guard,
         test_committed_outputs, test_no_dangling_file_references,
         test_duplicated_helpers_agree]


def main() -> int:
    failures = 0
    for test in TESTS:
        name = test.__name__
        try:
            detail = test()
        except AssertionError as exc:
            failures += 1
            print(f"FAIL  {name}\n      {exc}")
        except Exception as exc:                       # noqa: BLE001
            failures += 1
            print(f"ERROR {name}\n      {type(exc).__name__}: {exc}")
        else:
            print(f"ok    {name}  --  {detail}")
    print(f"\n{len(TESTS) - failures}/{len(TESTS)} passed")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
