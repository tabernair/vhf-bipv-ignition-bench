"""Automated Verification Gate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
DOCS = [ROOT / "README.md", ROOT / "LICENSE"]


def resolve_manuscript():
    """Return the manuscript path from --manuscript, the bundled default, or None."""
    parser = argparse.ArgumentParser(description="Verification gate.")
    parser.add_argument("--manuscript", type=Path, default=None, help="Optional path to the companion manuscript.")
    args, _ = parser.parse_known_args()
    if args.manuscript is not None:
        return args.manuscript
    default = ROOT / "MANUSCRIPT_DRAFT.md"
    return default if default.exists() else None


MANUSCRIPT = resolve_manuscript()



def check_text_invariants() -> dict:
    findings = {}
    all_ok = True
    docs = list(DOCS) + ([MANUSCRIPT] if MANUSCRIPT is not None else [])
    for doc in docs:
        text = doc.read_text(encoding="utf-8")
        issues = []
        if "\u2014" in text or "\u2013" in text:
            issues.append("em_or_en_dash_detected")
        if re.search(r"\bvhF\b", text):
            issues.append("lowercase_vhF_detected")
        if "Dr Martin Stephen" not in text:
            issues.append("missing_dr_martin_stephen_byline")
        if re.search("\u20ac\s*\d+|\d+\s*\u20ac", text):
            issues.append("public_price_detected")
        findings[doc.name] = {"passed": len(issues) == 0, "issues": issues}
        if issues:
            all_ok = False
    return {"passed": all_ok, "docs": findings}


def check_citation_parity() -> dict:
    if MANUSCRIPT is None:
        return {"passed": True, "skipped": "manuscript not bundled; pass --manuscript to check"}
    text = MANUSCRIPT.read_text(encoding="utf-8")
    body, refs_sec = text.split("## References", 1)
    ref_lines = [ln.strip() for ln in refs_sec.splitlines() if re.match(r"^\d+\.\s+", ln.strip())]
    missing_in_body = []
    missing_doi = []
    for ln in ref_lines:
        if "https://doi.org/10." not in ln:
            missing_doi.append(ln[:60])
        m_surname = re.match(r"^\d+\.\s+([^,]+),", ln)
        m_year = re.search(r"\((\d{4})\)", ln)
        if m_surname and m_year:
            surname = m_surname.group(1).strip()
            year = m_year.group(1)
            if not re.search(rf"{re.escape(surname)}[^\n]{{0,45}}{year}", body):
                missing_in_body.append(f"{surname} ({year})")
    ok = len(ref_lines) == 18 and not missing_in_body and not missing_doi
    return {"passed": ok, "reference_count": len(ref_lines), "missing_in_body": missing_in_body, "missing_doi": missing_doi}


def check_solver_table_parity() -> dict:
    sys.path.insert(0, str(ROOT))
    import vhf_bipv_ignition_model as mod

    suite = mod.run_benchmark_suite()
    ms_text = MANUSCRIPT.read_text(encoding="utf-8") if MANUSCRIPT is not None else None
    missing_values = []
    for combo, cr in (suite["critical_table"].items() if ms_text is not None else []):
        for token in (
            f"{cr['q_cr_kw_m2']:.2f}", f"{cr['t_front_ss_c']:.1f}", f"{cr['t_rear_ss_c']:.1f}",
            f"{cr['q_rear_ss_kw_m2']:.2f}", f"{cr['bi_rear']:.3f}", f"{cr['pi_cool']:.3f}", f"{cr['z_crit_plume_m']:.2f}",
        ):
            if token not in ms_text:
                missing_values.append(f"cr:{combo}:{token}")
    for combo, flux_map in (suite["transient_matrix"].items() if ms_text is not None else []):
        for qk, v in flux_map.items():
            if v["t_ig_s"] is not None:
                tok = f"{v['t_ig_s']:.1f}"
                if tok not in ms_text:
                    missing_values.append(f"tig:{combo}:{qk}:{tok}")
            if v["t_pyr_s"] is not None:
                tok = f"{v['t_pyr_s']:.1f}"
                if tok not in ms_text:
                    missing_values.append(f"tpyr:{combo}:{qk}:{tok}")

    p_proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-q", str(ROOT / "test_vhf_bipv_ignition_model.py")],
        capture_output=True, text=True, env={"PYTHONDONTWRITEBYTECODE": "1", "PATH": "/usr/bin:/bin"},
    )
    pytest_ok = p_proc.returncode == 0
    gci_pct = suite["gci"]["gci_fine_pct"]
    max_err = suite["max_energy_err_j_m2"]
    drift = suite["deterministic_replay_drift_s"]
    ok = bool(pytest_ok and len(missing_values) == 0 and float(gci_pct) <= 1.0 and float(max_err) <= 1.0e-6 and float(drift) == 0.0)
    return {
        "passed": ok, "pytest_passed": bool(pytest_ok), "missing_table_values": missing_values,
        "gci_fine_pct": float(gci_pct), "max_energy_err_j_m2": float(max_err), "deterministic_replay_drift_s": float(drift),
    }


def main() -> int:
    t = check_text_invariants()
    c = check_citation_parity()
    s = check_solver_table_parity()
    overall = t["passed"] and c["passed"] and s["passed"]
    print(json.dumps({"overall_passed": overall, "text_invariants": t, "citation_parity": c, "solver_table_parity": s}, indent=2))
    return 0 if overall else 1


if __name__ == "__main__":
    sys.exit(main())
