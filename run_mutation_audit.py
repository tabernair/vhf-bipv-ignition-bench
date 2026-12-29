"""Standalone AST Mutation Audit for the Glass-Glass BIPV Ignition-Delay Model."""

from __future__ import annotations

import ast
from concurrent.futures import ThreadPoolExecutor, as_completed
import copy
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import List, Tuple

BINOP_SWAPS = {
    ast.Add: ast.Sub,
    ast.Sub: ast.Add,
    ast.Mult: ast.Div,
    ast.Div: ast.Mult,
}

CMP_SWAPS = {
    ast.Lt: ast.Gt,
    ast.Gt: ast.Lt,
    ast.LtE: ast.Gt,
    ast.GtE: ast.Lt,
}


def collect_mutants(tree: ast.Module) -> List[Tuple[str, str]]:
    mutants: List[Tuple[str, str]] = []
    body_nodes = [
        node for node in tree.body
        if not (isinstance(node, ast.If) and isinstance(node.test, ast.Compare))
    ]
    target_lines = set()
    for node in body_nodes:
        for child in ast.walk(node):
            if hasattr(child, "lineno"):
                target_lines.add(child.lineno)

    sites: List[Tuple[str, int, int]] = []
    for idx, node in enumerate(ast.walk(tree)):
        if isinstance(node, ast.BinOp) and type(node.op) in BINOP_SWAPS and getattr(node, "lineno", -1) in target_lines:
            sites.append(("binop", idx, node.lineno))
        elif isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in CMP_SWAPS and getattr(node, "lineno", -1) in target_lines:
            sites.append(("cmp", idx, node.lineno))

    for kind, target_idx, lineno in sites:
        m_tree = copy.deepcopy(tree)
        for idx, node in enumerate(ast.walk(m_tree)):
            if idx == target_idx:
                if kind == "binop" and isinstance(node, ast.BinOp):
                    old_name = type(node.op).__name__
                    node.op = BINOP_SWAPS[type(node.op)]()
                    desc = f"L{lineno}:BinOp({old_name}->{type(node.op).__name__})"
                    mutants.append((desc, ast.unparse(m_tree)))
                elif kind == "cmp" and isinstance(node, ast.Compare):
                    old_name = type(node.ops[0]).__name__
                    node.ops[0] = CMP_SWAPS[type(node.ops[0])]()
                    desc = f"L{lineno}:Cmp({old_name}->{type(node.ops[0]).__name__})"
                    mutants.append((desc, ast.unparse(m_tree)))
                break
    return mutants


def _test_one_mutant(desc: str, mutated_code: str, test_path: Path, pytest_bin: str, env: dict) -> Tuple[str, bool]:
    with tempfile.TemporaryDirectory(prefix="ignition_mut_") as tmp:
        tmp_path = Path(tmp)
        shutil.copy2(test_path, tmp_path / "test_vhf_bipv_ignition_model.py")
        (tmp_path / "vhf_bipv_ignition_model.py").write_text(mutated_code, encoding="utf-8")
        try:
            proc = subprocess.run(
                [pytest_bin, "-m", "pytest", "-p", "no:cacheprovider", "-q", "-x", str(tmp_path / "test_vhf_bipv_ignition_model.py")],
                cwd=str(tmp_path),
                env=env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=12,
            )
            return desc, (proc.returncode != 0)
        except subprocess.TimeoutExpired:
            return desc, True


def run_audit(target_dir: Path, min_kill_rate: float = 0.95) -> dict:
    src_path = target_dir / "vhf_bipv_ignition_model.py"
    test_path = target_dir / "test_vhf_bipv_ignition_model.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    mutants = collect_mutants(tree)

    pytest_bin = sys.executable

    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"

    killed = 0
    survived: List[str] = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = [pool.submit(_test_one_mutant, desc, code, test_path, pytest_bin, env) for desc, code in mutants]
        for fut in as_completed(futs):
            desc, is_killed = fut.result()
            if is_killed:
                killed += 1
            else:
                survived.append(desc)

    survived.sort()
    total = len(mutants)
    kill_rate = killed / total if total > 0 else 0.0
    return {
        "total_mutants": total,
        "killed": killed,
        "survived_count": len(survived),
        "survived": survived,
        "kill_rate": kill_rate,
        "min_required": min_kill_rate,
        "passed": kill_rate >= min_kill_rate,
    }


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    report = run_audit(here, min_kill_rate=0.95)
    print(json.dumps(report, indent=2))
    sys.exit(0 if report["passed"] else 1)
