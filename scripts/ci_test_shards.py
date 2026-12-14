#!/usr/bin/env python3
"""Deterministic test suite partitioning and verification for CI runners.

Partitions test files recursively across independent parallel runner jobs without
cross-process state corruption or concurrency races.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

DEFAULT_TOTAL_SHARDS = 8
DEFAULT_DURATIONS_PATH = Path(__file__).resolve().with_name("ci_test_durations.json")
DEFAULT_FALLBACK_SECONDS_PER_BYTE = 0.0001
DEFAULT_FALLBACK_MIN_SECONDS = 0.05
MIN_MEASURED_WEIGHT_SECONDS = 0.01
SQLITE_MARKER_EXPR = "not postgres_integration"
_INVENTORY_SENTINEL = "__PYTEST_INVENTORY_JSON__:"


def load_duration_weights(
    durations_path: Path | str | None = None,
) -> tuple[dict[str, float], float, float]:
    """Load measured per-file durations (in seconds) and fallback parameters."""
    explicit = durations_path is not None
    path = Path(durations_path) if explicit else DEFAULT_DURATIONS_PATH
    if not path.exists():
        if explicit:
            raise FileNotFoundError(f"Duration weights file not found: {path}")
        return {}, DEFAULT_FALLBACK_SECONDS_PER_BYTE, DEFAULT_FALLBACK_MIN_SECONDS

    raw = json.loads(path.read_text(encoding="utf-8"))
    raw_durations = raw.get("durations", raw) if isinstance(raw, dict) else {}
    durations = {
        Path(k).as_posix(): float(v)
        for k, v in raw_durations.items()
        if isinstance(v, (int, float))
    }
    fallback_spb = float(raw.get("fallback_seconds_per_byte", DEFAULT_FALLBACK_SECONDS_PER_BYTE))
    fallback_min = float(raw.get("fallback_min_seconds", DEFAULT_FALLBACK_MIN_SECONDS))
    return durations, fallback_spb, fallback_min


def estimate_test_file_duration(
    file_path: str,
    durations: dict[str, float] | None = None,
    *,
    fallback_seconds_per_byte: float = DEFAULT_FALLBACK_SECONDS_PER_BYTE,
    fallback_min_seconds: float = DEFAULT_FALLBACK_MIN_SECONDS,
) -> float:
    """Return estimated runtime weight for a test file in seconds.

    Uses measured duration when available, falling back to a proportional byte-based
    estimate in the same unit (seconds) for newly added or synthetic test files.
    """
    posix_path = Path(file_path).as_posix()
    if durations:
        if posix_path in durations:
            return max(MIN_MEASURED_WEIGHT_SECONDS, float(durations[posix_path]))
        try:
            rel_path = Path(file_path).resolve().relative_to(Path.cwd().resolve()).as_posix()
        except ValueError:
            rel_path = None
        if rel_path and rel_path in durations:
            return max(MIN_MEASURED_WEIGHT_SECONDS, float(durations[rel_path]))

    size_bytes = os.path.getsize(file_path)
    return round(max(fallback_min_seconds, size_bytes * fallback_seconds_per_byte), 3)


def discover_test_files(tests_dir: str = "tests") -> list[str]:
    """Recursively discover all pytest test files in tests_dir and nested directories."""
    base = Path(tests_dir)
    if not base.exists():
        return []

    discovered: list[str] = []
    for p in base.rglob("test_*.py"):
        if not p.is_file():
            continue
        rel = p.relative_to(base) if p.is_absolute() else p
        if any(part.startswith((".", "__pycache__")) for part in rel.parts):
            continue
        discovered.append(p.as_posix())

    return sorted(discovered)


def get_shards(
    total_shards: int = DEFAULT_TOTAL_SHARDS,
    tests_dir: str = "tests",
    durations_path: Path | str | None = None,
) -> list[list[str]]:
    if total_shards <= 0:
        raise ValueError(f"total_shards must be positive, got {total_shards}")

    test_files = discover_test_files(tests_dir)
    if not test_files:
        return [[] for _ in range(total_shards)]

    durations, fallback_spb, fallback_min = load_duration_weights(durations_path)
    weights = {
        f: estimate_test_file_duration(
            f,
            durations,
            fallback_seconds_per_byte=fallback_spb,
            fallback_min_seconds=fallback_min,
        )
        for f in test_files
    }
    sorted_files = sorted(test_files, key=lambda f: (-weights[f], f))

    shards: list[list[str]] = [[] for _ in range(total_shards)]
    shard_weights: list[float] = [0.0] * total_shards

    for f in sorted_files:
        lightest_idx = min(range(total_shards), key=lambda i: (shard_weights[i], i))
        shards[lightest_idx].append(f)
        shard_weights[lightest_idx] += weights[f]

    for shard in shards:
        shard.sort()

    flattened = [f for shard in shards for f in shard]
    if len(flattened) != len(test_files) or set(flattened) != set(test_files):
        raise RuntimeError(
            f"Shard partition invariant failed: {len(flattened)} partitioned vs {len(test_files)} discovered"
        )

    return shards


def _normalize_path_for_comparison(path_str: str) -> str:
    return Path(path_str).resolve().as_posix()


def collect_pytest_inventory(
    tests_dir: str = "tests",
    python_exe: str | None = None,
) -> tuple[bool, str, dict[str, Any]]:
    """Collect pytest items in a single pass, capturing files and postgres_integration markers."""
    collector_script = (
        "import json, sys\n"
        "from pathlib import Path\n"
        "import pytest\n"
        "cwd = Path.cwd().resolve()\n"
        "def norm_file(p):\n"
        "    rp = Path(p).resolve()\n"
        "    try:\n"
        "        return rp.relative_to(cwd).as_posix()\n"
        "    except ValueError:\n"
        "        return rp.as_posix()\n"
        "class InventoryPlugin:\n"
        "    def __init__(self):\n"
        "        self.collected_files = set()\n"
        "        self.sqlite_files = set()\n"
        "        self.pg_refs = set()\n"
        "        self.total_items = 0\n"
        "        self.sqlite_items = 0\n"
        "        self.postgres_items = 0\n"
        "    def pytest_collection_modifyitems(self, items):\n"
        "        for item in items:\n"
        "            fpath = norm_file(item.path)\n"
        "            self.collected_files.add(fpath)\n"
        "            self.total_items += 1\n"
        "            if item.get_closest_marker('postgres_integration') is not None:\n"
        "                self.postgres_items += 1\n"
        "                func_name = getattr(item, 'originalname', None) or item.name.split('[', 1)[0]\n"
        "                self.pg_refs.add(f'{fpath}::{func_name}')\n"
        "            else:\n"
        "                self.sqlite_items += 1\n"
        "                self.sqlite_files.add(fpath)\n"
        "plugin = InventoryPlugin()\n"
        "rc = pytest.main([sys.argv[1], '--collect-only', '-q'], plugins=[plugin])\n"
        "if rc not in (0, 5):\n"
        "    sys.exit(int(rc))\n"
        "payload = {\n"
        "    'collected_files': sorted(plugin.collected_files),\n"
        "    'sqlite_files': sorted(plugin.sqlite_files),\n"
        "    'postgres_test_refs': sorted(plugin.pg_refs),\n"
        "    'total_items': plugin.total_items,\n"
        "    'sqlite_items': plugin.sqlite_items,\n"
        "    'postgres_items': plugin.postgres_items,\n"
        "}\n"
        f"print({_INVENTORY_SENTINEL!r} + json.dumps(payload))\n"
    )
    cmd = [python_exe or sys.executable, "-c", collector_script, tests_dir]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        details = proc.stderr.strip() or proc.stdout.strip()
        return False, f"pytest collection failed with returncode {proc.returncode}:\n{details}", {}

    for line in reversed(proc.stdout.splitlines()):
        if line.startswith(_INVENTORY_SENTINEL):
            payload = json.loads(line[len(_INVENTORY_SENTINEL) :])
            return True, "", payload

    return False, f"pytest inventory payload missing from output:\n{proc.stdout}\n{proc.stderr}", {}


def verify_collection_coverage(
    shards: list[list[str]],
    tests_dir: str = "tests",
    python_exe: str | None = None,
    inventory: dict[str, Any] | None = None,
) -> tuple[bool, str]:
    """Verify that every test file collected by pytest is partitioned into the shards.

    Fails if pytest collection discovers any test files not accounted for in shards.
    """
    if inventory is None:
        ok, err, inventory = collect_pytest_inventory(tests_dir=tests_dir, python_exe=python_exe)
        if not ok:
            return False, err

    collected_by_norm = {
        _normalize_path_for_comparison(f): f for f in inventory.get("collected_files", [])
    }
    sharded_norm = {_normalize_path_for_comparison(f) for shard in shards for f in shard}

    uncovered_norm = set(collected_by_norm) - sharded_norm
    if uncovered_norm:
        uncovered_display = sorted(collected_by_norm[k] for k in uncovered_norm)
        return (
            False,
            f"Pytest collection discrepancy! Test files collected by pytest but missing in shards: {uncovered_display}",
        )

    return True, f"All {len(collected_by_norm)} test files from pytest collection are partitioned across shards."


def audit_postgres_tests(tests_dir: str = "tests") -> tuple[bool, str, list[str]]:
    """Verify that all tests interacting with real PostgreSQL are decorated with @pytest.mark.postgres_integration.

    Any test referencing real PostgreSQL or POSTGRES_TEST_DATABASE_URL without the marker
    causes a verification failure.
    """
    base = Path(tests_dir)
    if not base.exists():
        return True, "Tests directory does not exist", []

    registered_tests: list[str] = []
    unregistered_tests: list[str] = []

    for test_file in sorted(base.rglob("test_*.py")):
        if not test_file.is_file() or test_file.name == "test_ci_optimization.py":
            continue
        try:
            content = test_file.read_text(encoding="utf-8")
        except Exception:
            continue

        # Fast path: skip AST parsing when no PostgreSQL marker or keyword is present in file text.
        if (
            "postgres_integration" not in content
            and "POSTGRES_TEST_DATABASE_URL" not in content
            and "real_postgresql" not in content.lower()
        ):
            continue

        try:
            tree = ast.parse(content, filename=str(test_file))
        except Exception:
            continue

        lines = content.splitlines()

        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if not node.name.startswith("test_"):
                    continue

                has_marker = any(
                    (isinstance(dec, ast.Attribute) and dec.attr == "postgres_integration")
                    or (isinstance(dec, ast.Call) and isinstance(dec.func, ast.Attribute) and dec.func.attr == "postgres_integration")
                    for dec in node.decorator_list
                )

                start_line = max(0, (node.lineno or 1) - 1)
                end_line = node.end_lineno or node.lineno or len(lines)
                node_code = "\n".join(lines[start_line:end_line])
                is_pg_test = (
                    "real_postgresql" in node.name.lower()
                    or "POSTGRES_TEST_DATABASE_URL" in node_code
                    or "real_postgresql" in node_code
                )

                test_ref = f"{test_file.as_posix()}::{node.name}"
                if has_marker:
                    registered_tests.append(test_ref)
                elif is_pg_test:
                    unregistered_tests.append(test_ref)

    if unregistered_tests:
        return (
            False,
            f"Unregistered PostgreSQL tests detected ({len(unregistered_tests)}): {unregistered_tests}. "
            f"All tests targeting real PostgreSQL must be decorated with @pytest.mark.postgres_integration.",
            registered_tests,
        )

    if len(registered_tests) < 9:
        return (
            False,
            f"Expected at least 9 registered PostgreSQL tests, found {len(registered_tests)}",
            registered_tests,
        )

    return (
        True,
        f"All {len(registered_tests)} PostgreSQL tests are properly registered with @pytest.mark.postgres_integration.",
        registered_tests,
    )


def verify_sqlite_postgres_partition(
    shards: list[list[str]],
    tests_dir: str = "tests",
    python_exe: str | None = None,
    inventory: dict[str, Any] | None = None,
) -> tuple[bool, str]:
    """Prove that excluding postgres_integration from SQLite shards leaves zero uncovered tests.

    Verifies:
      1. SQLite items (not postgres_integration) + PostgreSQL items (postgres_integration) == total collected items.
      2. The live pytest -m postgres_integration set matches audit_postgres_tests() 1:1.
      3. Every non-empty shard still contains runnable non-PostgreSQL tests (prevents pytest exit code 5).
    """
    if inventory is None:
        ok, err, inventory = collect_pytest_inventory(tests_dir=tests_dir, python_exe=python_exe)
        if not ok:
            return False, err

    audit_ok, audit_msg, registered_pg = audit_postgres_tests(tests_dir=tests_dir)
    if not audit_ok:
        return False, audit_msg

    total_items = int(inventory.get("total_items", 0))
    sqlite_items = int(inventory.get("sqlite_items", 0))
    postgres_items = int(inventory.get("postgres_items", 0))
    if sqlite_items + postgres_items != total_items:
        return (
            False,
            f"SQLite/PostgreSQL partition mismatch: {sqlite_items} + {postgres_items} != {total_items}",
        )

    collected_pg_refs = set(inventory.get("postgres_test_refs", []))
    registered_pg_set = set(registered_pg)
    if collected_pg_refs != registered_pg_set:
        only_collected = sorted(collected_pg_refs - registered_pg_set)
        only_registered = sorted(registered_pg_set - collected_pg_refs)
        return (
            False,
            f"PostgreSQL marker inventory mismatch! Only in pytest collection: {only_collected}; "
            f"only in AST audit: {only_registered}",
        )

    sqlite_files_norm = {_normalize_path_for_comparison(f) for f in inventory.get("sqlite_files", [])}
    empty_sqlite_shards = [
        idx
        for idx, shard in enumerate(shards, start=1)
        if shard and not any(_normalize_path_for_comparison(f) in sqlite_files_norm for f in shard)
    ]
    if empty_sqlite_shards:
        return (
            False,
            f"SQLite shard(s) {empty_sqlite_shards} have no non-PostgreSQL tests and would fail with exit code 5.",
        )

    return (
        True,
        f"Exact SQLite/PostgreSQL partition verified: {sqlite_items} SQLite + {postgres_items} PostgreSQL "
        f"= {total_items} total collected tests (100% coverage, 0 dropped).",
    )


def _has_marker_arg(pytest_args: list[str] | None) -> bool:
    for arg in pytest_args or []:
        if arg == "-m" or arg.startswith("-m"):
            return True
    return False


def build_shard_pytest_cmd(
    selected_shard: list[str],
    pytest_args: list[str] | None = None,
    *,
    exclude_postgres: bool = True,
    python_exe: str | None = None,
) -> list[str]:
    cmd = [python_exe or sys.executable, "-m", "pytest", "-q", "-rs"]
    if exclude_postgres and not _has_marker_arg(pytest_args):
        cmd.extend(["-m", SQLITE_MARKER_EXPR])
    cmd.extend(selected_shard)
    if pytest_args:
        cmd.extend(pytest_args)
    return cmd


def main() -> int:
    parser = argparse.ArgumentParser(description="Deterministic duration-weighted test sharding for CI")
    parser.add_argument(
        "--total-shards",
        type=int,
        default=DEFAULT_TOTAL_SHARDS,
        help=f"Total number of parallel shards (default: {DEFAULT_TOTAL_SHARDS})",
    )
    parser.add_argument("--shard", type=int, default=None, help="1-indexed shard number to run or print")
    parser.add_argument("--print-files", action="store_true", help="Print space-separated files for the selected shard")
    parser.add_argument("--run", action="store_true", help="Execute pytest for the selected shard")
    parser.add_argument(
        "--include-postgres",
        action="store_true",
        help="Do not add '-m not postgres_integration' when executing a shard with --run",
    )
    parser.add_argument("--verify", action="store_true", help="Verify partitioning invariants, collection coverage, and PG partition")
    parser.add_argument("--verify-collection", action="store_true", help="Verify pytest collection coverage across shards")
    parser.add_argument("--audit-postgres", action="store_true", help="Audit PostgreSQL test registration")
    parser.add_argument("pytest_args", nargs="*", help="Extra arguments passed to pytest when using --run")

    args = parser.parse_args()

    durations, fallback_spb, fallback_min = load_duration_weights()
    shards = get_shards(total_shards=args.total_shards)

    if args.verify or args.verify_collection or args.audit_postgres:
        print(f"Partitioned {sum(len(s) for s in shards)} test files across {args.total_shards} shards:")
        shard_weights = [
            sum(
                estimate_test_file_duration(
                    f,
                    durations,
                    fallback_seconds_per_byte=fallback_spb,
                    fallback_min_seconds=fallback_min,
                )
                for f in shard
            )
            for shard in shards
        ]
        avg_weight = (sum(shard_weights) / len(shard_weights)) if shard_weights else 0.0
        for idx, (shard, weight_sec) in enumerate(zip(shards, shard_weights), start=1):
            dev_pct = ((weight_sec - avg_weight) / avg_weight * 100.0) if avg_weight > 0 else 0.0
            print(f"  Shard {idx}/{args.total_shards}: {len(shard)} files (~{weight_sec:.2f}s, {dev_pct:+.1f}%)")

        inventory: dict[str, Any] | None = None
        if args.verify or args.verify_collection:
            print("\nCollecting pytest inventory and verifying shard coverage...")
            ok_inv, err_inv, inventory = collect_pytest_inventory()
            if not ok_inv:
                print(f"✗ {err_inv}", file=sys.stderr)
                return 1
            ok, msg = verify_collection_coverage(shards, inventory=inventory)
            if not ok:
                print(f"✗ {msg}", file=sys.stderr)
                return 1
            print(f"✓ {msg}")

        if args.verify or args.audit_postgres:
            print("\nAuditing PostgreSQL test registration...")
            ok, msg, _ = audit_postgres_tests()
            if not ok:
                print(f"✗ {msg}", file=sys.stderr)
                return 1
            print(f"✓ {msg}")

        if args.verify:
            print("\nVerifying SQLite/PostgreSQL complete test partition...")
            ok, msg = verify_sqlite_postgres_partition(shards, inventory=inventory)
            if not ok:
                print(f"✗ {msg}", file=sys.stderr)
                return 1
            print(f"✓ {msg}")

        return 0

    if args.shard is None:
        parser.error("--shard is required unless using --verify/--verify-collection/--audit-postgres")

    if not (1 <= args.shard <= args.total_shards):
        parser.error(f"--shard must be between 1 and {args.total_shards}, got {args.shard}")

    selected_shard = shards[args.shard - 1]

    if args.print_files:
        print(" ".join(selected_shard))
        return 0

    if args.run:
        exclude_pg = not args.include_postgres
        cmd = build_shard_pytest_cmd(selected_shard, args.pytest_args, exclude_postgres=exclude_pg)
        marker_note = f", marker={SQLITE_MARKER_EXPR!r}" if exclude_pg and not _has_marker_arg(args.pytest_args) else ""
        print(f"Running CI test shard {args.shard}/{args.total_shards} ({len(selected_shard)} files{marker_note})...")
        res = subprocess.run(cmd)
        return res.returncode

    # Default to printing files
    print(" ".join(selected_shard))
    return 0


if __name__ == "__main__":
    sys.exit(main())
