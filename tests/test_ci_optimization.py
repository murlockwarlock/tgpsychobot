from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.ci_gate import evaluate_ci_gate
from scripts.ci_test_shards import (
    DEFAULT_TOTAL_SHARDS,
    SQLITE_MARKER_EXPR,
    audit_postgres_tests,
    build_shard_pytest_cmd,
    discover_test_files,
    estimate_test_file_duration,
    get_shards,
    load_duration_weights,
    verify_collection_coverage,
    verify_sqlite_postgres_partition,
)
from scripts.run_fast_ci import (
    discover_ui_journey_nodes,
    resolve_targeted_tests,
)
from tests.test_event_admin_max import _max_event_callback_contract
from tests.test_event_admin_telegram import _event_callback_contract


def test_ci_shards_invariants_and_coverage():
    all_files = discover_test_files("tests")
    assert len(all_files) >= 135

    durations, fallback_spb, fallback_min = load_duration_weights()
    assert len(durations) >= 135

    for total_shards in (DEFAULT_TOTAL_SHARDS, 3):
        shards = get_shards(total_shards=total_shards, tests_dir="tests")
        assert len(shards) == total_shards

        flattened = [f for shard in shards for f in shard]
        # Invariant: exactly the same set of files, no duplicates, no missing
        assert len(flattened) == len(all_files)
        assert set(flattened) == set(all_files)

        # Invariant: balanced estimated durations (within 5% of average across shards)
        weights = [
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
        avg_weight = sum(weights) / total_shards
        for w in weights:
            diff_pct = abs(w - avg_weight) / avg_weight
            assert diff_pct < 0.05, f"Shard weight {w:.2f}s deviates by {diff_pct:.2%} from avg {avg_weight:.2f}s"


def test_ci_shards_duration_weights_and_seconds_fallback(tmp_path: Path):
    suite_dir = tmp_path / "suite"
    suite_dir.mkdir()

    # Small files on disk with large measured durations vs large file with tiny measured duration
    slow_a = suite_dir / "test_slow_a.py"
    slow_b = suite_dir / "test_slow_b.py"
    fast_big = suite_dir / "test_fast_big.py"
    new_small = suite_dir / "test_new_small.py"
    new_large = suite_dir / "test_new_large.py"

    slow_a.write_text("def test_a(): pass\n", encoding="utf-8")
    slow_b.write_text("def test_b(): pass\n", encoding="utf-8")
    fast_big.write_text("def test_big(): pass\n" + "# padding\n" * 1000, encoding="utf-8")
    new_small.write_text("def test_ns(): pass\n", encoding="utf-8")
    new_large.write_text("def test_nl(): pass\n" + "# padding\n" * 2000, encoding="utf-8")

    manifest_path = tmp_path / "durations.json"
    manifest_path.write_text(
        json.dumps(
            {
                "unit": "seconds",
                "fallback_seconds_per_byte": 0.0001,
                "fallback_min_seconds": 0.05,
                "durations": {
                    slow_a.as_posix(): 40.0,
                    slow_b.as_posix(): 38.0,
                    fast_big.as_posix(): 0.1,
                },
            }
        ),
        encoding="utf-8",
    )

    durations, spb, fmin = load_duration_weights(manifest_path)
    assert estimate_test_file_duration(slow_a.as_posix(), durations, fallback_seconds_per_byte=spb, fallback_min_seconds=fmin) == 40.0
    assert estimate_test_file_duration(fast_big.as_posix(), durations, fallback_seconds_per_byte=spb, fallback_min_seconds=fmin) == 0.1

    # Unmeasured files use proportional seconds fallback in the same unit
    w_small = estimate_test_file_duration(new_small.as_posix(), durations, fallback_seconds_per_byte=spb, fallback_min_seconds=fmin)
    w_large = estimate_test_file_duration(new_large.as_posix(), durations, fallback_seconds_per_byte=spb, fallback_min_seconds=fmin)
    assert w_small == 0.05
    assert w_large > w_small

    # With 2 shards, slow_a (40s) and slow_b (38s) must be separated despite tiny byte size
    shards = get_shards(total_shards=2, tests_dir=str(suite_dir), durations_path=manifest_path)
    assert (slow_a.as_posix() in shards[0]) != (slow_b.as_posix() in shards[0])
    assert set(f for s in shards for f in s) == {
        slow_a.as_posix(),
        slow_b.as_posix(),
        fast_big.as_posix(),
        new_small.as_posix(),
        new_large.as_posix(),
    }


def test_ci_shards_custom_count():
    all_files = discover_test_files("tests")
    shards_4 = get_shards(total_shards=4, tests_dir="tests")
    assert len(shards_4) == 4
    flattened_4 = [f for shard in shards_4 for f in shard]
    assert set(flattened_4) == set(all_files)


def test_ci_shards_edge_cases_and_nested_directories(tmp_path: Path):
    # 1. 0 files
    empty_dir = tmp_path / "empty_tests"
    empty_dir.mkdir()
    empty_shards = get_shards(total_shards=3, tests_dir=str(empty_dir))
    assert empty_shards == [[], [], []]

    # 2. 1 file
    one_dir = tmp_path / "one_test"
    one_dir.mkdir()
    f1 = one_dir / "test_single.py"
    f1.write_text("def test_one(): pass\n")
    one_shards = get_shards(total_shards=3, tests_dir=str(one_dir))
    assert len(one_shards) == 3
    flat_one = [f for s in one_shards for f in s]
    assert len(flat_one) == 1
    assert flat_one[0] == f1.as_posix()

    # 3. Multiple nested directories
    nested_dir = tmp_path / "nested_tests"
    nested_dir.mkdir()
    sub1 = nested_dir / "sub1"
    sub2 = nested_dir / "sub1" / "sub2"
    sub1.mkdir(parents=True)
    sub2.mkdir(parents=True)

    f_root = nested_dir / "test_root.py"
    f_sub1 = sub1 / "test_sub1.py"
    f_sub2 = sub2 / "test_sub2.py"
    f_root.write_text("def test_r(): pass\n")
    f_sub1.write_text("def test_s1(): pass\n")
    f_sub2.write_text("def test_s2(): pass\n")

    discovered = discover_test_files(str(nested_dir))
    assert len(discovered) == 3
    assert f_root.as_posix() in discovered
    assert f_sub1.as_posix() in discovered
    assert f_sub2.as_posix() in discovered

    nested_shards = get_shards(total_shards=2, tests_dir=str(nested_dir))
    assert len(nested_shards) == 2
    flat_nested = [f for s in nested_shards for f in s]
    assert len(flat_nested) == 3
    assert set(flat_nested) == {f_root.as_posix(), f_sub1.as_posix(), f_sub2.as_posix()}


def test_verify_collection_coverage_discrepancy_protection(tmp_path: Path):
    """Verify real pytest --collect-only coverage and discrepancy detection without duplicating full-repo collection."""
    suite_dir = tmp_path / "collection_suite"
    nested = suite_dir / "nested"
    nested.mkdir(parents=True)

    f1 = suite_dir / "test_alpha.py"
    f2 = suite_dir / "test_beta.py"
    f3 = nested / "test_gamma.py"
    f1.write_text("def test_a(): assert True\n", encoding="utf-8")
    f2.write_text("def test_b(): assert True\n", encoding="utf-8")
    f3.write_text("def test_c(): assert True\n", encoding="utf-8")

    shards = get_shards(total_shards=3, tests_dir=str(suite_dir))
    ok, msg = verify_collection_coverage(shards, tests_dir=str(suite_dir))
    assert ok is True, msg
    assert "All 3 test files from pytest collection are partitioned" in msg

    # Simulate discrepancy: omit one shard
    incomplete_shards = [shards[0], shards[1], []]
    ok_bad, msg_bad = verify_collection_coverage(incomplete_shards, tests_dir=str(suite_dir))
    assert ok_bad is False
    assert "Pytest collection discrepancy!" in msg_bad
    assert "missing in shards" in msg_bad


def test_sqlite_shard_command_excludes_postgres_and_partition_verification(tmp_path: Path):
    cmd_default = build_shard_pytest_cmd(["tests/test_a.py"], python_exe="/usr/bin/python3")
    assert cmd_default == [
        "/usr/bin/python3",
        "-m",
        "pytest",
        "-q",
        "-rs",
        "-m",
        SQLITE_MARKER_EXPR,
        "tests/test_a.py",
    ]

    cmd_include = build_shard_pytest_cmd(["tests/test_a.py"], exclude_postgres=False, python_exe="/usr/bin/python3")
    assert cmd_include == ["/usr/bin/python3", "-m", "pytest", "-q", "-rs", "tests/test_a.py"]
    assert SQLITE_MARKER_EXPR not in cmd_include

    cmd_custom_marker = build_shard_pytest_cmd(
        ["tests/test_a.py"],
        pytest_args=["-m", "ui_journey"],
        exclude_postgres=True,
        python_exe="/usr/bin/python3",
    )
    assert cmd_custom_marker[3:].count("-m") == 1
    assert "ui_journey" in cmd_custom_marker
    assert SQLITE_MARKER_EXPR not in cmd_custom_marker

    # Verify fail-closed partition proof against a synthetic suite with 9 PG tests + SQLite tests
    suite_dir = tmp_path / "partition_suite"
    suite_dir.mkdir()
    sqlite_file = suite_dir / "test_sqlite_only.py"
    pg_file = suite_dir / "test_pg_only.py"
    sqlite_file.write_text("def test_sq_1(): assert True\ndef test_sq_2(): assert True\n", encoding="utf-8")
    pg_funcs = "\n\n".join(
        f"@pytest.mark.postgres_integration\ndef test_real_postgresql_case_{i}():\n    assert True\n"
        for i in range(9)
    )
    pg_file.write_text("import pytest\n\n" + pg_funcs, encoding="utf-8")

    # Shard 1 has both files (has runnable SQLite tests), Shard 2 is empty -> valid partition
    ok, msg = verify_sqlite_postgres_partition(
        [[sqlite_file.as_posix(), pg_file.as_posix()], []],
        tests_dir=str(suite_dir),
    )
    assert ok is True, msg
    assert "2 SQLite + 9 PostgreSQL = 11 total collected tests" in msg

    # Putting pg_file alone in its own non-empty shard must fail closed (would hit pytest exit code 5)
    ok_empty_shard, msg_empty_shard = verify_sqlite_postgres_partition(
        [[sqlite_file.as_posix()], [pg_file.as_posix()]],
        tests_dir=str(suite_dir),
    )
    assert ok_empty_shard is False
    assert "no non-PostgreSQL tests" in msg_empty_shard

    # Simulated inventory mismatch between collected PG markers and AST audit must fail closed
    ok_mismatch, msg_mismatch = verify_sqlite_postgres_partition(
        [[sqlite_file.as_posix(), pg_file.as_posix()]],
        tests_dir=str(suite_dir),
        inventory={
            "collected_files": [sqlite_file.as_posix(), pg_file.as_posix()],
            "sqlite_files": [sqlite_file.as_posix()],
            "postgres_test_refs": [f"{pg_file.as_posix()}::test_real_postgresql_case_0"],
            "total_items": 3,
            "sqlite_items": 2,
            "postgres_items": 1,
        },
    )
    assert ok_mismatch is False
    assert "PostgreSQL marker inventory mismatch!" in msg_mismatch


def test_dynamic_ui_journey_discovery():
    discovered = discover_ui_journey_nodes("tests")
    assert len(discovered) >= 11

    # Mandatory Telegram Dispatcher journeys & button contracts
    assert "tests/test_event_admin_telegram.py::test_telegram_event_visible_button_contract_covers_changed_screens" in discovered
    assert "tests/test_event_admin_telegram.py::test_telegram_visible_event_buttons_dispatch_through_router_contract" in discovered
    assert "tests/test_event_admin_telegram.py::test_telegram_visible_event_buttons_execute_real_dispatcher_journeys" in discovered
    assert "tests/test_event_admin_telegram.py::test_telegram_real_paginated_format_save_cancel_journey_preserves_page_filter" in discovered
    assert "tests/test_event_admin_telegram.py::test_telegram_pagination_page_2_edit_menu_back_roundtrip_journey" in discovered
    assert "tests/test_event_admin_telegram.py::test_telegram_premium_emoji_paginated_journey_a_to_ya_to_a" in discovered

    # Mandatory MAX Application journeys & button contracts
    assert "tests/test_event_admin_max.py::test_max_event_visible_button_contract_covers_changed_screens" in discovered
    assert "tests/test_event_admin_max.py::test_max_visible_event_buttons_dispatch_through_application_contract" in discovered
    assert "tests/test_event_admin_max.py::test_max_visible_event_buttons_execute_real_application_journeys" in discovered
    assert "tests/test_event_admin_max.py::test_max_real_handle_update_paginated_format_save_cancel_journey" in discovered
    assert "tests/test_event_admin_max.py::test_max_premium_emoji_paginated_journey_a_to_ya_to_a" in discovered


def test_dynamic_ui_journey_custom_registration(tmp_path: Path):
    custom_dir = tmp_path / "custom_ui"
    custom_dir.mkdir()
    custom_file = custom_dir / "test_custom_admin_flow.py"
    custom_file.write_text(
        "import pytest\n\n"
        "@pytest.mark.ui_journey\n"
        "async def test_new_admin_flow_journey():\n"
        "    pass\n"
    )

    discovered = discover_ui_journey_nodes(str(custom_dir))
    assert len(discovered) == 1
    assert discovered[0] == f"{custom_file.as_posix()}::test_new_admin_flow_journey"


def test_uncontracted_visible_button_raises_error():
    # Telegram uncontracted button
    with pytest.raises(AssertionError, match="Uncontracted event callback: admin_ev_fake_uncontracted_button"):
        _event_callback_contract("admin_ev_fake_uncontracted_button")

    # MAX uncontracted button
    with pytest.raises(AssertionError, match="Uncontracted event payload: admin_ev_fake_uncontracted_button"):
        _max_event_callback_contract("admin_ev_fake_uncontracted_button")


def test_audit_postgres_tests_registration():
    ok, msg, registered = audit_postgres_tests("tests")
    assert ok is True, msg
    assert len(registered) >= 9
    assert "tests/test_event_chains_db.py::test_real_postgresql_init_and_schema_verification" in registered
    assert "tests/test_event_chains_worker.py::test_real_postgresql_pre_send_lock_hierarchy_and_cas" in registered
    assert "tests/test_event_chains_service.py::test_real_postgresql_rejoin_vs_reschedule_deadlock_free" in registered


def test_audit_postgres_tests_detects_unregistered(tmp_path: Path):
    pg_dir = tmp_path / "unregistered_pg"
    pg_dir.mkdir()
    f = pg_dir / "test_pg_unregistered.py"
    f.write_text(
        "import os\n\n"
        "async def test_real_postgresql_unregistered_flow():\n"
        "    url = os.environ.get('POSTGRES_TEST_DATABASE_URL')\n"
        "    assert url is not None\n"
    )

    ok, msg, _ = audit_postgres_tests(str(pg_dir))
    assert ok is False
    assert "Unregistered PostgreSQL tests detected" in msg
    assert "test_real_postgresql_unregistered_flow" in msg


def test_resolve_targeted_tests_ui_journeys_and_boundaries():
    tg_journey_node = "tests/test_event_admin_telegram.py::test_telegram_visible_event_buttons_execute_real_dispatcher_journeys"
    max_journey_node = "tests/test_event_admin_max.py::test_max_visible_event_buttons_execute_real_application_journeys"

    # 1. Non-UI / CI files change only (e.g. .github/workflows/ci.yml or docs)
    ci_tests = resolve_targeted_tests([".github/workflows/ci.yml", "scripts/ci_gate.py"])
    assert "tests/test_max_api_contract.py" in ci_tests
    assert "tests/test_event_content_validator.py" in ci_tests
    assert tg_journey_node in ci_tests
    assert max_journey_node in ci_tests
    # Do NOT include whole heavy UI test files if not changed
    assert "tests/test_event_admin_telegram.py" not in ci_tests
    assert "tests/test_event_admin_max.py" not in ci_tests

    # 2. Empty diff
    empty_diff_tests = resolve_targeted_tests([])
    assert "tests/test_max_api_contract.py" in empty_diff_tests
    assert "tests/test_event_content_validator.py" in empty_diff_tests
    assert tg_journey_node in empty_diff_tests
    assert max_journey_node in empty_diff_tests

    # 3. Telegram admin UI change
    tg_tests = resolve_targeted_tests(["event_admin_telegram.py"])
    assert "tests/test_event_admin_telegram.py" in tg_tests
    assert "tests/test_event_content_validator.py" in tg_tests
    assert "tests/test_max_api_contract.py" in tg_tests
    # Whole file is present -> do not duplicate specific node IDs for Telegram
    assert tg_journey_node not in tg_tests
    # But MAX journey nodes must be present since whole MAX file was not changed
    assert max_journey_node in tg_tests

    # 4. MAX admin UI change
    max_tests = resolve_targeted_tests(["max_messenger_bot/services/admin_events.py"])
    assert "tests/test_event_admin_max.py" in max_tests
    assert "tests/test_max_api_contract.py" in max_tests
    # Whole file is present -> do not duplicate specific node IDs for MAX
    assert max_journey_node not in max_tests
    # But Telegram journey nodes must be present
    assert tg_journey_node in max_tests

    # 5. Core event admin service change
    svc_tests = resolve_targeted_tests(["event_admin_service.py"])
    assert "tests/test_event_admin_telegram.py" in svc_tests
    assert "tests/test_event_admin_max.py" in svc_tests
    assert tg_journey_node not in svc_tests
    assert max_journey_node not in svc_tests


def test_evaluate_ci_gate_matrix_including_skipped_postgres():
    # Full CI: valid success (verify-shards, sqlite, postgres all success)
    ok, msg = evaluate_ci_gate("skipped", "success", "success", "success")
    assert ok is True
    assert "Full CI completed successfully" in msg

    # Full CI: skipped verify-shards (MUST FAIL)
    ok, msg = evaluate_ci_gate("skipped", "success", "success", "skipped")
    assert ok is False
    assert "verify-shards=success" in msg
    assert "skipped is not allowed" in msg

    # Full CI: failed or cancelled verify-shards (MUST FAIL)
    ok, msg = evaluate_ci_gate("skipped", "success", "success", "failure")
    assert ok is False
    assert "verify-shards=success" in msg

    ok, msg = evaluate_ci_gate("skipped", "success", "success", "cancelled")
    assert ok is False
    assert "verify-shards=success" in msg

    # Full CI: skipped postgres (MUST FAIL)
    ok, msg = evaluate_ci_gate("skipped", "success", "skipped", "success")
    assert ok is False
    assert "postgres-event-chains=success" in msg
    assert "skipped is not allowed" in msg

    # Full CI: failed postgres
    ok, msg = evaluate_ci_gate("skipped", "success", "failure", "success")
    assert ok is False
    assert "postgres-event-chains=success" in msg

    # Full CI: skipped sqlite
    ok, msg = evaluate_ci_gate("skipped", "skipped", "success", "success")
    assert ok is False
    assert "sqlite=success" in msg

    # Full CI: failed sqlite
    ok, msg = evaluate_ci_gate("skipped", "failure", "success", "success")
    assert ok is False
    assert "sqlite=success" in msg

    # Full CI: cancelled sqlite
    ok, msg = evaluate_ci_gate("skipped", "cancelled", "success", "success")
    assert ok is False

    # Fast CI: valid success
    ok, msg = evaluate_ci_gate("success", "skipped", "skipped", "skipped")
    assert ok is True
    assert "Fast CI completed successfully" in msg

    # Fast CI: failure
    ok, msg = evaluate_ci_gate("failure", "skipped", "skipped", "skipped")
    assert ok is False
    assert "Fast CI failed" in msg

    # Fast CI: cancelled
    ok, msg = evaluate_ci_gate("cancelled", "skipped", "skipped", "skipped")
    assert ok is False

    # Fast CI: unexpected verify-shards, postgres, or sqlite state
    ok, msg = evaluate_ci_gate("success", "failure", "skipped", "skipped")
    assert ok is False

    ok, msg = evaluate_ci_gate("success", "skipped", "failure", "skipped")
    assert ok is False

    ok, msg = evaluate_ci_gate("success", "skipped", "skipped", "failure")
    assert ok is False

    ok, msg = evaluate_ci_gate("success", "skipped", "skipped", "success")
    assert ok is False

    # All skipped (fail-closed)
    ok, msg = evaluate_ci_gate("skipped", "skipped", "skipped", "skipped")
    assert ok is False

    # Inconsistent / all success (fail-closed)
    ok, msg = evaluate_ci_gate("success", "success", "success", "success")
    assert ok is False
