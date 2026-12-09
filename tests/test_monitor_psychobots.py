import asyncio

import aiohttp
import pytest
from unittest.mock import patch


import monitor_psychobots as monitor


@pytest.fixture(autouse=True)
def _disable_host_disk_check_by_default(monkeypatch):
    """Prevent unrelated monitor tests from flaking due to host/CI disk fullness."""
    monkeypatch.setattr(monitor, "DISK_CHECK_ENABLED", False)


def test_proxy_request_kwargs_hides_credentials_from_url():
    kwargs = monitor.proxy_request_kwargs(
        "http://user%40name:pass%25word@185.70.185.209:3128"
    )

    assert kwargs["proxy"] == "http://185.70.185.209:3128"
    assert kwargs["proxy_auth"] == aiohttp.BasicAuth("user@name", "pass%word")


def test_proxy_request_kwargs_rejects_unsupported_scheme():
    with pytest.raises(ValueError, match="HTTP or HTTPS"):
        monitor.proxy_request_kwargs("socks5://127.0.0.1:1080")


@pytest.mark.asyncio
async def test_tcp_check_reports_unavailable_port(monkeypatch):
    async def fail_connection(host, port):
        raise ConnectionRefusedError

    monkeypatch.setattr(asyncio, "open_connection", fail_connection)

    issue = await monitor.check_tcp_port("185.70.185.209", 62050, "Marzban Node")

    assert issue == (
        "Marzban Node: 185.70.185.209:62050 is unavailable "
        "(ConnectionRefusedError)"
    )


@pytest.mark.asyncio
async def test_nl_check_covers_all_required_ports(monkeypatch):
    checked_ports = []

    async def record_port(host, port, label):
        checked_ports.append((host, port, label))
        return None

    class Response:
        status = 200

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, traceback):
            return False

    class Session:
        def get(self, url, **kwargs):
            assert url == "https://api.telegram.org"
            assert kwargs["proxy"] == "http://185.70.185.209:3128"
            return Response()

    monkeypatch.setattr(monitor, "check_tcp_port", record_port)
    monkeypatch.setattr(monitor, "NL_CHECK_ENABLED", True)
    monkeypatch.setattr(monitor, "NL_PUBLIC_PORT", 443)
    monkeypatch.setattr(monitor, "NL_XRAY_PORTS", (2053, 2069))
    monkeypatch.setenv("TELEGRAM_PROXY", "http://185.70.185.209:3128")

    issues = await monitor.check_nl_infrastructure(Session())

    assert issues == []
    assert {port for _, port, _ in checked_ports} == {3128, 443, 4430, 62050, 2053, 2069}


@pytest.mark.asyncio
async def test_payment_webhook_check_accepts_expected_bad_request():
    class Response:
        status = 400

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, traceback):
            return False

    class Session:
        def get(self, url, **kwargs):
            assert url == "https://bots.example:8443/bot_legacy_1/webhooks/robokassa/result"
            assert kwargs == {"allow_redirects": False}
            return Response()

    issues = await monitor.check_payment_webhooks(
        {
            "webhook_base_url": "https://bots.example:8443/",
            "webhook_path_prefix": "/bot_legacy_1",
        },
        Session(),
    )

    assert issues == []


@pytest.mark.asyncio
async def test_payment_webhook_check_reports_unavailable_route():
    class Session:
        def get(self, url, **kwargs):
            raise asyncio.TimeoutError

    issues = await monitor.check_payment_webhooks(
        {
            "webhook_base_url": "https://bots.example:8443",
            "webhook_path_prefix": "bot1",
        },
        Session(),
    )

    assert issues == [
        "Payment webhook is unavailable: TimeoutError: "
        "https://bots.example:8443/bot1/webhooks/robokassa/result"
    ]


@pytest.mark.asyncio
async def test_payment_webhook_check_skips_apps_without_public_route():
    issues = await monitor.check_payment_webhooks({}, object())

    assert issues == []


def test_get_candidate_alert_tokens_prioritizes_preferred_pm2_bot(monkeypatch):
    monkeypatch.setenv("PSYCHOBOTS_ALERT_BOT_PM2_NAME", "tg_autobusbusbot_new")
    monkeypatch.delenv("PSYCHOBOTS_ALERT_BOT_TOKEN", raising=False)

    apps = [
        {"name": "tg_someonelikeyouai04_bot_legacy", "token": "token_someone04"},
        {"name": "tg_autobusbusbot_new", "token": "token_autobus"},
        {"name": "tg_veraveda777_bot_legacy", "token": "token_veraveda"},
    ]

    tokens = monitor.get_candidate_alert_tokens(apps)

    assert tokens == ["token_autobus"]


def test_get_candidate_alert_tokens_supports_direct_token_override(monkeypatch):
    monkeypatch.setenv("PSYCHOBOTS_ALERT_BOT_TOKEN", "direct_alert_token")
    monkeypatch.setenv("PSYCHOBOTS_ALERT_BOT_PM2_NAME", "tg_autobusbusbot_new")

    apps = [
        {"name": "tg_autobusbusbot_new", "token": "token_autobus"},
        {"name": "tg_someonelikeyouai04_bot_legacy", "token": "token_someone04"},
    ]

    tokens = monitor.get_candidate_alert_tokens(apps)

    assert tokens == ["direct_alert_token", "token_autobus"]


def test_get_candidate_alert_tokens_no_arbitrary_fallback_when_preferred_not_found(monkeypatch):
    monkeypatch.setenv("PSYCHOBOTS_ALERT_BOT_PM2_NAME", "non_existent_bot")
    monkeypatch.delenv("PSYCHOBOTS_ALERT_BOT_TOKEN", raising=False)

    apps = [
        {"name": "tg_someonelikeyouai04_bot_legacy", "token": "token_someone04"},
        {"name": "tg_veraveda777_bot_legacy", "token": "token_veraveda"},
    ]

    tokens = monitor.get_candidate_alert_tokens(apps)

    assert tokens == []


# ==============================================================================
# Incident B1-F: Stuck AI Dialogue Watchdog Tests
# ==============================================================================


def test_make_safe_db_key_strips_credentials():
    url = "postgresql+asyncpg://admin_user:secret_pass%40123@db.example.com:5433/bot_prod_db"
    safe_key = monitor.make_safe_db_key(url)
    assert safe_key == "db.example.com:5433/bot_prod_db"
    assert "admin_user" not in safe_key
    assert "secret_pass" not in safe_key


def test_make_safe_db_key_handles_ipv6_with_colons():
    url = "postgresql://user:pass@[2001:db8::1]:5432/bot_db"
    safe_key = monitor.make_safe_db_key(url)
    assert safe_key == "[2001:db8::1]:5432/bot_db"
    assert "user" not in safe_key
    assert "pass" not in safe_key


def test_group_apps_by_db_deduplicates_shared_databases():
    apps = [
        {"name": "tg_app1", "db_url": "postgresql://u1:p1@10.0.0.1:5432/shared_db"},
        {"name": "max_app1", "db_url": "postgresql://u2:p2@10.0.0.1:5432/shared_db"},
        {"name": "tg_app2", "db_url": "postgresql://u3:p3@10.0.0.2:5432/other_db"},
    ]
    groups = monitor.group_apps_by_db(apps)
    assert len(groups) == 2
    assert len(groups["10.0.0.1:5432/shared_db"]) == 2
    assert len(groups["10.0.0.2:5432/other_db"]) == 1


def test_format_age_deterministic():
    assert monitor.format_age(0) == "0м"
    assert monitor.format_age(45) == "0м"
    assert monitor.format_age(120) == "2м"
    assert monitor.format_age(3600) == "1ч"
    assert monitor.format_age(3660) == "1ч1м"
    assert monitor.format_age(86400) == "1д"
    assert monitor.format_age(90060) == "1д1ч1м"


def test_make_incident_key_scoping():
    assert (
        monitor.make_incident_key("host:5432/db", 10, 1, "dialogue", None)
        == "host:5432/db:10:1"
    )
    assert (
        monitor.make_incident_key("host:5432/db", 10, 1, "reset", None)
        == "host:5432/db:10:1"
    )
    assert (
        monitor.make_incident_key("host:5432/db", 10, 1, "global", None)
        == "host:5432/db:10:1"
    )
    assert (
        monitor.make_incident_key("host:5432/db", 10, 1, "topic", 42)
        == "host:5432/db:10:1:topic:42"
    )
    assert (
        monitor.make_incident_key("host:5432/db", 10, 1, "topic", None)
        == "host:5432/db:10:1:topic:null"
    )


def test_format_stuck_alert_contains_no_message_content():
    cand = {
        "user_id": 12345,
        "dialogue_id": 2,
        "incident_scope_kind": "topic",
        "incident_topic_id": 10,
        "unanswered_count": 3,
        "first_unanswered_at": monitor.datetime.now(monitor.timezone.utc).replace(tzinfo=None)
        - monitor.timedelta(minutes=15),
    }
    group_apps = [{"name": "tg_bot_alpha"}, {"name": "max_bot_beta"}]
    text = monitor.format_stuck_alert(cand, group_apps)

    assert "12345" in text
    assert "tg_bot_alpha" in text and "max_bot_beta" in text
    assert "тема 10" in text
    assert "3" in text
    assert "15м назад" in text
    assert "password" not in text
    assert "content" not in text


def test_format_stuck_alert_displays_max_raw_id():
    cand = {
        "user_id": 100_000_123_456,
        "dialogue_id": 1,
        "incident_scope_kind": "dialogue",
        "incident_topic_id": None,
        "unanswered_count": 2,
        "first_unanswered_at": monitor.datetime.now(monitor.timezone.utc).replace(tzinfo=None)
        - monitor.timedelta(minutes=5),
    }
    group_apps = [{"name": "max_bot"}]
    text = monitor.format_stuck_alert(cand, group_apps)

    assert "100000123456" in text
    assert "MAX raw: 123456" in text


def test_single_instance_lock_prevents_concurrent_runs(tmp_path, monkeypatch):
    lock_file = str(tmp_path / "test.lock")
    monkeypatch.setenv("PSYCHOBOTS_MONITOR_LOCK_FILE", lock_file)

    # Dynamic resolution without args picks up monkeypatched env
    lock1 = monitor.SingleInstanceLock()
    assert lock1.lock_path == lock_file
    lock2 = monitor.SingleInstanceLock()

    with lock1 as acq1:
        assert acq1 is True
        with lock2 as acq2:
            assert acq2 is False

    with lock2 as acq2_after:
        assert acq2_after is True


def test_single_instance_lock_propagates_io_and_permission_errors(tmp_path):
    # Non-existent parent directory -> open fails with FileNotFoundError
    invalid_path = str(tmp_path / "non_existent_subdir" / "lock.file")
    lock = monitor.SingleInstanceLock(invalid_path)
    with pytest.raises(FileNotFoundError):
        with lock:
            pass

    # PermissionError simulation
    lock_valid = monitor.SingleInstanceLock(str(tmp_path / "perm.lock"))
    with patch("builtins.open", side_effect=PermissionError("Access denied")):
        with pytest.raises(PermissionError):
            with lock_valid:
                pass


@pytest.mark.asyncio
async def test_get_effective_memory_mode_canonical_id_1():
    class FakeConn:
        def __init__(self, table_exists=True, row_id1=None):
            self.table_exists = table_exists
            self.row_id1 = row_id1

        async def fetchval(self, sql):
            assert "to_regclass" in sql
            return "public.ai_config" if self.table_exists else None

        async def fetchrow(self, sql):
            assert "WHERE id = 1" in sql
            return self.row_id1

    # Table missing
    with pytest.raises(RuntimeError, match="Table 'ai_config' is missing"):
        await monitor.get_effective_memory_mode(FakeConn(table_exists=False))

    # id=1 missing
    with pytest.raises(RuntimeError, match="Canonical row AIConfig.*id=1.*is missing"):
        await monitor.get_effective_memory_mode(FakeConn(table_exists=True, row_id1=None))

    # Valid modes
    conn_topic = FakeConn(
        True, {"memory_mode": "topic", "preserve_topic_context": False}
    )
    assert await monitor.get_effective_memory_mode(conn_topic) == "topic"

    conn_global = FakeConn(
        True, {"memory_mode": "global", "preserve_topic_context": False}
    )
    assert await monitor.get_effective_memory_mode(conn_global) == "global"

    conn_reset = FakeConn(
        True, {"memory_mode": "reset", "preserve_topic_context": True}
    )
    assert await monitor.get_effective_memory_mode(conn_reset) == "reset"

    # Fallback from invalid/empty mode
    conn_fallback_topic = FakeConn(
        True, {"memory_mode": "custom_invalid", "preserve_topic_context": True}
    )
    assert await monitor.get_effective_memory_mode(conn_fallback_topic) == "topic"

    conn_fallback_reset = FakeConn(
        True, {"memory_mode": None, "preserve_topic_context": False}
    )
    assert await monitor.get_effective_memory_mode(conn_fallback_reset) == "reset"


@pytest.mark.asyncio
async def test_get_suppressed_max_user_ids_fail_closed():
    class FakeConn:
        def __init__(self, table_exists=True, should_raise=False):
            self.table_exists = table_exists
            self.should_raise = should_raise

        async def fetchval(self, sql):
            if self.should_raise:
                raise ConnectionError("DB dropped")
            return "public.max_bot_states" if self.table_exists else None

        async def fetch(self, sql):
            if self.should_raise:
                raise ConnectionError("DB dropped")
            return [{"user_id": 100_000_000_001}, {"user_id": 100_000_000_002}]

    # Table absent -> normal empty set
    res = await monitor.get_suppressed_max_user_ids(FakeConn(table_exists=False))
    assert res == set()

    # Table present -> returns IDs
    res = await monitor.get_suppressed_max_user_ids(FakeConn(table_exists=True))
    assert res == {100_000_000_001, 100_000_000_002}

    # Query fails -> exception propagates (fail closed)
    with pytest.raises(ConnectionError):
        await monitor.get_suppressed_max_user_ids(FakeConn(should_raise=True))


@pytest.mark.asyncio
async def test_fetch_stuck_dialogue_episodes_sql_generation():
    recorded_sql = {}
    recorded_params = {}

    class FakeConn:
        async def fetch(self, sql, *params):
            recorded_sql["query"] = sql
            recorded_params["params"] = params
            return []

    # 1. Topic mode query verification
    await monitor.fetch_stuck_dialogue_episodes(
        FakeConn(),
        effective_memory_mode="topic",
        max_age_hours=24,
        grace_seconds=180,
    )

    query = recorded_sql["query"]
    params = recorded_params["params"]

    # PostgreSQL specific syntax assertions
    assert "IS DISTINCT FROM 'user'" in query
    assert "t.tail_role = 'user'" in query
    assert "s.unanswered_count >= 2" in query
    assert "DISTINCT ON (m.user_id, m.dialogue_id)" in query

    # Scope condition matching build_history_scope in all 3 CTEs
    assert "m.topic_id IS NOT DISTINCT FROM u.current_topic_id" in query
    assert query.count("m.topic_id IS NOT DISTINCT FROM u.current_topic_id") == 3

    # Structural query does NOT filter by max_age_hours! Only grace cutoff is in params
    assert "AND m_last.timestamp >= $" not in query
    assert len(params) == 1

    # 2. Reset / Global mode query verification (no topic clause)
    await monitor.fetch_stuck_dialogue_episodes(
        FakeConn(),
        effective_memory_mode="reset",
        max_age_hours=0,
        grace_seconds=180,
    )
    query_reset = recorded_sql["query"]
    params_reset = recorded_params["params"]
    assert "m.topic_id IS NOT DISTINCT FROM u.current_topic_id" not in query_reset
    assert "AND m_last.timestamp >= $" not in query_reset
    assert len(params_reset) == 1


# ==============================================================================
# End-to-End Watchdog Lifecycle & State Machine Tests
# ==============================================================================


@pytest.mark.asyncio
async def test_check_stuck_dialogues_active_stuck_alert_and_cooldown(monkeypatch):
    state = {"log_offsets": {"/path.log": 123}, "alerts": {}, "stuck_dialogues": {}}
    apps = [
        {
            "name": "tg_bot",
            "db_url": "postgresql://u:p@localhost:5432/test_db",
            "token": "tok1",
            "owner_ids": [999],
        }
    ]

    now_utc = monitor.datetime.now(monitor.timezone.utc).replace(tzinfo=None)
    mock_episodes = [
        {
            "user_id": 101,
            "dialogue_id": 1,
            "current_topic_id": None,
            "incident_scope_kind": "reset",
            "incident_topic_id": None,
            "unanswered_count": 2,
            "first_unanswered_id": 10,
            "last_unanswered_id": 11,
            "first_unanswered_at": now_utc - monitor.timedelta(minutes=5),
            "last_unanswered_at": now_utc - monitor.timedelta(minutes=4),
            "is_grace_elapsed": True,
        }
    ]

    class FakeConn:
        async def close(self):
            pass

    async def fake_connect(dsn, timeout):
        return FakeConn()

    async def fake_get_mode(conn):
        return "reset"

    async def fake_get_episodes(conn, mode, max_age_hours, grace_seconds):
        return mock_episodes

    async def fake_get_max_users(conn):
        return set()

    sent_alerts = []

    async def fake_send_alert(alert_apps, text):
        sent_alerts.append((alert_apps, text))
        return True

    monkeypatch.setattr(monitor.asyncpg, "connect", fake_connect)
    monkeypatch.setattr(monitor, "get_effective_memory_mode", fake_get_mode)
    monkeypatch.setattr(monitor, "fetch_stuck_dialogue_episodes", fake_get_episodes)
    monkeypatch.setattr(monitor, "get_suppressed_max_user_ids", fake_get_max_users)
    monkeypatch.setattr(monitor, "send_alert", fake_send_alert)

    all_issues = []
    # Run 1: Should alert and commit state
    alerts_sent = await monitor.check_stuck_dialogues(apps, state, all_issues)
    assert alerts_sent == 1
    assert len(sent_alerts) == 1
    assert "101" in sent_alerts[0][1]
    assert all_issues == []

    inc_key = "localhost:5432/test_db:101:1"
    assert inc_key in state["stuck_dialogues"]
    entry = state["stuck_dialogues"][inc_key]
    assert entry["user_id"] == 101
    assert entry["last_count"] == 2
    assert state["log_offsets"] == {"/path.log": 123}

    # Run 2: Immediately running again within 6h cooldown -> no duplicate alert
    sent_alerts.clear()
    alerts_sent_2 = await monitor.check_stuck_dialogues(apps, state, all_issues)
    assert alerts_sent_2 == 0
    assert len(sent_alerts) == 0
    assert inc_key in state["stuck_dialogues"]


@pytest.mark.asyncio
async def test_fresh_retry_retains_cooldown_and_no_alert(monkeypatch):
    now_ts = int(monitor.time.time())
    inc_key = "localhost:5432/test_db:101:1"
    state = {
        "stuck_dialogues": {
            inc_key: {
                "db_key": "localhost:5432/test_db",
                "user_id": 101,
                "dialogue_id": 1,
                "incident_scope_kind": "reset",
                "incident_topic_id": None,
                "first_alerted_at": now_ts - 600,
                "last_alerted_at": now_ts - 600,
                "last_count": 2,
                "first_id": 10,
                "last_id": 11,
            }
        }
    }
    apps = [{"name": "bot", "db_url": "postgresql://u:p@localhost:5432/test_db", "token": "t", "owner_ids": [1]}]

    # User sends fresh retry 20 seconds ago:
    # In Stage A it is returned (suffix count = 3)
    # But is_grace_elapsed is False!
    now_utc = monitor.datetime.now(monitor.timezone.utc).replace(tzinfo=None)
    mock_episodes = [
        {
            "user_id": 101,
            "dialogue_id": 1,
            "current_topic_id": None,
            "incident_scope_kind": "reset",
            "incident_topic_id": None,
            "unanswered_count": 3,
            "first_unanswered_id": 10,
            "last_unanswered_id": 12,
            "first_unanswered_at": now_utc - monitor.timedelta(minutes=10),
            "last_unanswered_at": now_utc - monitor.timedelta(seconds=20),
            "is_grace_elapsed": False,  # Fresh retry!
        }
    ]

    class FakeConn:
        async def close(self): pass

    async def fake_connect(d, timeout):
        return FakeConn()

    async def fake_mode(c):
        return "reset"

    async def fake_episodes(conn, mode, max_age_hours=0, grace_seconds=180):
        return mock_episodes

    async def fake_max(c):
        return set()

    monkeypatch.setattr(monitor.asyncpg, "connect", fake_connect)
    monkeypatch.setattr(monitor, "get_effective_memory_mode", fake_mode)
    monkeypatch.setattr(monitor, "fetch_stuck_dialogue_episodes", fake_episodes)
    monkeypatch.setattr(monitor, "get_suppressed_max_user_ids", fake_max)

    sent_alerts = []

    async def spy_send(a, t):
        sent_alerts.append(t)
        return True

    monkeypatch.setattr(monitor, "send_alert", spy_send)

    # Run: fresh retry must NOT alert, and MUST NOT delete cooldown entry!
    alerts = await monitor.check_stuck_dialogues(apps, state, [])
    assert alerts == 0
    assert len(sent_alerts) == 0
    assert inc_key in state["stuck_dialogues"]


@pytest.mark.asyncio
async def test_recovery_removes_state_when_episode_resolved(monkeypatch):
    inc_key = "localhost:5432/test_db:101:1"
    state = {
        "stuck_dialogues": {
            inc_key: {
                "db_key": "localhost:5432/test_db",
                "user_id": 101,
                "dialogue_id": 1,
                "incident_scope_kind": "reset",
                "incident_topic_id": None,
                "first_alerted_at": 1000,
                "last_alerted_at": 1000,
            }
        }
    }
    apps = [{"name": "bot", "db_url": "postgresql://u:p@localhost:5432/test_db", "token": "t", "owner_ids": [1]}]

    class FakeConn:
        async def close(self): pass

    async def fake_connect(d, timeout):
        return FakeConn()

    async def fake_mode(c):
        return "reset"

    async def fake_empty_episodes(*args, **kwargs):
        return []

    async def fake_empty_max(c):
        return set()

    # Episode resolved: assistant responded -> Stage A returns empty list!
    monkeypatch.setattr(monitor.asyncpg, "connect", fake_connect)
    monkeypatch.setattr(monitor, "get_effective_memory_mode", fake_mode)
    monkeypatch.setattr(monitor, "fetch_stuck_dialogue_episodes", fake_empty_episodes)
    monkeypatch.setattr(monitor, "get_suppressed_max_user_ids", fake_empty_max)

    await monitor.check_stuck_dialogues(apps, state, [])
    assert inc_key not in state["stuck_dialogues"]


@pytest.mark.asyncio
async def test_delivery_failure_does_not_commit_cooldown(monkeypatch):
    state = {"stuck_dialogues": {}}
    apps = [{"name": "bot", "db_url": "postgresql://u:p@localhost:5432/test_db", "token": "t", "owner_ids": [1]}]

    now_utc = monitor.datetime.now(monitor.timezone.utc).replace(tzinfo=None)
    mock_episodes = [
        {
            "user_id": 101,
            "dialogue_id": 1,
            "current_topic_id": None,
            "incident_scope_kind": "reset",
            "incident_topic_id": None,
            "unanswered_count": 2,
            "first_unanswered_id": 1,
            "last_unanswered_id": 2,
            "first_unanswered_at": now_utc - monitor.timedelta(minutes=5),
            "last_unanswered_at": now_utc - monitor.timedelta(minutes=4),
            "is_grace_elapsed": True,
        }
    ]

    class FakeConn:
        async def close(self): pass

    async def fake_connect(d, timeout):
        return FakeConn()

    async def fake_mode(c):
        return "reset"

    async def fake_get_episodes(*args, **kwargs):
        return mock_episodes

    async def fake_empty_max(c):
        return set()

    monkeypatch.setattr(monitor.asyncpg, "connect", fake_connect)
    monkeypatch.setattr(monitor, "get_effective_memory_mode", fake_mode)
    monkeypatch.setattr(monitor, "fetch_stuck_dialogue_episodes", fake_get_episodes)
    monkeypatch.setattr(monitor, "get_suppressed_max_user_ids", fake_empty_max)

    # Delivery fails:
    async def fake_failing_send(a, t):
        return False

    monkeypatch.setattr(monitor, "send_alert", fake_failing_send)

    alerts = await monitor.check_stuck_dialogues(apps, state, [])
    assert alerts == 0
    inc_key = "localhost:5432/test_db:101:1"
    assert inc_key not in state["stuck_dialogues"]


@pytest.mark.asyncio
async def test_db_query_failure_preserves_state_and_emits_issue(monkeypatch):
    inc_key = "localhost:5432/test_db:101:1"
    state = {
        "stuck_dialogues": {
            inc_key: {
                "db_key": "localhost:5432/test_db",
                "user_id": 101,
                "dialogue_id": 1,
                "incident_scope_kind": "reset",
                "incident_topic_id": None,
            }
        }
    }
    apps = [{"name": "bot", "db_url": "postgresql://u:p@localhost:5432/test_db", "token": "t", "owner_ids": [1]}]

    async def failing_connect(d, timeout):
        raise ConnectionRefusedError("PostgreSQL down")

    monkeypatch.setattr(monitor.asyncpg, "connect", failing_connect)

    all_issues = []
    await monitor.check_stuck_dialogues(apps, state, all_issues)

    # State key must remain preserved!
    assert inc_key in state["stuck_dialogues"]
    assert len(all_issues) == 1
    assert "stuck dialogue check failed" in all_issues[0][1][0]


@pytest.mark.asyncio
async def test_max_state_query_failure_fails_closed(monkeypatch):
    inc_key = "localhost:5432/test_db:101:1"
    state = {
        "stuck_dialogues": {
            inc_key: {
                "db_key": "localhost:5432/test_db",
                "user_id": 101,
                "dialogue_id": 1,
                "incident_scope_kind": "reset",
                "incident_topic_id": None,
            }
        }
    }
    apps = [{"name": "bot", "db_url": "postgresql://u:p@localhost:5432/test_db", "token": "t", "owner_ids": [1]}]

    class FakeConn:
        async def close(self): pass

    async def fake_connect(d, timeout):
        return FakeConn()

    async def fake_mode(c):
        return "reset"

    async def fake_empty_episodes(*args, **kwargs):
        return []

    monkeypatch.setattr(monitor.asyncpg, "connect", fake_connect)
    monkeypatch.setattr(monitor, "get_effective_memory_mode", fake_mode)
    monkeypatch.setattr(monitor, "fetch_stuck_dialogue_episodes", fake_empty_episodes)

    # MAX state query crashes:
    async def failing_max_check(conn):
        raise RuntimeError("Corrupted max_bot_states")

    monkeypatch.setattr(monitor, "get_suppressed_max_user_ids", failing_max_check)

    all_issues = []
    alerts = await monitor.check_stuck_dialogues(apps, state, all_issues)
    assert alerts == 0
    # State key preserved on error
    assert inc_key in state["stuck_dialogues"]
    assert len(all_issues) == 1
    assert "Corrupted max_bot_states" in all_issues[0][1][0]


@pytest.mark.asyncio
async def test_max_state_active_suppresses_stage_b_but_preserves_stage_a(monkeypatch):
    state = {"stuck_dialogues": {}}
    apps = [{"name": "bot", "db_url": "postgresql://u:p@localhost:5432/test_db", "token": "t", "owner_ids": [1]}]

    now_utc = monitor.datetime.now(monitor.timezone.utc).replace(tzinfo=None)
    mock_episodes = [
        {
            "user_id": 101,
            "dialogue_id": 1,
            "current_topic_id": None,
            "incident_scope_kind": "reset",
            "incident_topic_id": None,
            "unanswered_count": 2,
            "first_unanswered_id": 1,
            "last_unanswered_id": 2,
            "first_unanswered_at": now_utc - monitor.timedelta(minutes=5),
            "last_unanswered_at": now_utc - monitor.timedelta(minutes=4),
            "is_grace_elapsed": True,
        }
    ]

    class FakeConn:
        async def close(self): pass

    async def fake_connect(d, timeout):
        return FakeConn()

    async def fake_mode(c):
        return "reset"

    async def fake_get_episodes(*args, **kwargs):
        return mock_episodes

    monkeypatch.setattr(monitor.asyncpg, "connect", fake_connect)
    monkeypatch.setattr(monitor, "get_effective_memory_mode", fake_mode)
    monkeypatch.setattr(monitor, "fetch_stuck_dialogue_episodes", fake_get_episodes)

    # User 101 is actively in a test flow:
    async def fake_max_suppressed(c):
        return {101}

    monkeypatch.setattr(monitor, "get_suppressed_max_user_ids", fake_max_suppressed)

    sent_alerts = []

    async def spy_send(a, t):
        sent_alerts.append(t)
        return True

    monkeypatch.setattr(monitor, "send_alert", spy_send)

    alerts = await monitor.check_stuck_dialogues(apps, state, [])
    assert alerts == 0
    assert len(sent_alerts) == 0


@pytest.mark.asyncio
async def test_topic_same_dialogue_id_distinct_incidents(monkeypatch):
    # Two topics sharing dialogue_id = 5 must have distinct keys and not suppress each other
    now_ts = int(monitor.time.time())
    key_topic_10 = "localhost:5432/test_db:101:5:topic:10"
    state = {
        "stuck_dialogues": {
            key_topic_10: {
                "db_key": "localhost:5432/test_db",
                "user_id": 101,
                "dialogue_id": 5,
                "incident_scope_kind": "topic",
                "incident_topic_id": 10,
                "first_alerted_at": now_ts - 100,
                "last_alerted_at": now_ts - 100,
            }
        }
    }
    apps = [{"name": "bot", "db_url": "postgresql://u:p@localhost:5432/test_db", "token": "t", "owner_ids": [1]}]

    now_utc = monitor.datetime.now(monitor.timezone.utc).replace(tzinfo=None)
    # User switched to topic 20 (also dialogue_id 5) and is stuck there:
    mock_episodes = [
        {
            "user_id": 101,
            "dialogue_id": 5,
            "current_topic_id": 20,
            "incident_scope_kind": "topic",
            "incident_topic_id": 20,
            "unanswered_count": 2,
            "first_unanswered_id": 50,
            "last_unanswered_id": 51,
            "first_unanswered_at": now_utc - monitor.timedelta(minutes=5),
            "last_unanswered_at": now_utc - monitor.timedelta(minutes=4),
            "is_grace_elapsed": True,
        }
    ]

    class FakeConn:
        async def close(self): pass

    async def fake_connect(d, timeout):
        return FakeConn()

    async def fake_mode(c):
        return "topic"

    async def fake_get_episodes(*args, **kwargs):
        return mock_episodes

    async def fake_empty_max(c):
        return set()

    monkeypatch.setattr(monitor.asyncpg, "connect", fake_connect)
    monkeypatch.setattr(monitor, "get_effective_memory_mode", fake_mode)
    monkeypatch.setattr(monitor, "fetch_stuck_dialogue_episodes", fake_get_episodes)
    monkeypatch.setattr(monitor, "get_suppressed_max_user_ids", fake_empty_max)

    sent_alerts = []

    async def spy_send(a, t):
        sent_alerts.append(t)
        return True

    monkeypatch.setattr(monitor, "send_alert", spy_send)

    alerts = await monitor.check_stuck_dialogues(apps, state, [])
    # Topic 20 must alert as a NEW incident!
    assert alerts == 1
    key_topic_20 = "localhost:5432/test_db:101:5:topic:20"
    assert key_topic_20 in state["stuck_dialogues"]
    # Topic 10 was cleaned up by recovery since it is no longer the active Stage A episode!
    assert key_topic_10 not in state["stuck_dialogues"]


@pytest.mark.asyncio
async def test_alert_routing_uses_all_apps_and_labels_group_apps(monkeypatch):
    apps = [
        {
            "name": "tg_affected_bot",
            "db_url": "postgresql://u:p@localhost:5432/db1",
            "token": "tok_affected",
            "owner_ids": [100],
        },
        {
            "name": "tg_alert_router_bot",
            "db_url": "postgresql://u:p@localhost:5432/db2",
            "token": "tok_preferred",
            "owner_ids": [200],
        },
    ]

    monkeypatch.setenv("PSYCHOBOTS_ALERT_BOT_PM2_NAME", "tg_alert_router_bot")

    now_utc = monitor.datetime.now(monitor.timezone.utc).replace(tzinfo=None)
    mock_episodes_db1 = [
        {
            "user_id": 555,
            "dialogue_id": 1,
            "current_topic_id": None,
            "incident_scope_kind": "reset",
            "incident_topic_id": None,
            "unanswered_count": 2,
            "first_unanswered_id": 1,
            "last_unanswered_id": 2,
            "first_unanswered_at": now_utc - monitor.timedelta(minutes=5),
            "last_unanswered_at": now_utc - monitor.timedelta(minutes=4),
            "is_grace_elapsed": True,
        }
    ]

    class FakeConn:
        def __init__(self, db_url): self.db_url = db_url
        async def close(self): pass

    async def fake_connect(dsn, timeout):
        return FakeConn(dsn)

    async def fake_mode(c):
        return "reset"

    async def mock_fetch(conn, mode, max_age_hours, grace_seconds):
        if "db1" in conn.db_url:
            return mock_episodes_db1
        return []

    async def fake_empty_max(c):
        return set()

    monkeypatch.setattr(monitor.asyncpg, "connect", fake_connect)
    monkeypatch.setattr(monitor, "get_effective_memory_mode", fake_mode)
    monkeypatch.setattr(monitor, "fetch_stuck_dialogue_episodes", mock_fetch)
    monkeypatch.setattr(monitor, "get_suppressed_max_user_ids", fake_empty_max)

    sent_calls = []

    async def spy_send_alert(delivered_apps, text):
        sent_calls.append((delivered_apps, text))
        return True

    monkeypatch.setattr(monitor, "send_alert", spy_send_alert)

    state = {}
    await monitor.check_stuck_dialogues(apps, state, [])

    assert len(sent_calls) == 1
    delivered_apps, text = sent_calls[0]

    # Delivery routing uses all apps (so preferred bot is available)
    assert len(delivered_apps) == 2
    assert {a["name"] for a in delivered_apps} == {"tg_affected_bot", "tg_alert_router_bot"}

    # Incident text labels only affected group app
    assert "tg_affected_bot" in text
    assert "tg_alert_router_bot" not in text


@pytest.mark.asyncio
async def test_run_check_exit_codes(monkeypatch, tmp_path):
    lock_file = str(tmp_path / "lock.lock")
    state_file = str(tmp_path / "state.json")
    monkeypatch.setenv("PSYCHOBOTS_MONITOR_LOCK_FILE", lock_file)
    monkeypatch.setenv("PSYCHOBOTS_MONITOR_STATE", state_file)

    async def fake_nl(s):
        return []

    monkeypatch.setattr(monitor, "get_bot_apps", lambda: [])
    monkeypatch.setattr(monitor, "check_nl_infrastructure", fake_nl)

    # Clean run -> exit 0
    res = await monitor.run_check(False)
    assert res == 0

    # Overlapping run -> exit 0 immediately
    with monitor.SingleInstanceLock(lock_file):
        res_overlap = await monitor.run_check(False)
        assert res_overlap == 0


@pytest.mark.asyncio
async def test_db_a_failure_does_not_stop_db_b(monkeypatch):
    apps = [
        {"name": "bot_a", "db_url": "postgresql://u:p@10.0.0.1:5432/db_a", "token": "t_a", "owner_ids": [1]},
        {"name": "bot_b", "db_url": "postgresql://u:p@10.0.0.2:5432/db_b", "token": "t_b", "owner_ids": [2]},
    ]
    now_utc = monitor.datetime.now(monitor.timezone.utc).replace(tzinfo=None)
    mock_episodes_b = [
        {
            "user_id": 202,
            "dialogue_id": 1,
            "current_topic_id": None,
            "incident_scope_kind": "reset",
            "incident_topic_id": None,
            "unanswered_count": 2,
            "first_unanswered_id": 1,
            "last_unanswered_id": 2,
            "first_unanswered_at": now_utc - monitor.timedelta(minutes=5),
            "last_unanswered_at": now_utc - monitor.timedelta(minutes=4),
            "is_grace_elapsed": True,
        }
    ]

    class FakeConn:
        def __init__(self, dsn):
            self.dsn = dsn
        async def close(self):
            pass

    async def fake_connect(dsn, timeout):
        return FakeConn(dsn)

    async def fake_mode(c):
        return "reset"

    async def fake_episodes(conn, mode, *args, **kwargs):
        if "db_a" in conn.dsn:
            raise ConnectionError("db_a failed query")
        return mock_episodes_b

    async def fake_max(conn):
        return set()

    sent_alerts = []
    async def fake_send(a, t):
        sent_alerts.append(t)
        return True

    monkeypatch.setattr(monitor.asyncpg, "connect", fake_connect)
    monkeypatch.setattr(monitor, "get_effective_memory_mode", fake_mode)
    monkeypatch.setattr(monitor, "fetch_stuck_dialogue_episodes", fake_episodes)
    monkeypatch.setattr(monitor, "get_suppressed_max_user_ids", fake_max)
    monkeypatch.setattr(monitor, "send_alert", fake_send)

    all_issues = []
    state = {}
    alerts = await monitor.check_stuck_dialogues(apps, state, all_issues)

    # db_a failed -> emitted to all_issues
    assert len(all_issues) == 1
    assert "db_a failed query" in all_issues[0][1][0]
    # db_b succeeded -> alert sent
    assert alerts == 1
    assert len(sent_alerts) == 1
    assert "202" in sent_alerts[0]


@pytest.mark.asyncio
async def test_cooldown_not_bypassed_by_count_or_age_change(monkeypatch):
    now_ts = int(monitor.time.time())
    inc_key = "localhost:5432/test_db:101:1"
    state = {
        "stuck_dialogues": {
            inc_key: {
                "db_key": "localhost:5432/test_db",
                "user_id": 101,
                "dialogue_id": 1,
                "incident_scope_kind": "reset",
                "incident_topic_id": None,
                "first_alerted_at": now_ts - 1000,
                "last_alerted_at": now_ts - 1000,
                "last_count": 2,
                "first_id": 1,
                "last_id": 2,
            }
        }
    }
    apps = [{"name": "bot", "db_url": "postgresql://u:p@localhost:5432/test_db", "token": "t", "owner_ids": [1]}]

    # User now has 4 unanswered messages (count and age changed), but 6h cooldown has not passed
    now_utc = monitor.datetime.now(monitor.timezone.utc).replace(tzinfo=None)
    mock_episodes = [
        {
            "user_id": 101,
            "dialogue_id": 1,
            "current_topic_id": None,
            "incident_scope_kind": "reset",
            "incident_topic_id": None,
            "unanswered_count": 4,
            "first_unanswered_id": 1,
            "last_unanswered_id": 4,
            "first_unanswered_at": now_utc - monitor.timedelta(minutes=30),
            "last_unanswered_at": now_utc - monitor.timedelta(minutes=5),
            "is_grace_elapsed": True,
        }
    ]

    class FakeConn:
        async def close(self): pass

    async def fake_connect(d, timeout): return FakeConn()
    async def fake_mode(c): return "reset"
    async def fake_episodes(*args, **kwargs): return mock_episodes
    async def fake_max(c): return set()

    sent_alerts = []
    async def fake_send(a, t):
        sent_alerts.append(t)
        return True

    monkeypatch.setattr(monitor.asyncpg, "connect", fake_connect)
    monkeypatch.setattr(monitor, "get_effective_memory_mode", fake_mode)
    monkeypatch.setattr(monitor, "fetch_stuck_dialogue_episodes", fake_episodes)
    monkeypatch.setattr(monitor, "get_suppressed_max_user_ids", fake_max)
    monkeypatch.setattr(monitor, "send_alert", fake_send)

    alerts = await monitor.check_stuck_dialogues(apps, state, [])
    assert alerts == 0
    assert len(sent_alerts) == 0
    # State remains intact
    assert inc_key in state["stuck_dialogues"]


@pytest.mark.asyncio
async def test_new_episode_alerts_immediately_after_genuine_recovery(monkeypatch):
    inc_key = "localhost:5432/test_db:101:1"
    now_ts = int(monitor.time.time())
    state = {
        "stuck_dialogues": {
            inc_key: {
                "db_key": "localhost:5432/test_db",
                "user_id": 101,
                "dialogue_id": 1,
                "incident_scope_kind": "reset",
                "incident_topic_id": None,
                "first_alerted_at": now_ts - 300,
                "last_alerted_at": now_ts - 300,
            }
        }
    }
    apps = [{"name": "bot", "db_url": "postgresql://u:p@localhost:5432/test_db", "token": "t", "owner_ids": [1]}]

    class FakeConn:
        async def close(self): pass

    async def fake_connect(d, timeout): return FakeConn()
    async def fake_mode(c): return "reset"
    async def fake_max(c): return set()

    sent_alerts = []
    async def fake_send(a, t):
        sent_alerts.append(t)
        return True

    monkeypatch.setattr(monitor.asyncpg, "connect", fake_connect)
    monkeypatch.setattr(monitor, "get_effective_memory_mode", fake_mode)
    monkeypatch.setattr(monitor, "get_suppressed_max_user_ids", fake_max)
    monkeypatch.setattr(monitor, "send_alert", fake_send)

    # Step 1: Episode is resolved (Stage A returns empty)
    async def fake_empty(*args, **kwargs): return []
    monkeypatch.setattr(monitor, "fetch_stuck_dialogue_episodes", fake_empty)

    await monitor.check_stuck_dialogues(apps, state, [])
    assert inc_key not in state["stuck_dialogues"]

    # Step 2: Later, a brand new stuck episode occurs for the same user
    now_utc = monitor.datetime.now(monitor.timezone.utc).replace(tzinfo=None)
    mock_new_episode = [
        {
            "user_id": 101,
            "dialogue_id": 1,
            "current_topic_id": None,
            "incident_scope_kind": "reset",
            "incident_topic_id": None,
            "unanswered_count": 2,
            "first_unanswered_id": 20,
            "last_unanswered_id": 21,
            "first_unanswered_at": now_utc - monitor.timedelta(minutes=10),
            "last_unanswered_at": now_utc - monitor.timedelta(minutes=5),
            "is_grace_elapsed": True,
        }
    ]
    async def fake_new_ep(*args, **kwargs): return mock_new_episode
    monkeypatch.setattr(monitor, "fetch_stuck_dialogue_episodes", fake_new_ep)

    alerts = await monitor.check_stuck_dialogues(apps, state, [])
    # Must alert immediately because previous episode genuinely recovered and state was cleared!
    assert alerts == 1
    assert len(sent_alerts) == 1
    assert inc_key in state["stuck_dialogues"]


@pytest.mark.asyncio
async def test_shared_db_scanned_once_and_single_alert(monkeypatch):
    apps = [
        {"name": "tg_app1", "db_url": "postgresql://u:p@10.0.0.1:5432/shared_db", "token": "t1", "owner_ids": [1]},
        {"name": "max_app1", "db_url": "postgresql://u:p@10.0.0.1:5432/shared_db", "token": "t2", "owner_ids": [1]},
    ]
    scan_count = 0
    now_utc = monitor.datetime.now(monitor.timezone.utc).replace(tzinfo=None)
    mock_episodes = [
        {
            "user_id": 303,
            "dialogue_id": 1,
            "current_topic_id": None,
            "incident_scope_kind": "reset",
            "incident_topic_id": None,
            "unanswered_count": 2,
            "first_unanswered_id": 1,
            "last_unanswered_id": 2,
            "first_unanswered_at": now_utc - monitor.timedelta(minutes=5),
            "last_unanswered_at": now_utc - monitor.timedelta(minutes=4),
            "is_grace_elapsed": True,
        }
    ]

    class FakeConn:
        async def close(self): pass

    async def fake_connect(d, timeout): return FakeConn()
    async def fake_mode(c): return "reset"
    async def fake_max(c): return set()

    async def fake_episodes(*args, **kwargs):
        nonlocal scan_count
        scan_count += 1
        return mock_episodes

    sent_alerts = []
    async def fake_send(a, t):
        sent_alerts.append(t)
        return True

    monkeypatch.setattr(monitor.asyncpg, "connect", fake_connect)
    monkeypatch.setattr(monitor, "get_effective_memory_mode", fake_mode)
    monkeypatch.setattr(monitor, "fetch_stuck_dialogue_episodes", fake_episodes)
    monkeypatch.setattr(monitor, "get_suppressed_max_user_ids", fake_max)
    monkeypatch.setattr(monitor, "send_alert", fake_send)

    state = {}
    alerts = await monitor.check_stuck_dialogues(apps, state, [])

    # Shared DB scanned exactly ONCE
    assert scan_count == 1
    # Exactly ONE alert sent
    assert alerts == 1
    assert len(sent_alerts) == 1
    # Alert text lists both bots sharing the DB
    assert "tg_app1" in sent_alerts[0]
    assert "max_app1" in sent_alerts[0]


@pytest.mark.asyncio
async def test_run_check_exit_code_isolation_scenarios(monkeypatch, tmp_path):
    lock_file = str(tmp_path / "lock.lock")
    state_file = str(tmp_path / "state.json")
    monkeypatch.setenv("PSYCHOBOTS_MONITOR_LOCK_FILE", lock_file)
    monkeypatch.setenv("PSYCHOBOTS_MONITOR_STATE", state_file)

    async def fake_nl(s): return []
    monkeypatch.setattr(monitor, "check_nl_infrastructure", fake_nl)

    # Scenario 1: Only stuck dialogue -> exit 0
    apps = [{"name": "bot1", "status": "online", "db_url": "postgresql://u:p@localhost:5432/db", "token": "t", "owner_ids": [1]}]
    monkeypatch.setattr(monitor, "get_bot_apps", lambda: apps)
    async def fake_empty_async(*args, **kwargs): return []
    monkeypatch.setattr(monitor, "check_db_schema", fake_empty_async)
    monkeypatch.setattr(monitor, "check_telegram", fake_empty_async)
    monkeypatch.setattr(monitor, "check_payment_webhooks", fake_empty_async)
    monkeypatch.setattr(monitor, "read_new_log_errors", lambda *args, **kwargs: [])

    async def mock_check_stuck_alert(a, s, all_issues):
        # Simulate stuck alert sent, but NO infra issues
        return 1

    monkeypatch.setattr(monitor, "check_stuck_dialogues", mock_check_stuck_alert)
    exit_code_clean = await monitor.run_check(False)
    assert exit_code_clean == 0

    # Scenario 2: Stuck dialogue + infra issue -> exit 1
    async def mock_check_stuck_with_infra(a, s, all_issues):
        all_issues.append(("bot1", ["DB: schema missing column"]))
        return 1

    monkeypatch.setattr(monitor, "check_stuck_dialogues", mock_check_stuck_with_infra)
    sent_infra_alerts = []
    async def fake_send(a, t):
        sent_infra_alerts.append(t)
        return True
    monkeypatch.setattr(monitor, "send_alert", fake_send)

    exit_code_infra = await monitor.run_check(False)
    assert exit_code_infra == 1
    assert len(sent_infra_alerts) == 1
    assert "Psychobots monitor detected issues" in sent_infra_alerts[0]


def test_backward_compatible_state_loading_and_saving(tmp_path):
    state_file = tmp_path / "monitor_state.json"
    legacy_content = '{"log_offsets": {"/var/log/app.log": 9999}, "alerts": {"key1": 123456}}'
    state_file.write_text(legacy_content)

    loaded = monitor.load_state(str(state_file))
    assert loaded["log_offsets"] == {"/var/log/app.log": 9999}
    assert loaded["alerts"] == {"key1": 123456}
    assert loaded["stuck_dialogues"] == {}

    # Mutate stuck_dialogues
    loaded["stuck_dialogues"]["db:1:1"] = {"user_id": 1}
    monitor.save_state(loaded, str(state_file))

    reloaded = monitor.load_state(str(state_file))
    assert reloaded["log_offsets"] == {"/var/log/app.log": 9999}
    assert reloaded["alerts"] == {"key1": 123456}
    assert reloaded["stuck_dialogues"]["db:1:1"] == {"user_id": 1}


@pytest.mark.asyncio
async def test_watchdog_is_strictly_read_only():
    # Verify that all SQL queries in the watchdog are SELECT only
    captured_queries = []

    class FakeConn:
        async def fetch(self, sql, *args):
            captured_queries.append(sql)
            return []
        async def fetchval(self, sql, *args):
            captured_queries.append(sql)
            return "public.max_bot_states"
        async def fetchrow(self, sql, *args):
            captured_queries.append(sql)
            return {"memory_mode": "reset", "preserve_topic_context": False}

    conn = FakeConn()
    await monitor.get_effective_memory_mode(conn)
    await monitor.get_suppressed_max_user_ids(conn)
    await monitor.fetch_stuck_dialogue_episodes(conn, "topic", 24, 180)
    await monitor.fetch_stuck_dialogue_episodes(conn, "reset", 0, 180)

    forbidden_mutations = ["INSERT ", "UPDATE ", "DELETE ", "DROP ", "ALTER ", "TRUNCATE "]
    for q in captured_queries:
        for verb in forbidden_mutations:
            assert verb not in q.upper(), f"Watchdog SQL must not contain mutation verb {verb}"


@pytest.mark.asyncio
async def test_stage_a_includes_over_horizon_episodes_and_recovery_preserves_them(monkeypatch):
    monkeypatch.setattr(monitor, "STUCK_MAX_AGE_HOURS", 24)
    now_utc = monitor.datetime.now(monitor.timezone.utc).replace(tzinfo=None)
    inc_key = "localhost:5432/test_db:101:1"
    now_ts = int(monitor.time.time())

    state = {
        "stuck_dialogues": {
            inc_key: {
                "db_key": "localhost:5432/test_db",
                "user_id": 101,
                "dialogue_id": 1,
                "incident_scope_kind": "dialogue",
                "incident_topic_id": None,
                "first_alerted_at": now_ts - 100000,
                "last_alerted_at": now_ts - 100000,
                "last_count": 2,
                "first_id": 1,
                "last_id": 2,
            }
        }
    }
    apps = [{"name": "bot", "db_url": "postgresql://u:p@localhost:5432/test_db", "token": "t", "owner_ids": [1]}]

    # Episode has last unanswered message 48 hours ago (over 24h horizon)
    class FakeConn:
        async def close(self): pass
        async def fetch(self, sql, *args):
            return [
                {
                    "user_id": 101,
                    "dialogue_id": 1,
                    "current_topic_id": None,
                    "unanswered_count": 2,
                    "first_unanswered_id": 1,
                    "last_unanswered_id": 2,
                    "first_unanswered_at": now_utc - monitor.timedelta(hours=50),
                    "last_unanswered_at": now_utc - monitor.timedelta(hours=48),
                    "is_grace_elapsed": True,
                }
            ]

    async def fake_connect(d, timeout): return FakeConn()
    async def fake_mode(c): return "reset"
    async def fake_max(c): return set()

    sent_alerts = []
    async def fake_send(a, t):
        sent_alerts.append(t)
        return True

    monkeypatch.setattr(monitor.asyncpg, "connect", fake_connect)
    monkeypatch.setattr(monitor, "get_effective_memory_mode", fake_mode)
    monkeypatch.setattr(monitor, "get_suppressed_max_user_ids", fake_max)
    monkeypatch.setattr(monitor, "send_alert", fake_send)

    # Run check
    alerts = await monitor.check_stuck_dialogues(apps, state, [])

    # 1. Stage B alert is suppressed due to max_age_hours=24
    assert alerts == 0
    assert len(sent_alerts) == 0

    # 2. Existing state entry is PRESERVED because episode is active in Stage A
    assert inc_key in state["stuck_dialogues"]


@pytest.mark.asyncio
async def test_reset_and_global_share_incident_identity_and_cooldown(monkeypatch):
    inc_key = "localhost:5432/test_db:101:1"
    now_ts = int(monitor.time.time())
    apps = [{"name": "bot", "db_url": "postgresql://u:p@localhost:5432/test_db", "token": "t", "owner_ids": [1]}]

    now_utc = monitor.datetime.now(monitor.timezone.utc).replace(tzinfo=None)
    mock_episodes_reset = [
        {
            "user_id": 101,
            "dialogue_id": 1,
            "current_topic_id": None,
            "incident_scope_kind": "dialogue",
            "incident_topic_id": None,
            "memory_mode": "reset",
            "unanswered_count": 2,
            "first_unanswered_id": 1,
            "last_unanswered_id": 2,
            "first_unanswered_at": now_utc - monitor.timedelta(minutes=10),
            "last_unanswered_at": now_utc - monitor.timedelta(minutes=5),
            "is_grace_elapsed": True,
            "is_within_max_age": True,
        }
    ]

    class FakeConn:
        async def close(self): pass

    async def fake_connect(d, timeout): return FakeConn()
    async def fake_max(c): return set()

    sent_alerts = []
    async def fake_send(a, t):
        sent_alerts.append(t)
        return True

    monkeypatch.setattr(monitor.asyncpg, "connect", fake_connect)
    monkeypatch.setattr(monitor, "get_suppressed_max_user_ids", fake_max)
    monkeypatch.setattr(monitor, "send_alert", fake_send)

    # Run 1: Mode is 'reset' -> alerts and stores cooldown with incident_scope_kind='dialogue'
    async def fake_mode_reset(c): return "reset"
    async def fake_ep_reset(*args, **kwargs): return mock_episodes_reset
    monkeypatch.setattr(monitor, "get_effective_memory_mode", fake_mode_reset)
    monkeypatch.setattr(monitor, "fetch_stuck_dialogue_episodes", fake_ep_reset)

    state = {}
    alerts1 = await monitor.check_stuck_dialogues(apps, state, [])
    assert alerts1 == 1
    assert inc_key in state["stuck_dialogues"]
    assert state["stuck_dialogues"][inc_key]["incident_scope_kind"] == "dialogue"

    # Run 2: Memory mode switches to 'global', same dialogue remains stuck
    sent_alerts.clear()
    mock_episodes_global = [
        {
            "user_id": 101,
            "dialogue_id": 1,
            "current_topic_id": None,
            "incident_scope_kind": "dialogue",
            "incident_topic_id": None,
            "memory_mode": "global",
            "unanswered_count": 2,
            "first_unanswered_id": 1,
            "last_unanswered_id": 2,
            "first_unanswered_at": now_utc - monitor.timedelta(minutes=10),
            "last_unanswered_at": now_utc - monitor.timedelta(minutes=5),
            "is_grace_elapsed": True,
            "is_within_max_age": True,
        }
    ]
    async def fake_mode_global(c): return "global"
    async def fake_ep_global(*args, **kwargs): return mock_episodes_global
    monkeypatch.setattr(monitor, "get_effective_memory_mode", fake_mode_global)
    monkeypatch.setattr(monitor, "fetch_stuck_dialogue_episodes", fake_ep_global)

    alerts2 = await monitor.check_stuck_dialogues(apps, state, [])
    # Same incident -> cooldown retained, duplicate alert NOT sent
    assert alerts2 == 0
    assert len(sent_alerts) == 0
    # State is NOT deleted by recovery
    assert inc_key in state["stuck_dialogues"]

    # Run 3: Switch back from global to reset -> cooldown still active and state preserved
    monkeypatch.setattr(monitor, "get_effective_memory_mode", fake_mode_reset)
    monkeypatch.setattr(monitor, "fetch_stuck_dialogue_episodes", fake_ep_reset)
    alerts3 = await monitor.check_stuck_dialogues(apps, state, [])
    assert alerts3 == 0
    assert inc_key in state["stuck_dialogues"]


# =====================================================================
# B1-F.1: PostgreSQL-only Backend Filtering, Classifier & Sanitization Tests
# =====================================================================


def test_classify_and_parse_db_url_supported_schemes():
    # 1. postgresql://
    status, safe_key, dsn, reason = monitor.classify_and_parse_db_url(
        "postgresql://myuser:mypass@localhost:5432/mydb"
    )
    assert status == "supported"
    assert safe_key == "localhost:5432/mydb"
    assert dsn == "postgresql://myuser:mypass@localhost:5432/mydb"
    assert reason is None

    # 2. postgres://
    status, safe_key, dsn, reason = monitor.classify_and_parse_db_url(
        "postgres://myuser:mypass@localhost:5432/mydb"
    )
    assert status == "supported"
    assert safe_key == "localhost:5432/mydb"
    assert dsn == "postgres://myuser:mypass@localhost:5432/mydb"
    assert reason is None

    # 3. postgresql+asyncpg:// -> normalized to postgresql://
    status, safe_key, dsn, reason = monitor.classify_and_parse_db_url(
        "postgresql+asyncpg://myuser:mypass@localhost:5432/mydb"
    )
    assert status == "supported"
    assert safe_key == "localhost:5432/mydb"
    assert dsn == "postgresql://myuser:mypass@localhost:5432/mydb"
    assert reason is None

    # 4. mixed-case POSTGRESQL+ASYNCPG:// -> normalized to postgresql://
    status, safe_key, dsn, reason = monitor.classify_and_parse_db_url(
        "POSTGRESQL+ASYNCPG://myuser:mypass@localhost:5432/mydb"
    )
    assert status == "supported"
    assert safe_key == "localhost:5432/mydb"
    assert dsn == "postgresql://myuser:mypass@localhost:5432/mydb"
    assert reason is None

    # 5. mixed-case PostgreSQL:// -> normalized
    status, safe_key, dsn, reason = monitor.classify_and_parse_db_url(
        "PostgreSQL://myuser:mypass@localhost:5432/mydb"
    )
    assert status == "supported"
    assert safe_key == "localhost:5432/mydb"
    assert dsn == "postgresql://myuser:mypass@localhost:5432/mydb"
    assert reason is None


def test_classify_and_parse_db_url_unsupported_pg_driver():
    for scheme in ("postgresql+psycopg", "postgresql+psycopg2", "postgresql+unknown", "POSTGRESQL+PSYCOPG"):
        url = f"{scheme}://user:pass@localhost:5432/mydb"
        status, safe_key, dsn, reason = monitor.classify_and_parse_db_url(url)
        assert status == "malformed_or_unsupported_pg"
        assert safe_key is None
        assert dsn is None
        assert reason == "unsupported PostgreSQL driver scheme"


def test_classify_and_parse_db_url_non_postgres_backends():
    non_pg_urls = [
        "sqlite:///path/to/db.sqlite",
        "sqlite+aiosqlite:///./darimiru_bot.db",
        "mysql://user:pass@localhost/mydb",
        "mysql+aiomysql://user:pass@localhost/mydb",
        "",
        None,
    ]
    for url in non_pg_urls:
        status, safe_key, dsn, reason = monitor.classify_and_parse_db_url(url)
        assert status == "unsupported_backend"
        assert safe_key is None
        assert dsn is None
        assert reason is None


def test_classify_and_parse_db_url_malformed_postgres():
    # missing host
    for url in ("postgresql:///mydb", "postgresql://:5432/mydb"):
        status, safe_key, dsn, reason = monitor.classify_and_parse_db_url(url)
        assert status == "malformed_or_unsupported_pg"
        assert dsn is None
        assert reason == "missing host"

    # invalid nonnumeric port
    status, _, dsn, reason = monitor.classify_and_parse_db_url("postgresql://localhost:not_a_port/mydb")
    assert status == "malformed_or_unsupported_pg"
    assert dsn is None
    assert reason == "invalid port"

    # port out of range (0 or >65535)
    status, _, dsn, reason = monitor.classify_and_parse_db_url("postgresql://localhost:0/mydb")
    assert status == "malformed_or_unsupported_pg"
    assert reason == "invalid port"

    status, _, dsn, reason = monitor.classify_and_parse_db_url("postgresql://localhost:70000/mydb")
    assert status == "malformed_or_unsupported_pg"
    assert reason == "invalid port"

    # missing database name
    for url in ("postgresql://localhost:5432/", "postgresql://localhost:5432"):
        status, _, dsn, reason = monitor.classify_and_parse_db_url(url)
        assert status == "malformed_or_unsupported_pg"
        assert dsn is None
        assert reason == "missing database name"

    # invalid URL syntax (e.g. unclosed bracket)
    status, _, dsn, reason = monitor.classify_and_parse_db_url("postgresql://[invalid_ipv6/mydb")
    assert status == "malformed_or_unsupported_pg"
    assert dsn is None
    assert reason == "invalid URL syntax"

    # obvious malformed PostgreSQL prefix
    for url in ("postgresql:", "postgres://", "postgresql+broken"):
        status, _, dsn, reason = monitor.classify_and_parse_db_url(url)
        assert status == "malformed_or_unsupported_pg"
        assert dsn is None
        assert reason in ("missing host", "invalid URL syntax", "unsupported PostgreSQL driver scheme")

    # obvious malformed PostgreSQL prefix without colon (e.g. postgresql//host/db)
    for url in ("postgresql//host/db", "postgres//host/db"):
        status, safe_key, dsn, reason = monitor.classify_and_parse_db_url(url)
        assert status == "malformed_or_unsupported_pg"
        assert safe_key is None
        assert dsn is None
        assert reason == "invalid URL syntax"

        # Verify when passed through grouping it emits sanitized infrastructure issue and does not group
        issues = []
        groups = monitor.group_apps_by_db([{"name": "bad_bot", "db_url": url}], malformed_issues=issues)
        assert len(groups) == 0
        assert any(name == "bad_bot" and "invalid URL syntax" in msgs[0] for name, msgs in issues)


def test_security_credential_bearing_malformed_url_sanitization():
    url = "postgresql://secret_user:super_secret_pwd@localhost:invalid_port/secret_db"
    issues = []
    groups = monitor.group_apps_by_db(
        [{"name": "broken_bot", "db_url": url}],
        malformed_issues=issues,
    )
    assert len(groups) == 0
    assert len(issues) == 1
    app_name, issue_list = issues[0]
    assert app_name == "broken_bot"
    assert issue_list == ["DB: malformed PostgreSQL DATABASE_URL: invalid port"]

    # Strict check: credentials and raw URL are completely absent from issue output
    issue_blob = str(issues)
    assert "secret_user" not in issue_blob
    assert "super_secret_pwd" not in issue_blob
    assert "secret_db" not in issue_blob
    assert url not in issue_blob


def test_make_safe_db_key_hardening():
    # Valid PostgreSQL and IPv6
    key = monitor.make_safe_db_key("postgresql://user:pass@[2001:db8::1]:5432/my_db")
    assert key == "[2001:db8::1]:5432/my_db"

    # SQLite must raise ValueError, NEVER produce fake localhost:5432 key
    with pytest.raises(ValueError) as exc_info:
        monitor.make_safe_db_key("sqlite+aiosqlite:///./darimiru_bot.db")
    assert "Cannot generate safe DB key" in str(exc_info.value)
    assert "localhost:5432" not in str(exc_info.value)

    # Malformed PostgreSQL must raise ValueError
    with pytest.raises(ValueError) as exc_info:
        monitor.make_safe_db_key("postgresql://localhost:invalid/my_db")
    assert "invalid port" in str(exc_info.value)


def test_group_apps_by_db_filtering_and_shared_db():
    apps = [
        {"name": "tg_bot", "db_url": "postgresql://u:p@localhost:5432/shared_db"},
        {"name": "max_bot", "db_url": "postgresql+asyncpg://u:p@localhost:5432/shared_db"},
        {"name": "darimiru_bot", "db_url": "sqlite+aiosqlite:///./darimiru_bot.db"},
        {"name": "broken_bot", "db_url": "postgresql+psycopg://u:p@localhost:5432/other_db"},
    ]
    issues = []
    groups = monitor.group_apps_by_db(apps, malformed_issues=issues)

    # Only shared_db is grouped
    assert len(groups) == 1
    assert "localhost:5432/shared_db" in groups
    assert len(groups["localhost:5432/shared_db"]) == 2
    assert groups["localhost:5432/shared_db"][0]["name"] == "tg_bot"
    assert groups["localhost:5432/shared_db"][1]["name"] == "max_bot"

    # Normalized DSN was attached to the apps in the group
    assert groups["localhost:5432/shared_db"][0]["normalized_db_url"] == "postgresql://u:p@localhost:5432/shared_db"
    assert groups["localhost:5432/shared_db"][1]["normalized_db_url"] == "postgresql://u:p@localhost:5432/shared_db"

    # darimiru_bot produces no issue
    assert not any(app == "darimiru_bot" for app, _ in issues)

    # broken_bot produces sanitized issue
    assert any(app == "broken_bot" and "unsupported PostgreSQL driver scheme" in msg[0] for app, msg in issues)


@pytest.mark.asyncio
async def test_mixed_execution_in_check_stuck_dialogues(monkeypatch):
    connected_dsns = []

    class FakeConn:
        async def close(self): pass

    async def fake_connect(dsn, timeout):
        connected_dsns.append(dsn)
        return FakeConn()

    async def fake_mode(c): return "reset"
    async def fake_episodes(*args, **kwargs): return []
    async def fake_max(c): return set()

    monkeypatch.setattr("asyncpg.connect", fake_connect)
    monkeypatch.setattr(monitor, "get_effective_memory_mode", fake_mode)
    monkeypatch.setattr(monitor, "fetch_stuck_dialogue_episodes", fake_episodes)
    monkeypatch.setattr(monitor, "get_suppressed_max_user_ids", fake_max)

    apps = [
        {"name": "tg_valid", "db_url": "postgresql+asyncpg://u:p@localhost:5432/valid_db", "token": "t", "owner_ids": [1]},
        {"name": "darimiru_bot", "db_url": "sqlite+aiosqlite:///./darimiru_bot.db", "token": "t", "owner_ids": [1]},
        {"name": "broken_bot", "db_url": "postgresql+psycopg://u:p@localhost:5432/broken_db", "token": "t", "owner_ids": [1]},
    ]

    all_issues = []
    state = {}
    alerts = await monitor.check_stuck_dialogues(apps, state, all_issues)
    assert alerts == 0

    # Prove only valid PostgreSQL called asyncpg.connect
    assert len(connected_dsns) == 1
    assert connected_dsns[0] == "postgresql://u:p@localhost:5432/valid_db"

    # Prove darimiru_bot created no B1-F issue and no asyncpg call
    assert not any(name == "darimiru_bot" for name, _ in all_issues)

    # Prove broken_bot created exactly sanitized issue
    broken_issues = [msgs for name, msgs in all_issues if name == "broken_bot"]
    assert len(broken_issues) == 1
    assert "unsupported PostgreSQL driver scheme" in broken_issues[0][0]

    # Prove no incident entries created for darimiru_bot or broken_bot
    assert len(state["stuck_dialogues"]) == 0


@pytest.mark.asyncio
async def test_asyncpg_connect_receives_normalized_dsn_actual_flow(monkeypatch):
    connected_dsns = []

    class FakeConn:
        async def close(self): pass

    async def fake_connect(dsn, timeout):
        connected_dsns.append(dsn)
        return FakeConn()

    monkeypatch.setattr("asyncpg.connect", fake_connect)
    monkeypatch.setattr(monitor, "get_effective_memory_mode", lambda c: asyncio.sleep(0, result="reset"))
    monkeypatch.setattr(monitor, "fetch_stuck_dialogue_episodes", lambda *args, **kwargs: asyncio.sleep(0, result=[]))
    monkeypatch.setattr(monitor, "get_suppressed_max_user_ids", lambda c: asyncio.sleep(0, result=set()))

    # 1. postgresql+asyncpg://
    apps1 = [{"name": "bot1", "db_url": "postgresql+asyncpg://usr:pwd@localhost:5432/db1", "token": "t", "owner_ids": [1]}]
    await monitor.check_stuck_dialogues(apps1, {}, [])
    assert len(connected_dsns) == 1
    assert connected_dsns[0] == "postgresql://usr:pwd@localhost:5432/db1"

    # 2. mixed-case POSTGRESQL+ASYNCPG://
    apps2 = [{"name": "bot2", "db_url": "POSTGRESQL+ASYNCPG://usr:pwd@localhost:5432/db2", "token": "t", "owner_ids": [1]}]
    await monitor.check_stuck_dialogues(apps2, {}, [])
    assert len(connected_dsns) == 2
    assert connected_dsns[1] == "postgresql://usr:pwd@localhost:5432/db2"


@pytest.mark.asyncio
async def test_unsupported_pg_driver_never_reaches_asyncpg(monkeypatch):
    connected = False

    async def fake_connect(dsn, timeout):
        nonlocal connected
        connected = True
        return None

    monkeypatch.setattr("asyncpg.connect", fake_connect)

    apps = [{"name": "bot_psycopg", "db_url": "postgresql+psycopg://usr:pwd@localhost:5432/db", "token": "t", "owner_ids": [1]}]
    all_issues = []
    state = {}
    await monitor.check_stuck_dialogues(apps, state, all_issues)

    assert connected is False
    assert any(name == "bot_psycopg" and "unsupported PostgreSQL driver scheme" in msgs[0] for name, msgs in all_issues)


@pytest.mark.asyncio
async def test_b1f_connection_path_does_not_call_make_dsn(monkeypatch):
    def boom(url):
        raise RuntimeError("make_dsn should not be called by valid B1-F connection path!")

    monkeypatch.setattr(monitor, "make_dsn", boom)

    connected_dsns = []

    class FakeConn:
        async def close(self): pass

    async def fake_connect(dsn, timeout):
        connected_dsns.append(dsn)
        return FakeConn()

    monkeypatch.setattr("asyncpg.connect", fake_connect)
    monkeypatch.setattr(monitor, "get_effective_memory_mode", lambda c: asyncio.sleep(0, result="reset"))
    monkeypatch.setattr(monitor, "fetch_stuck_dialogue_episodes", lambda *args, **kwargs: asyncio.sleep(0, result=[]))
    monkeypatch.setattr(monitor, "get_suppressed_max_user_ids", lambda c: asyncio.sleep(0, result=set()))

    apps = [{"name": "bot1", "db_url": "postgresql+asyncpg://usr:pwd@localhost:5432/db1", "token": "t", "owner_ids": [1]}]
    await monitor.check_stuck_dialogues(apps, {}, [])
    assert len(connected_dsns) == 1
    assert connected_dsns[0] == "postgresql://usr:pwd@localhost:5432/db1"


# ============================================================================
# B1-F.2: Freshness Window & Repeat Cooldown Tests
# ============================================================================

def test_b1_f2_default_constants():
    """Verify default freshness horizon is 24 hours and repeat cooldown is 0 (disabled)."""
    assert monitor.DEFAULT_STUCK_MAX_AGE_HOURS == 24
    assert monitor.DEFAULT_STUCK_REPEAT_SECONDS == 0
    assert monitor.STUCK_MAX_AGE_HOURS == 24
    assert monitor.STUCK_REPEAT_SECONDS == 0


@pytest.mark.asyncio
async def test_b1_f2_freshness_window_evaluation_on_last_unanswered_at(monkeypatch):
    """
    Verify freshness window is evaluated strictly on last_unanswered_at:
    - 23h-old last_unanswered_at -> is_within_max_age=True (even if first_unanswered_at is 30h old)
    - 25h-old last_unanswered_at -> is_within_max_age=False
    """
    now_utc = monitor.datetime.now(monitor.timezone.utc).replace(tzinfo=None)

    class FakeConn:
        async def close(self): pass
        async def fetch(self, sql, *args):
            return [
                # Case 1: first message 30h ago, last message 23h ago -> within 24h horizon!
                {
                    "user_id": 101,
                    "dialogue_id": 1,
                    "current_topic_id": None,
                    "unanswered_count": 2,
                    "first_unanswered_id": 1,
                    "last_unanswered_id": 2,
                    "first_unanswered_at": now_utc - monitor.timedelta(hours=30),
                    "last_unanswered_at": now_utc - monitor.timedelta(hours=23),
                    "is_grace_elapsed": True,
                },
                # Case 2: last message 25h ago -> older than 24h horizon!
                {
                    "user_id": 102,
                    "dialogue_id": 2,
                    "current_topic_id": None,
                    "unanswered_count": 2,
                    "first_unanswered_id": 3,
                    "last_unanswered_id": 4,
                    "first_unanswered_at": now_utc - monitor.timedelta(hours=26),
                    "last_unanswered_at": now_utc - monitor.timedelta(hours=25),
                    "is_grace_elapsed": True,
                },
            ]

    fake_conn = FakeConn()
    # Calls fetch_stuck_dialogue_episodes using default max_age_hours (24)
    episodes = await monitor.fetch_stuck_dialogue_episodes(fake_conn, "reset")

    assert len(episodes) == 2
    ep1 = next(e for e in episodes if e["user_id"] == 101)
    ep2 = next(e for e in episodes if e["user_id"] == 102)

    assert ep1["is_within_max_age"] is True
    assert ep2["is_within_max_age"] is False


@pytest.mark.asyncio
async def test_b1_f2_over_horizon_retains_active_identity_and_preserves_state(monkeypatch):
    """
    Verify that an episode whose last_unanswered_at is older than the 24h horizon:
    1. Remains present in active_identities.
    2. Does NOT trigger an alert (not alert-eligible).
    3. Does NOT cause its existing state entry to be deleted.
    """
    now_utc = monitor.datetime.now(monitor.timezone.utc).replace(tzinfo=None)
    now_ts = int(monitor.time.time())
    inc_key = "localhost:5432/test_db:201:1"

    state = {
        "stuck_dialogues": {
            inc_key: {
                "db_key": "localhost:5432/test_db",
                "user_id": 201,
                "dialogue_id": 1,
                "incident_scope_kind": "dialogue",
                "incident_topic_id": None,
                "first_alerted_at": now_ts - 200000,
                "last_alerted_at": now_ts - 200000,
                "last_count": 2,
                "first_id": 1,
                "last_id": 2,
            }
        }
    }
    apps = [{"name": "bot", "db_url": "postgresql://u:p@localhost:5432/test_db", "token": "t", "owner_ids": [1]}]

    # Episode has last unanswered message 35 hours ago (over 24h horizon)
    class FakeConn:
        async def close(self): pass
        async def fetch(self, sql, *args):
            return [
                {
                    "user_id": 201,
                    "dialogue_id": 1,
                    "current_topic_id": None,
                    "unanswered_count": 2,
                    "first_unanswered_id": 1,
                    "last_unanswered_id": 2,
                    "first_unanswered_at": now_utc - monitor.timedelta(hours=40),
                    "last_unanswered_at": now_utc - monitor.timedelta(hours=35),
                    "is_grace_elapsed": True,
                }
            ]

    monkeypatch.setattr("asyncpg.connect", lambda dsn, timeout: asyncio.sleep(0, result=FakeConn()))
    monkeypatch.setattr(monitor, "get_effective_memory_mode", lambda c: asyncio.sleep(0, result="reset"))
    monkeypatch.setattr(monitor, "get_suppressed_max_user_ids", lambda c: asyncio.sleep(0, result=set()))

    sent_alerts = []
    monkeypatch.setattr(monitor, "send_alert", lambda apps, text: asyncio.sleep(0, result=sent_alerts.append(text) or True))

    alerts_sent = await monitor.check_stuck_dialogues(apps, state, [])

    assert alerts_sent == 0
    assert len(sent_alerts) == 0
    # State entry must NOT be deleted
    assert inc_key in state["stuck_dialogues"]


@pytest.mark.asyncio
async def test_b1_f2_repeat_zero_single_alert_no_duplicate(monkeypatch):
    """
    Verify default repeat=0 sends exactly one alert for a continuous incident:
    - Run 1: alerts once, records last_alerted_at.
    - Run 2 (immediate): 0 duplicate alerts.
    - Run 3 (much later, e.g. 10 hours later): still 0 duplicate alerts.
    """
    now_utc = monitor.datetime.now(monitor.timezone.utc).replace(tzinfo=None)
    mock_episodes = [
        {
            "user_id": 301,
            "dialogue_id": 1,
            "current_topic_id": None,
            "incident_scope_kind": "dialogue",
            "incident_topic_id": None,
            "unanswered_count": 2,
            "first_unanswered_id": 10,
            "last_unanswered_id": 11,
            "first_unanswered_at": now_utc - monitor.timedelta(minutes=10),
            "last_unanswered_at": now_utc - monitor.timedelta(minutes=5),
            "is_grace_elapsed": True,
            "is_within_max_age": True,
        }
    ]

    class FakeConn:
        async def close(self): pass

    monkeypatch.setattr("asyncpg.connect", lambda dsn, timeout: asyncio.sleep(0, result=FakeConn()))
    monkeypatch.setattr(monitor, "get_effective_memory_mode", lambda c: asyncio.sleep(0, result="reset"))
    monkeypatch.setattr(monitor, "fetch_stuck_dialogue_episodes", lambda *args, **kwargs: asyncio.sleep(0, result=mock_episodes))
    monkeypatch.setattr(monitor, "get_suppressed_max_user_ids", lambda c: asyncio.sleep(0, result=set()))

    sent_alerts = []
    monkeypatch.setattr(monitor, "send_alert", lambda apps, text: asyncio.sleep(0, result=sent_alerts.append(text) or True))

    apps = [{"name": "bot", "db_url": "postgresql://u:p@localhost:5432/test_db", "token": "t", "owner_ids": [1]}]
    state = {}

    # Run 1: Fresh incident -> alerts once
    alerts1 = await monitor.check_stuck_dialogues(apps, state, [])
    assert alerts1 == 1
    assert len(sent_alerts) == 1
    inc_key = "localhost:5432/test_db:301:1"
    assert inc_key in state["stuck_dialogues"]
    first_alert_ts = state["stuck_dialogues"][inc_key]["last_alerted_at"]

    # Run 2: Immediate next run -> 0 alerts
    sent_alerts.clear()
    alerts2 = await monitor.check_stuck_dialogues(apps, state, [])
    assert alerts2 == 0
    assert len(sent_alerts) == 0

    # Run 3: Simulating 10 hours later with default repeat=0 -> still 0 alerts
    state["stuck_dialogues"][inc_key]["last_alerted_at"] = first_alert_ts - 36000
    sent_alerts.clear()
    alerts3 = await monitor.check_stuck_dialogues(apps, state, [])
    assert alerts3 == 0
    assert len(sent_alerts) == 0


@pytest.mark.asyncio
async def test_b1_f2_explicit_positive_repeat_interval(monkeypatch):
    """
    Verify explicit STUCK_REPEAT_SECONDS > 0:
    - Suppressed before interval expires.
    - Re-alerts after interval expires.
    """
    monkeypatch.setattr(monitor, "STUCK_REPEAT_SECONDS", 3600)  # 1 hour
    now_utc = monitor.datetime.now(monitor.timezone.utc).replace(tzinfo=None)
    mock_episodes = [
        {
            "user_id": 401,
            "dialogue_id": 1,
            "current_topic_id": None,
            "incident_scope_kind": "dialogue",
            "incident_topic_id": None,
            "unanswered_count": 2,
            "first_unanswered_id": 10,
            "last_unanswered_id": 11,
            "first_unanswered_at": now_utc - monitor.timedelta(minutes=10),
            "last_unanswered_at": now_utc - monitor.timedelta(minutes=5),
            "is_grace_elapsed": True,
            "is_within_max_age": True,
        }
    ]

    class FakeConn:
        async def close(self): pass

    monkeypatch.setattr("asyncpg.connect", lambda dsn, timeout: asyncio.sleep(0, result=FakeConn()))
    monkeypatch.setattr(monitor, "get_effective_memory_mode", lambda c: asyncio.sleep(0, result="reset"))
    monkeypatch.setattr(monitor, "fetch_stuck_dialogue_episodes", lambda *args, **kwargs: asyncio.sleep(0, result=mock_episodes))
    monkeypatch.setattr(monitor, "get_suppressed_max_user_ids", lambda c: asyncio.sleep(0, result=set()))

    sent_alerts = []
    monkeypatch.setattr(monitor, "send_alert", lambda apps, text: asyncio.sleep(0, result=sent_alerts.append(text) or True))

    apps = [{"name": "bot", "db_url": "postgresql://u:p@localhost:5432/test_db", "token": "t", "owner_ids": [1]}]
    now_ts = int(monitor.time.time())
    inc_key = "localhost:5432/test_db:401:1"

    # Case A: last alerted 30 minutes ago (< 1h) -> suppressed
    state = {
        "stuck_dialogues": {
            inc_key: {
                "db_key": "localhost:5432/test_db",
                "user_id": 401,
                "dialogue_id": 1,
                "incident_scope_kind": "dialogue",
                "incident_topic_id": None,
                "last_alerted_at": now_ts - 1800,
            }
        }
    }
    alerts_suppressed = await monitor.check_stuck_dialogues(apps, state, [])
    assert alerts_suppressed == 0
    assert len(sent_alerts) == 0

    # Case B: last alerted 61 minutes ago (> 1h) -> re-alerts!
    state["stuck_dialogues"][inc_key]["last_alerted_at"] = now_ts - 3660
    alerts_repeated = await monitor.check_stuck_dialogues(apps, state, [])
    assert alerts_repeated == 1
    assert len(sent_alerts) == 1


@pytest.mark.asyncio
async def test_b1_f2_failed_delivery_does_not_consume_incident(monkeypatch):
    """
    Verify that if send_alert returns False (delivery failure),
    the incident state is NOT committed with last_alerted_at, so the next run can retry.
    """
    now_utc = monitor.datetime.now(monitor.timezone.utc).replace(tzinfo=None)
    mock_episodes = [
        {
            "user_id": 501,
            "dialogue_id": 1,
            "current_topic_id": None,
            "incident_scope_kind": "dialogue",
            "incident_topic_id": None,
            "unanswered_count": 2,
            "first_unanswered_id": 10,
            "last_unanswered_id": 11,
            "first_unanswered_at": now_utc - monitor.timedelta(minutes=10),
            "last_unanswered_at": now_utc - monitor.timedelta(minutes=5),
            "is_grace_elapsed": True,
            "is_within_max_age": True,
        }
    ]

    class FakeConn:
        async def close(self): pass

    monkeypatch.setattr("asyncpg.connect", lambda dsn, timeout: asyncio.sleep(0, result=FakeConn()))
    monkeypatch.setattr(monitor, "get_effective_memory_mode", lambda c: asyncio.sleep(0, result="reset"))
    monkeypatch.setattr(monitor, "fetch_stuck_dialogue_episodes", lambda *args, **kwargs: asyncio.sleep(0, result=mock_episodes))
    monkeypatch.setattr(monitor, "get_suppressed_max_user_ids", lambda c: asyncio.sleep(0, result=set()))

    # send_alert fails
    monkeypatch.setattr(monitor, "send_alert", lambda apps, text: asyncio.sleep(0, result=False))

    apps = [{"name": "bot", "db_url": "postgresql://u:p@localhost:5432/test_db", "token": "t", "owner_ids": [1]}]
    state = {}

    alerts = await monitor.check_stuck_dialogues(apps, state, [])
    assert alerts == 0
    inc_key = "localhost:5432/test_db:501:1"
    assert inc_key not in state.get("stuck_dialogues", {})


@pytest.mark.asyncio
async def test_b1_f2_recovery_cleanup_and_re_alert(monkeypatch):
    """
    Verify:
    1. Genuine recovery (episode drops out of active_identities) removes the state entry.
    2. A genuinely new episode occurring later for the same dialogue alerts again.
    """
    now_ts = int(monitor.time.time())
    inc_key = "localhost:5432/test_db:601:1"
    state = {
        "stuck_dialogues": {
            inc_key: {
                "db_key": "localhost:5432/test_db",
                "user_id": 601,
                "dialogue_id": 1,
                "incident_scope_kind": "dialogue",
                "incident_topic_id": None,
                "last_alerted_at": now_ts - 500,
            }
        }
    }

    class FakeConn:
        async def close(self): pass

    monkeypatch.setattr("asyncpg.connect", lambda dsn, timeout: asyncio.sleep(0, result=FakeConn()))
    monkeypatch.setattr(monitor, "get_effective_memory_mode", lambda c: asyncio.sleep(0, result="reset"))
    monkeypatch.setattr(monitor, "get_suppressed_max_user_ids", lambda c: asyncio.sleep(0, result=set()))

    sent_alerts = []
    monkeypatch.setattr(monitor, "send_alert", lambda apps, text: asyncio.sleep(0, result=sent_alerts.append(text) or True))
    apps = [{"name": "bot", "db_url": "postgresql://u:p@localhost:5432/test_db", "token": "t", "owner_ids": [1]}]

    # Phase 1: Episode resolved -> returns []
    monkeypatch.setattr(monitor, "fetch_stuck_dialogue_episodes", lambda *args, **kwargs: asyncio.sleep(0, result=[]))
    await monitor.check_stuck_dialogues(apps, state, [])
    # State entry must be deleted
    assert inc_key not in state["stuck_dialogues"]

    # Phase 2: A new stuck episode later appears in same dialogue
    now_utc = monitor.datetime.now(monitor.timezone.utc).replace(tzinfo=None)
    new_mock_episodes = [
        {
            "user_id": 601,
            "dialogue_id": 1,
            "current_topic_id": None,
            "incident_scope_kind": "dialogue",
            "incident_topic_id": None,
            "unanswered_count": 2,
            "first_unanswered_id": 100,
            "last_unanswered_id": 101,
            "first_unanswered_at": now_utc - monitor.timedelta(minutes=5),
            "last_unanswered_at": now_utc - monitor.timedelta(minutes=4),
            "is_grace_elapsed": True,
            "is_within_max_age": True,
        }
    ]
    monkeypatch.setattr(monitor, "fetch_stuck_dialogue_episodes", lambda *args, **kwargs: asyncio.sleep(0, result=new_mock_episodes))
    alerts = await monitor.check_stuck_dialogues(apps, state, [])
    assert alerts == 1
    assert len(sent_alerts) == 1
    assert inc_key in state["stuck_dialogues"]


@pytest.mark.asyncio
async def test_b1_f2_state_loss_blast_radius_containment(monkeypatch):
    """
    Verify blast radius containment after state loss (empty state):
    - Stale 10-day-old incident: suppressed by 24h max age -> ZERO alerts.
    - Fresh 2-hour-old incident: alerted once.
    """
    now_utc = monitor.datetime.now(monitor.timezone.utc).replace(tzinfo=None)
    mixed_episodes = [
        # Stale 10-day-old incident (like production MAX users)
        {
            "user_id": 701,
            "dialogue_id": 1,
            "current_topic_id": None,
            "incident_scope_kind": "dialogue",
            "incident_topic_id": None,
            "unanswered_count": 2,
            "first_unanswered_id": 1,
            "last_unanswered_id": 2,
            "first_unanswered_at": now_utc - monitor.timedelta(days=11),
            "last_unanswered_at": now_utc - monitor.timedelta(days=10),
            "is_grace_elapsed": True,
            "is_within_max_age": False,  # > 24h
        },
        # Fresh 2-hour-old incident
        {
            "user_id": 702,
            "dialogue_id": 1,
            "current_topic_id": None,
            "incident_scope_kind": "dialogue",
            "incident_topic_id": None,
            "unanswered_count": 2,
            "first_unanswered_id": 10,
            "last_unanswered_id": 11,
            "first_unanswered_at": now_utc - monitor.timedelta(hours=2, minutes=5),
            "last_unanswered_at": now_utc - monitor.timedelta(hours=2),
            "is_grace_elapsed": True,
            "is_within_max_age": True,  # <= 24h
        },
    ]

    class FakeConn:
        async def close(self): pass

    monkeypatch.setattr("asyncpg.connect", lambda dsn, timeout: asyncio.sleep(0, result=FakeConn()))
    monkeypatch.setattr(monitor, "get_effective_memory_mode", lambda c: asyncio.sleep(0, result="reset"))
    monkeypatch.setattr(monitor, "fetch_stuck_dialogue_episodes", lambda *args, **kwargs: asyncio.sleep(0, result=mixed_episodes))
    monkeypatch.setattr(monitor, "get_suppressed_max_user_ids", lambda c: asyncio.sleep(0, result=set()))

    sent_alerts = []
    monkeypatch.setattr(monitor, "send_alert", lambda apps, text: asyncio.sleep(0, result=sent_alerts.append(text) or True))

    apps = [{"name": "bot", "db_url": "postgresql://u:p@localhost:5432/test_db", "token": "t", "owner_ids": [1]}]
    empty_state = {}

    alerts = await monitor.check_stuck_dialogues(apps, empty_state, [])

    # Exactly 1 alert: for fresh user 702; stale user 701 is strictly suppressed!
    assert alerts == 1
    assert len(sent_alerts) == 1
    assert "702" in sent_alerts[0]
    assert "701" not in sent_alerts[0]


# ==============================================================================
# False Alarm Remediation Unit Tests
# ==============================================================================


def test_get_bot_apps_excludes_fulltest_by_default(monkeypatch):
    fake_procs = [
        {
            "name": "tg_autobusbusbot_new",
            "pm2_env": {"BOT_TOKEN": "token_autobus", "DATABASE_URL": "postgresql://localhost/autobus"},
        },
        {
            "name": "psy5d_fulltest",
            "pm2_env": {"BOT_TOKEN": "token_fulltest", "DATABASE_URL": "postgresql://localhost/psy5d_fulltest"},
        },
        {
            "name": "tg_kontentzavod322bot_fulltest",
            "pm2_env": {"BOT_TOKEN": "token_kz", "DATABASE_URL": "postgresql://localhost/kz"},
        },
    ]
    monkeypatch.setattr(monitor, "run_pm2_jlist", lambda: fake_procs)
    monkeypatch.delenv("PSYCHOBOTS_MONITOR_INCLUDE_FULLTEST", raising=False)

    apps = monitor.get_bot_apps()
    names = [a["name"] for a in apps]
    assert names == ["tg_autobusbusbot_new"]


def test_get_bot_apps_includes_fulltest_when_requested(monkeypatch):
    fake_procs = [
        {
            "name": "tg_autobusbusbot_new",
            "pm2_env": {"BOT_TOKEN": "token_autobus", "DATABASE_URL": "postgresql://localhost/autobus"},
        },
        {
            "name": "psy5d_fulltest",
            "pm2_env": {"BOT_TOKEN": "token_fulltest", "DATABASE_URL": "postgresql://localhost/psy5d_fulltest"},
        },
    ]
    monkeypatch.setattr(monitor, "run_pm2_jlist", lambda: fake_procs)

    # Opt-in via flag
    apps_flag = monitor.get_bot_apps(include_fulltest=True)
    assert len(apps_flag) == 2

    # Opt-in via env
    monkeypatch.setenv("PSYCHOBOTS_MONITOR_INCLUDE_FULLTEST", "1")
    apps_env = monitor.get_bot_apps()
    assert len(apps_env) == 2


@pytest.mark.asyncio
async def test_check_sqlite_db_valid(tmp_path):
    import sqlite3

    db_file = tmp_path / "darimiru_bot.db"
    conn = sqlite3.connect(db_file)
    conn.execute("CREATE TABLE users (id INTEGER PRIMARY KEY, telegram_id BIGINT)")
    conn.execute("INSERT INTO users VALUES (1, 123456)")
    conn.commit()
    conn.close()

    app = {
        "name": "darimiru_bot",
        "db_url": f"sqlite+aiosqlite:///{db_file}",
        "cwd": str(tmp_path),
    }

    issues = await monitor.check_db_schema(app)
    assert issues == []


@pytest.mark.asyncio
async def test_check_sqlite_db_missing_file(tmp_path):
    missing_file = tmp_path / "non_existent.db"
    app = {
        "name": "darimiru_bot",
        "db_url": f"sqlite+aiosqlite:///{missing_file}",
        "cwd": str(tmp_path),
    }

    issues = await monitor.check_db_schema(app)
    assert len(issues) == 1
    assert "SQLite database file not found" in issues[0]


@pytest.mark.asyncio
async def test_payment_webhook_check_no_double_prefix():
    requested_urls = []

    class MockResponse:
        status = 400

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, traceback):
            return False

    class MockSession:
        def get(self, url, **kwargs):
            requested_urls.append(url)
            return MockResponse()

    # Darimiru: base already has /vpnbot
    app_darimiru = {
        "webhook_base_url": "https://darimiru.ru/vpnbot",
        "webhook_path_prefix": "/vpnbot",
    }
    issues = await monitor.check_payment_webhooks(app_darimiru, MockSession())
    assert issues == []
    assert requested_urls == ["https://darimiru.ru/vpnbot/webhooks/robokassa/result"]

    # Standard bot: base is domain + port
    requested_urls.clear()
    app_standard = {
        "webhook_base_url": "https://bots.psysoldatov.ru:8443",
        "webhook_path_prefix": "bot1",
    }
    issues2 = await monitor.check_payment_webhooks(app_standard, MockSession())
    assert issues2 == []
    assert requested_urls == ["https://bots.psysoldatov.ru:8443/bot1/webhooks/robokassa/result"]


def test_extract_log_error_summaries_formats_tracebacks():
    log_sample = """
2026-11-08 01:45:52,196 | ERROR | automation_events | Automation send_message failed: event=47 handler=1
Traceback (most recent call last):
  File "/root/telegram_bots/newbots/automation_events.py", line 392, in process_pending_events
    await _execute_action(action_session, bot, fresh_event, handler, fresh_action, fresh_user)
  File "/root/telegram_bots/newbots/automation_events.py", line 213, in _execute_action
    raise RuntimeError("; ".join(errors))
RuntimeError: 979514796: Telegram server says - Bad Request: chat not found
2026-11-08 01:46:00,100 | INFO | app | regular log line
"""
    summaries = monitor.extract_log_error_summaries(log_sample)
    assert len(summaries) >= 1
    # Traceback should be summarized with exception type & filename/line
    tb_summary = [s for s in summaries if "RuntimeError" in s][0]
    assert "RuntimeError: 979514796: Telegram server says - Bad Request: chat not found" in tb_summary
    assert "automation_events.py:213" in tb_summary


@pytest.mark.asyncio
async def test_nl_check_default_excludes_decommissioned_ports(monkeypatch):
    checked_ports = []

    async def record_port(host, port, label):
        checked_ports.append((host, port, label))
        return None

    class Response:
        status = 200

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, traceback):
            return False

    class Session:
        def get(self, url, **kwargs):
            return Response()

    monkeypatch.setattr(monitor, "check_tcp_port", record_port)
    monkeypatch.setattr(monitor, "NL_CHECK_ENABLED", True)
    monkeypatch.setenv("TELEGRAM_PROXY", "http://185.70.185.209:3128")

    issues = await monitor.check_nl_infrastructure(Session())
    assert issues == []
    # By default, only active ports (Proxy 3128, Marzban 62050, MTProto 4430) are checked
    assert {port for _, port, _ in checked_ports} == {3128, 4430, 62050}


# ==============================================================================
# Telegram Network Glitch Grouping, Deduplication, and System Diagnostics Routing Tests
# ==============================================================================


def test_system_diagnostic_recipients_strictly_autobus_admins(monkeypatch):
    monkeypatch.setenv("PSYCHOBOTS_ALERT_BOT_PM2_NAME", "tg_autobusbusbot_new")
    monkeypatch.delenv("PSYCHOBOTS_ALERT_RECIPIENTS", raising=False)

    apps = [
        {
            "name": "tg_autobusbusbot_new",
            "owner_ids": [272982544, 806750628, 979514796],
        },
        {
            "name": "tg_yourself_way_bot_new",
            "owner_ids": [979514796, 272982544, 806750628, 1372041348],
        },
        {
            "name": "tg_alena322bot_new",
            "owner_ids": [999999],
        },
    ]

    recipients = monitor.get_system_diagnostic_recipients(apps)

    # Must contain ONLY Autobus owners, excluding known inaccessible IDs and other bots
    assert recipients == [272982544, 806750628]
    assert 979514796 not in recipients
    assert 1372041348 not in recipients
    assert 999999 not in recipients


def test_system_diagnostic_recipients_env_override(monkeypatch):
    monkeypatch.setenv("PSYCHOBOTS_ALERT_RECIPIENTS", "555, 777")
    recipients = monitor.get_system_diagnostic_recipients([])
    assert recipients == [555, 777]


@pytest.mark.asyncio
async def test_send_alert_strictly_delivers_to_autobus_admins(monkeypatch):
    monkeypatch.setenv("PSYCHOBOTS_ALERT_BOT_PM2_NAME", "tg_autobusbusbot_new")
    monkeypatch.delenv("PSYCHOBOTS_ALERT_RECIPIENTS", raising=False)

    apps = [
        {
            "name": "tg_autobusbusbot_new",
            "token": "tok_autobus",
            "owner_ids": [272982544, 806750628, 979514796],
            "telegram_proxy": "http://127.0.0.1:3128",
        },
        {
            "name": "tg_yourself_way_bot_new",
            "token": "tok_yw",
            "owner_ids": [1372041348],
            "telegram_proxy": "http://127.0.0.1:3128",
        },
    ]

    delivered_chats = []

    class FakeResponse:
        status = 200
        async def json(self, **kwargs):
            return {"ok": True}
        async def __aenter__(self):
            return self
        async def __aexit__(self, *args):
            pass

    class FakeSession:
        def __init__(self, **kwargs):
            pass
        async def __aenter__(self):
            return self
        async def __aexit__(self, *args):
            pass
        def post(self, url, json=None, **kwargs):
            assert "bottok_autobus" in url
            delivered_chats.append(json.get("chat_id"))
            return FakeResponse()

    monkeypatch.setattr(monitor.aiohttp, "ClientSession", FakeSession)

    res = await monitor.send_alert(apps, "Test Alert")
    assert res is True
    assert sorted(delivered_chats) == [272982544, 806750628]
    assert 979514796 not in delivered_chats
    assert 1372041348 not in delivered_chats


@pytest.mark.asyncio
async def test_check_telegram_quick_retry_recovers_from_transient_502(monkeypatch):
    call_count = 0

    class FakeResponse:
        def __init__(self, status, data):
            self.status = status
            self._data = data
        async def json(self, **kwargs):
            return self._data
        async def __aenter__(self):
            return self
        async def __aexit__(self, *args):
            pass

    class FakeSession:
        def get(self, url, **kwargs):
            nonlocal call_count
            call_count += 1
            if "getMe" in url:
                if call_count == 1:
                    return FakeResponse(502, {"ok": False, "description": "Bad Gateway"})
                return FakeResponse(200, {"ok": True, "result": {"id": 123}})
            if "getWebhookInfo" in url:
                return FakeResponse(200, {"ok": True, "result": {"url": ""}})
            return FakeResponse(200, {"ok": True})

    app = {
        "token": "tok",
        "delivery_mode": "polling",
        "telegram_proxy": "http://127.0.0.1:3128",
    }

    issues = await monitor.check_telegram(app, FakeSession())
    assert issues == []
    assert call_count == 3  # getMe (502) -> retry getMe (200) -> getWebhookInfo


@pytest.mark.asyncio
async def test_shared_network_incident_mass_timeouts_grouped_into_single_alert(monkeypatch, tmp_path):
    lock_file = str(tmp_path / "lock.lock")
    state_file = str(tmp_path / "state.json")
    monkeypatch.setenv("PSYCHOBOTS_MONITOR_LOCK_FILE", lock_file)
    monkeypatch.setenv("PSYCHOBOTS_MONITOR_STATE", state_file)
    monkeypatch.setenv("PSYCHOBOTS_ALERT_BOT_PM2_NAME", "bot_0")

    # 16 Telegram bots
    apps = [
        {
            "name": f"bot_{i}",
            "status": "online",
            "token": f"tok_{i}",
            "owner_ids": [100],
            "telegram_proxy": "http://127.0.0.1:3128",
        }
        for i in range(16)
    ]
    monkeypatch.setattr(monitor, "get_bot_apps", lambda: apps)

    async def fake_empty_async(*args, **kwargs): return []
    monkeypatch.setattr(monitor, "check_db_schema", fake_empty_async)
    monkeypatch.setattr(monitor, "check_payment_webhooks", fake_empty_async)
    monkeypatch.setattr(monitor, "check_nl_infrastructure", fake_empty_async)
    monkeypatch.setattr(monitor, "check_stuck_dialogues", fake_empty_async)

    # All 16 bots fail getMe with TimeoutError
    async def fake_failing_telegram(app, http):
        return ["Telegram getMe failed: TimeoutError: "]
    monkeypatch.setattr(monitor, "check_telegram", fake_failing_telegram)
    monkeypatch.setattr(monitor, "read_new_log_errors", lambda *args, **kwargs: [])

    sent_alerts = []
    async def fake_send_alert(a, text):
        sent_alerts.append(text)
        return True
    monkeypatch.setattr(monitor, "send_alert", fake_send_alert)

    # Run 1: Should send EXACTLY ONE grouped alert
    exit_code = await monitor.run_check(False)
    assert exit_code == 1
    assert len(sent_alerts) == 1

    alert = sent_alerts[0]
    assert "Общий сетевой инцидент Telegram API / Прокси" in alert
    assert "Затронуто ботов: 16 из 16" in alert
    assert "Статус прокси: настроен" in alert
    assert "Request timeout error" in alert or "Timeout" in alert
    # Crucially, it must NOT have 16 separate <b>bot_i</b> sections
    for i in range(16):
        assert f"\n<b>bot_{i}</b>" not in alert

    state = monitor.load_state(state_file)
    assert monitor.INCIDENT_SHARED_NETWORK in state.get("active_incidents", {})
    assert len(state["active_incidents"][monitor.INCIDENT_SHARED_NETWORK]["affected_bots"]) == 16


@pytest.mark.asyncio
async def test_shared_network_incident_502_bad_gateway_and_deduplication(monkeypatch, tmp_path):
    lock_file = str(tmp_path / "lock.lock")
    state_file = str(tmp_path / "state.json")
    monkeypatch.setenv("PSYCHOBOTS_MONITOR_LOCK_FILE", lock_file)
    monkeypatch.setenv("PSYCHOBOTS_MONITOR_STATE", state_file)
    monkeypatch.setenv("PSYCHOBOTS_ALERT_BOT_PM2_NAME", "bot_0")

    apps = [
        {
            "name": f"bot_{i}",
            "status": "online",
            "token": f"tok_{i}",
            "owner_ids": [100],
            "telegram_proxy": "http://127.0.0.1:3128",
        }
        for i in range(16)
    ]
    monkeypatch.setattr(monitor, "get_bot_apps", lambda: apps)

    async def fake_empty_async(*args, **kwargs): return []
    monkeypatch.setattr(monitor, "check_db_schema", fake_empty_async)
    monkeypatch.setattr(monitor, "check_payment_webhooks", fake_empty_async)
    monkeypatch.setattr(monitor, "check_nl_infrastructure", fake_empty_async)
    monkeypatch.setattr(monitor, "check_stuck_dialogues", fake_empty_async)

    # Run 1: 16 bots have 502 Bad Gateway
    async def fake_502_telegram(app, http):
        return ["Telegram getMe failed: HTTP 502 {'ok': False, 'error_code': 502, 'description': 'Bad Gateway'}"]
    monkeypatch.setattr(monitor, "check_telegram", fake_502_telegram)
    monkeypatch.setattr(monitor, "read_new_log_errors", lambda *args, **kwargs: [])

    sent_alerts = []
    async def fake_send_alert(a, text):
        sent_alerts.append(text)
        return True
    monkeypatch.setattr(monitor, "send_alert", fake_send_alert)

    exit_code_1 = await monitor.run_check(False)
    assert exit_code_1 == 1
    assert len(sent_alerts) == 1
    assert "Telegram HTTP 502 (Bad Gateway)" in sent_alerts[0]

    # Run 2: Partial recovery (13 bots recover, 3 bots still have polling log errors from tail)
    monkeypatch.setattr(monitor, "check_telegram", fake_empty_async)

    def mock_log_errors(app, state, include_existing):
        if app["name"] in ("bot_0", "bot_1", "bot_2"):
            return ["Logs: polling fetch error: TelegramServerError: Telegram server says - Bad Gateway"]
        return []
    monkeypatch.setattr(monitor, "read_new_log_errors", mock_log_errors)

    exit_code_2 = await monitor.run_check(False)
    assert exit_code_2 == 1
    # Deduplication check: NO repeat alert should be sent during the cooldown window!
    assert len(sent_alerts) == 1

    # Run 3: Full recovery! All 16 bots healthy.
    monkeypatch.setattr(monitor, "read_new_log_errors", lambda *args, **kwargs: [])

    exit_code_3 = await monitor.run_check(False)
    assert exit_code_3 == 0  # Clean run
    # Recovery alert must be sent!
    assert len(sent_alerts) == 2
    recovery_alert = sent_alerts[1]
    assert "Восстановление: Telegram API / Прокси в норме" in recovery_alert
    assert "Связь с Telegram восстановлена" in recovery_alert

    # Incident must be cleared from state
    state = monitor.load_state(state_file)
    assert monitor.INCIDENT_SHARED_NETWORK not in state.get("active_incidents", {})

    # Run 4: Subsequent run remains clean, no extra alerts
    exit_code_4 = await monitor.run_check(False)
    assert exit_code_4 == 0
    assert len(sent_alerts) == 2


@pytest.mark.asyncio
async def test_shared_network_prolonged_outage_repeats_after_cooldown(monkeypatch, tmp_path):
    lock_file = str(tmp_path / "lock.lock")
    state_file = str(tmp_path / "state.json")
    monkeypatch.setenv("PSYCHOBOTS_MONITOR_LOCK_FILE", lock_file)
    monkeypatch.setenv("PSYCHOBOTS_MONITOR_STATE", state_file)
    monkeypatch.setenv("PSYCHOBOTS_MONITOR_NETWORK_REPEAT_SECONDS", "300")

    apps = [
        {"name": "bot_a", "status": "online", "token": "tok_a", "owner_ids": [100]},
        {"name": "bot_b", "status": "online", "token": "tok_b", "owner_ids": [100]},
    ]
    monkeypatch.setattr(monitor, "get_bot_apps", lambda: apps)

    async def fake_empty_async(*args, **kwargs): return []
    monkeypatch.setattr(monitor, "check_db_schema", fake_empty_async)
    monkeypatch.setattr(monitor, "check_payment_webhooks", fake_empty_async)
    monkeypatch.setattr(monitor, "check_nl_infrastructure", fake_empty_async)
    monkeypatch.setattr(monitor, "check_stuck_dialogues", fake_empty_async)
    monkeypatch.setattr(monitor, "read_new_log_errors", lambda *args, **kwargs: [])

    async def fake_timeout_telegram(app, http):
        return ["Telegram getMe failed: TimeoutError: "]
    monkeypatch.setattr(monitor, "check_telegram", fake_timeout_telegram)

    sent_alerts = []
    async def fake_send_alert(a, text):
        sent_alerts.append(text)
        return True
    monkeypatch.setattr(monitor, "send_alert", fake_send_alert)

    # Run 1: Initial alert
    await monitor.run_check(False)
    assert len(sent_alerts) == 1

    # Simulate 400 seconds passing (> 300 cooldown)
    state = monitor.load_state(state_file)
    inc = state["active_incidents"][monitor.INCIDENT_SHARED_NETWORK]
    inc["last_alerted"] = inc["last_alerted"] - 400
    monitor.save_state(state, state_file)

    # Run 2: Prolonged outage repeat alert must fire!
    await monitor.run_check(False)
    assert len(sent_alerts) == 2


@pytest.mark.asyncio
async def test_transient_single_bot_polling_error_ignored_when_getme_ok(monkeypatch, tmp_path):
    lock_file = str(tmp_path / "lock.lock")
    state_file = str(tmp_path / "state.json")
    monkeypatch.setenv("PSYCHOBOTS_MONITOR_LOCK_FILE", lock_file)
    monkeypatch.setenv("PSYCHOBOTS_MONITOR_STATE", state_file)

    apps = [
        {"name": "bot_1", "status": "online", "token": "tok_1", "owner_ids": [100]},
        {"name": "bot_2", "status": "online", "token": "tok_2", "owner_ids": [100]},
    ]
    monkeypatch.setattr(monitor, "get_bot_apps", lambda: apps)

    async def fake_empty_async(*args, **kwargs): return []
    monkeypatch.setattr(monitor, "check_db_schema", fake_empty_async)
    monkeypatch.setattr(monitor, "check_telegram", fake_empty_async)  # getMe succeeded!
    monkeypatch.setattr(monitor, "check_payment_webhooks", fake_empty_async)
    monkeypatch.setattr(monitor, "check_nl_infrastructure", fake_empty_async)
    monkeypatch.setattr(monitor, "check_stuck_dialogues", fake_empty_async)

    # Only 1 bot had a single transient polling error in log, but getMe is OK
    def mock_log_errors(app, state, include_existing):
        if app["name"] == "bot_1":
            return ["Logs: polling fetch error: Request timeout error"]
        return []
    monkeypatch.setattr(monitor, "read_new_log_errors", mock_log_errors)

    sent_alerts = []
    async def fake_send_alert(a, text):
        sent_alerts.append(text)
        return True
    monkeypatch.setattr(monitor, "send_alert", fake_send_alert)

    exit_code = await monitor.run_check(False)
    assert exit_code == 0
    assert len(sent_alerts) == 0


@pytest.mark.asyncio
async def test_persistent_failure_single_bot_alerts_as_individual_issue(monkeypatch, tmp_path):
    lock_file = str(tmp_path / "lock.lock")
    state_file = str(tmp_path / "state.json")
    monkeypatch.setenv("PSYCHOBOTS_MONITOR_LOCK_FILE", lock_file)
    monkeypatch.setenv("PSYCHOBOTS_MONITOR_STATE", state_file)

    apps = [
        {"name": "bot_1", "status": "online", "token": "tok_1", "owner_ids": [100]},
        {"name": "bot_2", "status": "online", "token": "tok_2", "owner_ids": [100]},
    ]
    monkeypatch.setattr(monitor, "get_bot_apps", lambda: apps)

    async def fake_empty_async(*args, **kwargs): return []
    monkeypatch.setattr(monitor, "check_db_schema", fake_empty_async)
    monkeypatch.setattr(monitor, "check_telegram", fake_empty_async)
    monkeypatch.setattr(monitor, "check_payment_webhooks", fake_empty_async)
    monkeypatch.setattr(monitor, "check_nl_infrastructure", fake_empty_async)
    monkeypatch.setattr(monitor, "check_stuck_dialogues", fake_empty_async)

    # 1 bot has >= 3 polling fetch errors (persistent)
    def mock_log_errors(app, state, include_existing):
        if app["name"] == "bot_1":
            return ["Logs: 5 polling fetch errors since last check"]
        return []
    monkeypatch.setattr(monitor, "read_new_log_errors", mock_log_errors)

    sent_alerts = []
    async def fake_send_alert(a, text):
        sent_alerts.append(text)
        return True
    monkeypatch.setattr(monitor, "send_alert", fake_send_alert)

    exit_code = await monitor.run_check(False)
    assert exit_code == 1
    assert len(sent_alerts) == 1
    # Alert is for bot_1 individually, NOT shared network
    assert "<b>bot_1</b>" in sent_alerts[0]
    assert "Общий сетевой инцидент" not in sent_alerts[0]


def test_proxy_status_summary_diagnostics(monkeypatch):
    monkeypatch.delenv("TELEGRAM_PROXY", raising=False)
    # 1. No proxy configured
    assert monitor.get_proxy_status_summary([]) == "TELEGRAM_PROXY не настроен"

    # 2. Configured in app, proxy_ok=None (not checked / unknown)
    apps = [{"name": "bot_1", "telegram_proxy": "http://127.0.0.1:3128"}]
    assert monitor.get_proxy_status_summary(apps, proxy_ok=None) == "настроен (http://127.0.0.1:3128)"

    # 3. Configured, proxy_ok=True (verified available)
    monkeypatch.setenv("TELEGRAM_PROXY", "http://proxy.example.com:8080")
    assert monitor.get_proxy_status_summary([], proxy_ok=True) == "настроен, доступен (http://proxy.example.com:8080)"

    # 4. Configured, proxy_ok=False (connection failure)
    assert monitor.get_proxy_status_summary([], proxy_ok=False) == "сбой подключения (http://proxy.example.com:8080)"


def test_is_telegram_network_issue_distinguishes_auth_errors():
    # Auth errors must NEVER be classified as network issues
    assert not monitor.is_telegram_network_issue("Telegram getMe failed: HTTP 401 {'ok': False, 'description': 'Unauthorized'}")
    assert not monitor.is_telegram_network_issue("Telegram getMe failed: HTTP 403 {'ok': False, 'description': 'Forbidden'}")
    assert not monitor.is_telegram_network_issue("Telegram getMe failed: Unauthorized")
    assert not monitor.is_telegram_network_issue("Telegram getMe failed: Forbidden")
    assert not monitor.is_telegram_network_issue("Telegram getMe failed: invalid token provided")

    # Non-network HTTP errors must not be classified as network issues
    assert not monitor.is_telegram_network_issue("Telegram getMe failed: HTTP 400 Bad Request")
    assert not monitor.is_telegram_network_issue("Telegram getMe failed: HTTP 404 Not Found")

    # Real network issues
    assert monitor.is_telegram_network_issue("Telegram getMe failed: HTTP 502 Bad Gateway")
    assert monitor.is_telegram_network_issue("Telegram getMe failed: HTTP 500 Internal Server Error")
    assert monitor.is_telegram_network_issue("Telegram getMe failed: HTTP 503 Service Unavailable")
    assert monitor.is_telegram_network_issue("Telegram getMe failed: HTTP 429 Flood Control")
    assert monitor.is_telegram_network_issue("Telegram getMe failed: TimeoutError: ")
    assert monitor.is_telegram_network_issue("Telegram getMe failed: ClientConnectorError: Cannot connect to host")
    assert monitor.is_telegram_network_issue("Telegram getMe failed: ServerDisconnectedError")
    assert monitor.is_telegram_network_issue("Logs: polling fetch error: Request timeout error")
    assert monitor.is_telegram_network_issue("Proxy: Telegram check returned HTTP 502")


@pytest.mark.asyncio
async def test_single_bot_repeated_polling_errors_across_cycles(monkeypatch, tmp_path):
    lock_file = str(tmp_path / "lock.lock")
    state_file = str(tmp_path / "state.json")
    monkeypatch.setenv("PSYCHOBOTS_MONITOR_LOCK_FILE", lock_file)
    monkeypatch.setenv("PSYCHOBOTS_MONITOR_STATE", state_file)

    apps = [
        {"name": "bot_1", "status": "online", "token": "tok_1", "owner_ids": [100]},
        {"name": "bot_2", "status": "online", "token": "tok_2", "owner_ids": [100]},
    ]
    monkeypatch.setattr(monitor, "get_bot_apps", lambda: apps)

    async def fake_empty_async(*args, **kwargs): return []
    monkeypatch.setattr(monitor, "check_db_schema", fake_empty_async)
    monkeypatch.setattr(monitor, "check_telegram", fake_empty_async)  # getMe OK
    monkeypatch.setattr(monitor, "check_payment_webhooks", fake_empty_async)
    monkeypatch.setattr(monitor, "check_nl_infrastructure", fake_empty_async)
    monkeypatch.setattr(monitor, "check_stuck_dialogues", fake_empty_async)

    bot_1_log_errors = ["Logs: polling fetch error: Request timeout error"]

    def mock_log_errors(app, state, include_existing):
        if app["name"] == "bot_1":
            return list(bot_1_log_errors)
        return []
    monkeypatch.setattr(monitor, "read_new_log_errors", mock_log_errors)

    sent_alerts = []
    async def fake_send_alert(a, text):
        sent_alerts.append(text)
        return True
    monkeypatch.setattr(monitor, "send_alert", fake_send_alert)

    # Cycle 1: Single transient polling error, getMe is OK -> suppressed!
    exit_code_1 = await monitor.run_check(False)
    assert exit_code_1 == 0
    assert len(sent_alerts) == 0
    state = monitor.load_state(state_file)
    assert state["polling_failure_counts"].get("bot_1") == 1

    # Cycle 2: Repeated polling error on next cycle -> NOT suppressed! Alert sent!
    exit_code_2 = await monitor.run_check(False)
    assert exit_code_2 == 1
    assert len(sent_alerts) == 1
    assert "<b>bot_1</b>" in sent_alerts[0]
    assert "Logs: polling fetch error:" in sent_alerts[0]
    assert "Общий сетевой инцидент" not in sent_alerts[0]
    state = monitor.load_state(state_file)
    assert state["polling_failure_counts"].get("bot_1") == 2

    # Cycle 3: Bot recovers (no errors) -> counter reset
    bot_1_log_errors.clear()
    exit_code_3 = await monitor.run_check(False)
    assert exit_code_3 == 0
    state = monitor.load_state(state_file)
    assert "bot_1" not in state["polling_failure_counts"]


@pytest.mark.asyncio
async def test_active_network_incident_new_db_error_does_not_unfurl_16_bots(monkeypatch, tmp_path):
    lock_file = str(tmp_path / "lock.lock")
    state_file = str(tmp_path / "state.json")
    monkeypatch.setenv("PSYCHOBOTS_MONITOR_LOCK_FILE", lock_file)
    monkeypatch.setenv("PSYCHOBOTS_MONITOR_STATE", state_file)
    monkeypatch.setenv("PSYCHOBOTS_ALERT_BOT_PM2_NAME", "bot_0")

    apps = [
        {
            "name": f"bot_{i}",
            "status": "online",
            "token": f"tok_{i}",
            "owner_ids": [100],
            "telegram_proxy": "http://127.0.0.1:3128",
        }
        for i in range(16)
    ]
    apps.append({
        "name": "bot_db",
        "status": "online",
        "token": "tok_db",
        "owner_ids": [100],
        "telegram_proxy": "http://127.0.0.1:3128",
    })
    monkeypatch.setattr(monitor, "get_bot_apps", lambda: apps)

    async def fake_empty_async(*args, **kwargs): return []
    monkeypatch.setattr(monitor, "check_payment_webhooks", fake_empty_async)
    monkeypatch.setattr(monitor, "check_nl_infrastructure", fake_empty_async)
    monkeypatch.setattr(monitor, "check_stuck_dialogues", fake_empty_async)
    monkeypatch.setattr(monitor, "read_new_log_errors", lambda *args, **kwargs: [])

    # 16 bots have 502 Bad Gateway
    async def fake_check_telegram(app, http):
        if app["name"] != "bot_db":
            return ["Telegram getMe failed: HTTP 502 {'ok': False, 'error_code': 502, 'description': 'Bad Gateway'}"]
        return []
    monkeypatch.setattr(monitor, "check_telegram", fake_check_telegram)

    db_issues_map = {}
    async def fake_check_db(app):
        return db_issues_map.get(app["name"], [])
    monkeypatch.setattr(monitor, "check_db_schema", fake_check_db)

    sent_alerts = []
    async def fake_send_alert(a, text):
        sent_alerts.append(text)
        return True
    monkeypatch.setattr(monitor, "send_alert", fake_send_alert)

    # Cycle 1: Network incident fires initial shared alert
    exit_code_1 = await monitor.run_check(False)
    assert exit_code_1 == 1
    assert len(sent_alerts) == 1
    assert "Общий сетевой инцидент Telegram API / Прокси" in sent_alerts[0]
    sent_alerts.clear()

    # Cycle 2: Network outage still ongoing (on cooldown), but bot_db now has a DB crash!
    db_issues_map["bot_db"] = ["DB: connection/query failed: ConnectionRefusedError: Connection refused"]

    exit_code_2 = await monitor.run_check(False)
    assert exit_code_2 == 1
    assert len(sent_alerts) == 1
    alert = sent_alerts[0]

    # Must contain the new DB error
    assert "<b>bot_db</b>" in alert
    assert "DB: connection/query failed" in alert

    # Crucially: network summary must NOT repeat (cooldown), and the 16 bots must NOT be unfurled!
    assert "Общий сетевой инцидент Telegram API / Прокси" not in alert
    for i in range(16):
        assert f"<b>bot_{i}</b>" not in alert


@pytest.mark.asyncio
async def test_alert_delivery_failure_retries_and_defers_cooldown(monkeypatch, tmp_path):
    lock_file = str(tmp_path / "lock.lock")
    state_file = str(tmp_path / "state.json")
    monkeypatch.setenv("PSYCHOBOTS_MONITOR_LOCK_FILE", lock_file)
    monkeypatch.setenv("PSYCHOBOTS_MONITOR_STATE", state_file)
    monkeypatch.setenv("PSYCHOBOTS_ALERT_BOT_PM2_NAME", "bot_0")

    apps = [
        {"name": f"bot_{i}", "status": "online", "token": f"tok_{i}", "owner_ids": [100]}
        for i in range(16)
    ]
    monkeypatch.setattr(monitor, "get_bot_apps", lambda: apps)

    async def fake_empty_async(*args, **kwargs): return []
    monkeypatch.setattr(monitor, "check_db_schema", fake_empty_async)
    monkeypatch.setattr(monitor, "check_payment_webhooks", fake_empty_async)
    monkeypatch.setattr(monitor, "check_nl_infrastructure", fake_empty_async)
    monkeypatch.setattr(monitor, "check_stuck_dialogues", fake_empty_async)
    monkeypatch.setattr(monitor, "read_new_log_errors", lambda *args, **kwargs: [])

    async def fake_failing_telegram(app, http):
        return ["Telegram getMe failed: TimeoutError: "]
    monkeypatch.setattr(monitor, "check_telegram", fake_failing_telegram)

    send_calls = []
    send_result = False

    async def mock_send(a, text, **kwargs):
        send_calls.append(text)
        return send_result

    monkeypatch.setattr(monitor, "send_alert", mock_send)

    # Run 1: send_alert returns False (delivery failure)
    send_result = False
    exit_code_1 = await monitor.run_check(False)
    assert exit_code_1 == 1
    assert len(send_calls) == 1

    state = monitor.load_state(state_file)
    assert monitor.INCIDENT_SHARED_NETWORK in state["active_incidents"]
    inc = state["active_incidents"][monitor.INCIDENT_SHARED_NETWORK]
    # Cooldown has NOT started because delivery failed!
    assert inc.get("last_alerted", 0) == 0
    # Notification is saved as pending
    assert "issue" in state.get("pending_notifications", {})

    # Run 2: send_alert now succeeds
    send_calls.clear()
    send_result = True
    exit_code_2 = await monitor.run_check(False)
    assert exit_code_2 == 1
    assert len(send_calls) == 1

    state = monitor.load_state(state_file)
    inc = state["active_incidents"][monitor.INCIDENT_SHARED_NETWORK]
    # Delivery confirmed: last_alerted set to now, cooldown starts!
    assert inc.get("last_alerted", 0) > 0
    # Pending notification cleared
    assert "issue" not in state.get("pending_notifications", {})

    # Run 3: Issue still ongoing, but cooldown is active -> send_alert NOT called!
    send_calls.clear()
    exit_code_3 = await monitor.run_check(False)
    assert exit_code_3 == 1
    assert len(send_calls) == 0  # Suppressed by cooldown!


@pytest.mark.asyncio
async def test_recovery_delivery_failure_retries_and_does_not_drop_incident(monkeypatch, tmp_path):
    lock_file = str(tmp_path / "lock.lock")
    state_file = str(tmp_path / "state.json")
    monkeypatch.setenv("PSYCHOBOTS_MONITOR_LOCK_FILE", lock_file)
    monkeypatch.setenv("PSYCHOBOTS_MONITOR_STATE", state_file)
    monkeypatch.setenv("PSYCHOBOTS_ALERT_BOT_PM2_NAME", "bot_0")

    apps = [
        {"name": f"bot_{i}", "status": "online", "token": f"tok_{i}", "owner_ids": [100]}
        for i in range(16)
    ]
    monkeypatch.setattr(monitor, "get_bot_apps", lambda: apps)

    async def fake_empty_async(*args, **kwargs): return []
    monkeypatch.setattr(monitor, "check_db_schema", fake_empty_async)
    monkeypatch.setattr(monitor, "check_payment_webhooks", fake_empty_async)
    monkeypatch.setattr(monitor, "check_nl_infrastructure", fake_empty_async)
    monkeypatch.setattr(monitor, "check_stuck_dialogues", fake_empty_async)
    monkeypatch.setattr(monitor, "check_telegram", fake_empty_async)
    monkeypatch.setattr(monitor, "read_new_log_errors", lambda *args, **kwargs: [])

    # Pre-populate active incident in state
    state = monitor.load_state(state_file)
    now = int(monitor.time.time())
    state["active_incidents"][monitor.INCIDENT_SHARED_NETWORK] = {
        "first_seen": now - 300,
        "last_seen": now - 60,
        "last_alerted": now - 300,
        "alert_count": 1,
        "affected_bots": [f"bot_{i}" for i in range(16)],
        "summary": "HTTP 502",
    }
    monitor.save_state(state, state_file)

    send_calls = []
    send_result = False

    async def mock_send(a, text, **kwargs):
        send_calls.append(text)
        return send_result

    monkeypatch.setattr(monitor, "send_alert", mock_send)

    # Run 1: Network recovered, but send_alert for recovery returns False!
    send_result = False
    exit_code_1 = await monitor.run_check(False)
    assert exit_code_1 == 0
    assert len(send_calls) == 1
    assert "Связь с Telegram восстановлена" in send_calls[0]

    state = monitor.load_state(state_file)
    # Incident MUST NOT be dropped until recovery is confirmed!
    assert monitor.INCIDENT_SHARED_NETWORK in state.get("active_incidents", {})
    assert "recovery" in state.get("pending_notifications", {})

    # Run 2: send_alert now succeeds
    send_calls.clear()
    send_result = True
    exit_code_2 = await monitor.run_check(False)
    assert exit_code_2 == 0
    assert len(send_calls) == 1
    assert "Связь с Telegram восстановлена" in send_calls[0]

    state = monitor.load_state(state_file)
    # Now incident and recovery pending are cleanly removed
    assert monitor.INCIDENT_SHARED_NETWORK not in state.get("active_incidents", {})
    assert "recovery" not in state.get("pending_notifications", {})

    # Run 3: Clean state, no more recovery alerts
    send_calls.clear()
    exit_code_3 = await monitor.run_check(False)
    assert exit_code_3 == 0
    assert len(send_calls) == 0


@pytest.mark.asyncio
async def test_partial_recipient_failure_does_not_hide_undelivered_and_prevents_duplicate(monkeypatch):
    monkeypatch.delenv("PSYCHOBOTS_ALERT_RECIPIENTS", raising=False)
    apps = [
        {
            "name": "tg_autobusbusbot_new",
            "token": "tok_autobus",
            "owner_ids": [272982544, 806750628],
        }
    ]

    attempt = 1
    requested_chat_ids = []

    class FakeResponse:
        def __init__(self, status, ok):
            self.status = status
            self._ok = ok
        async def json(self, **kwargs):
            return {"ok": self._ok}
        async def __aenter__(self): return self
        async def __aexit__(self, *args): pass

    class FakeSession:
        def __init__(self, **kwargs): pass
        async def __aenter__(self): return self
        async def __aexit__(self, *args): pass
        def post(self, url, json=None, **kwargs):
            chat_id = json.get("chat_id")
            requested_chat_ids.append(chat_id)
            if attempt == 1:
                # First admin succeeds, second admin fails with 500
                if chat_id == 272982544:
                    return FakeResponse(200, True)
                return FakeResponse(500, False)
            else:
                # On retry, succeeds
                return FakeResponse(200, True)

    monkeypatch.setattr(monitor.aiohttp, "ClientSession", FakeSession)

    delivered_recipients = set()

    # Attempt 1: One admin fails
    attempt = 1
    res1 = await monitor.send_alert(apps, "Test Alert", delivered_recipients=delivered_recipients)
    # Failure to admin 2 MUST NOT be hidden!
    assert res1 is False
    assert delivered_recipients == {272982544}
    assert requested_chat_ids == [272982544, 806750628]

    # Attempt 2: Retry with delivered_recipients
    attempt = 2
    requested_chat_ids.clear()
    res2 = await monitor.send_alert(apps, "Test Alert", delivered_recipients=delivered_recipients)
    # Admin 1 was NOT called again (prevent duplicate!); only admin 2 was called!
    assert requested_chat_ids == [806750628]
    assert res2 is True
    assert delivered_recipients == {272982544, 806750628}


@pytest.mark.asyncio
async def test_partial_delivery_and_subsequent_db_error_does_not_overwrite_and_tracks_both(monkeypatch, tmp_path):
    lock_file = str(tmp_path / "lock.lock")
    state_file = str(tmp_path / "state.json")
    monkeypatch.setenv("PSYCHOBOTS_MONITOR_LOCK_FILE", lock_file)
    monkeypatch.setenv("PSYCHOBOTS_MONITOR_STATE", state_file)
    monkeypatch.setenv("PSYCHOBOTS_ALERT_BOT_PM2_NAME", "tg_autobusbusbot_new")
    monkeypatch.delenv("PSYCHOBOTS_ALERT_RECIPIENTS", raising=False)

    apps = [
        {
            "name": "tg_autobusbusbot_new",
            "token": "tok_autobus",
            "owner_ids": [272982544, 806750628],
            "status": "online",
        },
        {
            "name": "bot_network_issue",
            "token": "tok_net",
            "owner_ids": [100],
            "status": "online",
        },
        {
            "name": "bot_db",
            "token": "tok_db",
            "owner_ids": [100],
            "status": "online",
        },
    ]
    monkeypatch.setattr(monitor, "get_bot_apps", lambda: apps)

    async def fake_empty_async(*args, **kwargs): return []
    monkeypatch.setattr(monitor, "check_payment_webhooks", fake_empty_async)
    monkeypatch.setattr(monitor, "check_nl_infrastructure", fake_empty_async)
    monkeypatch.setattr(monitor, "check_stuck_dialogues", fake_empty_async)
    monkeypatch.setattr(monitor, "read_new_log_errors", lambda *args, **kwargs: [])

    # Network issue on bots
    async def fake_check_telegram(app, http):
        if app["name"] in ("tg_autobusbusbot_new", "bot_network_issue"):
            return ["Telegram getMe failed: HTTP 502 {'ok': False, 'error_code': 502, 'description': 'Bad Gateway'}"]
        return []
    monkeypatch.setattr(monitor, "check_telegram", fake_check_telegram)

    db_issues = {}
    async def fake_check_db(app):
        return db_issues.get(app["name"], [])
    monkeypatch.setattr(monitor, "check_db_schema", fake_check_db)

    cycle = 1
    received_by_chat = {272982544: [], 806750628: []}

    async def tracking_send_alert(a, text, recipients=None, delivered_recipients=None):
        target = recipients or monitor.get_system_diagnostic_recipients(a)
        already = set(delivered_recipients) if delivered_recipients is not None else set()
        to_send = [r for r in target if r not in already]

        all_ok = True
        for chat_id in to_send:
            if cycle == 1 and chat_id == 806750628:
                all_ok = False
                continue
            received_by_chat[chat_id].append(text)
            if delivered_recipients is not None:
                delivered_recipients.add(chat_id)
        current = delivered_recipients or set()
        return all_ok and set(target).issubset(current)

    monkeypatch.setattr(monitor, "send_alert", tracking_send_alert)

    # Run 1: Network alert is sent, but only 272982544 receives it
    cycle = 1
    exit_code_1 = await monitor.run_check(False)
    assert exit_code_1 == 1

    state = monitor.load_state(state_file)
    assert "issue" in state["pending_notifications"]
    assert state["pending_notifications"]["issue"]["delivered_recipients"] == [272982544]

    # Run 2: bot_db now develops a new independent DB error!
    cycle = 2
    db_issues["bot_db"] = ["DB: connection/query failed: ConnectionRefusedError: Connection refused"]

    exit_code_2 = await monitor.run_check(False)
    assert exit_code_2 == 1

    # Verify:
    # 1. Initial alert text in pending_notifications was NOT overwritten while partially delivered!
    # 2. 806750628 received the initial network alert (which 272982544 already got in cycle 1, no duplicate).
    # 3. BOTH 272982544 and 806750628 received the new DB error alert!
    assert len(received_by_chat[272982544]) == 2
    assert "Общий сетевой инцидент" in received_by_chat[272982544][0]
    assert "bot_db" in received_by_chat[272982544][1]

    assert len(received_by_chat[806750628]) == 2
    assert "Общий сетевой инцидент" in received_by_chat[806750628][0]
    assert "bot_db" in received_by_chat[806750628][1]

    state = monitor.load_state(state_file)
    assert len(state.get("pending_notifications", {})) == 0


@pytest.mark.asyncio
async def test_recovery_never_overtakes_undelivered_incident_alert(monkeypatch, tmp_path):
    lock_file = str(tmp_path / "lock.lock")
    state_file = str(tmp_path / "state.json")
    monkeypatch.setenv("PSYCHOBOTS_MONITOR_LOCK_FILE", lock_file)
    monkeypatch.setenv("PSYCHOBOTS_MONITOR_STATE", state_file)
    monkeypatch.setenv("PSYCHOBOTS_ALERT_BOT_PM2_NAME", "bot_0")

    apps = [
        {"name": f"bot_{i}", "status": "online", "token": f"tok_{i}", "owner_ids": [100]}
        for i in range(16)
    ]
    monkeypatch.setattr(monitor, "get_bot_apps", lambda: apps)

    async def fake_empty_async(*args, **kwargs): return []
    monkeypatch.setattr(monitor, "check_db_schema", fake_empty_async)
    monkeypatch.setattr(monitor, "check_payment_webhooks", fake_empty_async)
    monkeypatch.setattr(monitor, "check_nl_infrastructure", fake_empty_async)
    monkeypatch.setattr(monitor, "check_stuck_dialogues", fake_empty_async)
    monkeypatch.setattr(monitor, "read_new_log_errors", lambda *args, **kwargs: [])

    # Run 1: Outage is active, but Telegram fails completely to send the initial alert
    async def fake_failing_telegram(app, http):
        return ["Telegram getMe failed: TimeoutError: "]
    monkeypatch.setattr(monitor, "check_telegram", fake_failing_telegram)

    send_calls = []
    can_send = False

    async def mock_send(a, text, **kwargs):
        if can_send:
            send_calls.append(text)
            return True
        return False

    monkeypatch.setattr(monitor, "send_alert", mock_send)

    can_send = False
    exit_code_1 = await monitor.run_check(False)
    assert exit_code_1 == 1

    state = monitor.load_state(state_file)
    assert monitor.INCIDENT_SHARED_NETWORK in state["active_incidents"]
    assert "issue" in state["pending_notifications"]
    saved_issue_text = state["pending_notifications"]["issue"]["text"]

    # Run 2: Network recovers (getMe succeeds), BUT Telegram delivery is STILL failing!
    monkeypatch.setattr(monitor, "check_telegram", fake_empty_async)
    can_send = False

    exit_code_2 = await monitor.run_check(False)
    assert exit_code_2 == 0

    state = monitor.load_state(state_file)
    # Incident MUST NOT be cleared, pending issue alert MUST NOT be lost,
    # and recovery MUST NOT have been delivered or overtaken the incident alert!
    assert monitor.INCIDENT_SHARED_NETWORK in state["active_incidents"]
    assert "issue" in state["pending_notifications"]
    assert state["pending_notifications"]["issue"]["text"] == saved_issue_text
    assert len(send_calls) == 0

    # Run 3: Telegram delivery is finally restored!
    can_send = True
    exit_code_3 = await monitor.run_check(False)
    assert exit_code_3 == 0

    # Must have delivered EXACTLY 2 messages in strict order:
    # 1. Incident alert
    # 2. Recovery alert
    assert len(send_calls) == 2
    assert "Общий сетевой инцидент" in send_calls[0]
    assert "Восстановление" in send_calls[1] or "Связь с Telegram восстановлена" in send_calls[1]

    state = monitor.load_state(state_file)
    assert monitor.INCIDENT_SHARED_NETWORK not in state.get("active_incidents", {})
    assert len(state.get("pending_notifications", {})) == 0


@pytest.mark.asyncio
async def test_invalid_proxy_config_fails_cleanly_without_direct_telegram_connection(monkeypatch, tmp_path):
    lock_file = str(tmp_path / "lock.lock")
    state_file = str(tmp_path / "state.json")
    monkeypatch.setenv("PSYCHOBOTS_MONITOR_LOCK_FILE", lock_file)
    monkeypatch.setenv("PSYCHOBOTS_MONITOR_STATE", state_file)
    # Set invalid proxy scheme
    monkeypatch.setenv("TELEGRAM_PROXY", "socks5://127.0.0.1:1080")

    apps = [
        {
            "name": "bot_1",
            "token": "tok_1",
            "status": "online",
            "owner_ids": [272982544],
            "telegram_proxy": "socks5://127.0.0.1:1080",
        }
    ]

    http_requests_made = []

    class FakeSession:
        def __init__(self, **kwargs): pass
        async def __aenter__(self): return self
        async def __aexit__(self, *args): pass
        def post(self, url, **kwargs):
            http_requests_made.append(url)
            raise AssertionError("HTTP request must NOT be attempted when proxy config is invalid!")

    monkeypatch.setattr(monitor.aiohttp, "ClientSession", FakeSession)

    # Calling send_alert directly must return False without attempting direct connection
    res = await monitor.send_alert(apps, "Test Alert")
    assert res is False
    assert len(http_requests_made) == 0

    # Calling run_check must save pending notification and not connect directly
    monkeypatch.setattr(monitor, "get_bot_apps", lambda: apps)
    async def fake_empty_async(*args, **kwargs): return []
    monkeypatch.setattr(monitor, "check_db_schema", fake_empty_async)
    monkeypatch.setattr(monitor, "check_payment_webhooks", fake_empty_async)
    monkeypatch.setattr(monitor, "check_nl_infrastructure", fake_empty_async)
    monkeypatch.setattr(monitor, "check_stuck_dialogues", fake_empty_async)
    monkeypatch.setattr(monitor, "read_new_log_errors", lambda *args, **kwargs: [])
    # 1 bot has issue
    async def fake_check_telegram(app, http):
        return ["Telegram getMe failed: TimeoutError: "]
    monkeypatch.setattr(monitor, "check_telegram", fake_check_telegram)

    exit_code = await monitor.run_check(False)
    assert exit_code == 1
    assert len(http_requests_made) == 0

    state = monitor.load_state(state_file)
    assert "issue" in state["pending_notifications"]


# ============================================================================
# Monitor Incident Deduplication and Stable Identity Tests
# ============================================================================

def test_monitor_normalize_issue_segment_dynamic_tokens():
    # 1. Timestamps
    s_ts = monitor._normalize_issue_segment("2026-03-30 14:15:00,123 error occurred at 12:30:45")
    assert "TIMESTAMP" in s_ts
    assert "TIME" in s_ts

    # 2. Update IDs
    assert monitor._normalize_issue_segment("Error while processing update 1001:") == "Error while processing update_id=N:"
    assert monitor._normalize_issue_segment("update_id=1002 failed") == "update_id=N failed"
    assert monitor._normalize_issue_segment("update id 1003 error") == "update_id=N error"
    assert monitor._normalize_issue_segment("update #1004") == "update_id=N"
    assert monitor._normalize_issue_segment("update_id: 1005") == "update_id=N"

    # 3. Bot IDs & names
    assert monitor._normalize_issue_segment("bot_id=123456 failed") == "bot_id=N failed"
    assert monitor._normalize_issue_segment("bot 12345678: failed") == "bot bot_id=N: failed"
    # Bot name like psychobot_1 or bot1 must not be stripped
    assert monitor._normalize_issue_segment("psychobot_1: status online") == "psychobot_1: status online"
    assert monitor._normalize_issue_segment("bot1: status online") == "bot1: status online"

    # 4. User / Chat / Message IDs
    assert monitor._normalize_issue_segment("user_id=98765 chat_id=54321 message_id=111") == "user_id=N chat_id=N message_id=N"

    # 5. Counts, retries, pointers
    assert monitor._normalize_issue_segment("5 polling fetch errors prompt_len=450 tryings=2 retry in 5 seconds at 0x7fff5fbff8c0") == (
        "N polling fetch errors prompt_len=N tryings=N retry in N seconds at 0xADDR"
    )


def test_monitor_signature_deduplication_update_ids_and_repeated_tail():
    state = {}
    issue_update1 = "psychobot_1: Logs: 2026-03-30 14:15:00 [ERROR] telegram.ext.Application: Error while processing update 1001: TelegramBadRequest: Bad Request: message is not modified"
    issue_update2 = "psychobot_1: Logs: 2026-03-30 14:20:00 [ERROR] telegram.ext.Application: Error while processing update 1002: TelegramBadRequest: Bad Request: message is not modified"

    # Different update IDs must produce identical normalized strings and signatures
    norm1 = monitor._normalize_issue_for_signature(issue_update1)
    norm2 = monitor._normalize_issue_for_signature(issue_update2)
    assert norm1 == norm2

    # Initial check: should alert
    assert monitor.should_alert([issue_update1], state) is True

    # Record delivery
    monitor.record_alert_delivered([issue_update1], state)

    # Subsequent check with update 1002 within 6 hours must be suppressed (cooldown)
    assert monitor.should_alert([issue_update2], state) is False

    # Repeated error lines in tail: 1 line vs 2 lines with different update IDs
    issue_repeated = (
        "psychobot_1: Logs: 2026-03-30 14:15:00 [ERROR] telegram.ext.Application: Error while processing update 1001: TelegramBadRequest: Bad Request: message is not modified | "
        "2026-03-30 14:20:00 [ERROR] telegram.ext.Application: Error while processing update 1002: TelegramBadRequest: Bad Request: message is not modified"
    )
    norm_repeated = monitor._normalize_issue_for_signature(issue_repeated)
    assert norm_repeated == norm1
    assert monitor.should_alert([issue_repeated], state) is False

    # After 6 hours (REPEAT_ALERT_SECONDS + 1), should alert again
    # Simulate time jump
    for sig in state.get("alerts", {}):
        state["alerts"][sig] -= (monitor.REPEAT_ALERT_SECONDS + 1)
    assert monitor.should_alert([issue_update2], state) is True


def test_monitor_signature_distinct_errors_alert_independently():
    state = {}
    # Telegram error 1: message is not modified
    err1 = "psychobot_1: Logs: 2026-03-30 14:15:00 [ERROR] update 1001: TelegramBadRequest: Bad Request: message is not modified"
    # Telegram error 2: chat not found
    err2 = "psychobot_1: Logs: 2026-03-30 14:15:00 [ERROR] update 1001: TelegramBadRequest: Bad Request: chat not found"
    # PM2 error
    err_pm2 = "psychobot_1: PM2: status is stopped"
    # DB error
    err_db = "psychobot_1: DB: table users is missing"
    # Auth error
    err_auth = "psychobot_1: Logs: HTTP 401 Unauthorized: token invalid"

    norm1 = monitor._normalize_issue_for_signature(err1)
    norm2 = monitor._normalize_issue_for_signature(err2)
    norm_pm2 = monitor._normalize_issue_for_signature(err_pm2)
    norm_db = monitor._normalize_issue_for_signature(err_db)
    norm_auth = monitor._normalize_issue_for_signature(err_auth)

    # All normalized signatures must be mutually distinct
    all_norms = [norm1, norm2, norm_pm2, norm_db, norm_auth]
    assert len(set(all_norms)) == len(all_norms)

    # Delivering err1 must NOT suppress err2, PM2, DB, or auth
    monitor.record_alert_delivered([err1], state)
    assert monitor.should_alert([err1], state) is False
    assert monitor.should_alert([err2], state) is True
    assert monitor.should_alert([err_pm2], state) is True
    assert monitor.should_alert([err_db], state) is True
    assert monitor.should_alert([err_auth], state) is True


@pytest.mark.asyncio
async def test_monitor_run_check_deduplication_and_partial_delivery_e2e(tmp_path, monkeypatch):
    lock_file = str(tmp_path / "lock.lock")
    state_file = str(tmp_path / "state.json")
    monkeypatch.setenv("PSYCHOBOTS_MONITOR_LOCK_FILE", lock_file)
    monkeypatch.setenv("PSYCHOBOTS_MONITOR_STATE", state_file)

    apps = [
        {
            "name": "psychobot_1",
            "token": "tok_1",
            "status": "online",
            "owner_ids": [1001, 1002],
        }
    ]
    monkeypatch.setattr(monitor, "get_bot_apps", lambda: apps)

    async def fake_empty_async(*args, **kwargs): return []
    monkeypatch.setattr(monitor, "check_db_schema", fake_empty_async)
    monkeypatch.setattr(monitor, "check_payment_webhooks", fake_empty_async)
    monkeypatch.setattr(monitor, "check_nl_infrastructure", fake_empty_async)
    monkeypatch.setattr(monitor, "check_stuck_dialogues", fake_empty_async)
    monkeypatch.setattr(monitor, "check_telegram", fake_empty_async)

    # Track send_alert calls
    alerts_sent_calls = []

    # Check 1: Return log error with update 1001
    log_err_1 = ["2026-03-30 14:15:00 [ERROR] telegram.ext.Application: Error while processing update 1001: TelegramBadRequest: Bad Request: message is not modified"]
    monkeypatch.setattr(monitor, "read_new_log_errors", lambda *a, **k: ["Logs: " + log_err_1[0]])

    async def fake_send_alert(apps, text, recipients=None, delivered_recipients=None):
        alerts_sent_calls.append({"text": text, "recipients": list(recipients or [])})
        if delivered_recipients is not None:
            for r in (recipients or []):
                delivered_recipients.add(r)
        return True

    monkeypatch.setattr(monitor, "send_alert", fake_send_alert)

    # Run check 1 -> issue alerted
    exit_code_1 = await monitor.run_check(False)
    assert exit_code_1 == 1
    assert len(alerts_sent_calls) == 1
    assert "update 1001" in alerts_sent_calls[0]["text"]

    # Verify state saved alert delivered
    state = monitor.load_state(state_file)
    assert len(state.get("alerts", {})) == 1

    # Check 2: Same error with update 1002 -> suppressed by cooldown!
    log_err_2 = ["2026-03-30 14:20:00 [ERROR] telegram.ext.Application: Error while processing update 1002: TelegramBadRequest: Bad Request: message is not modified"]
    monkeypatch.setattr(monitor, "read_new_log_errors", lambda *a, **k: ["Logs: " + log_err_2[0]])

    exit_code_2 = await monitor.run_check(False)
    # exit_code is still 1 because issue was detected in logs, but NO alert was sent to Telegram
    assert exit_code_2 == 1
    assert len(alerts_sent_calls) == 1  # No new alert call!

    # Check 3: Truly different error -> alert IS sent!
    log_err_3 = ["2026-03-30 14:25:00 [ERROR] telegram.ext.Application: Error while processing update 1003: TelegramBadRequest: Bad Request: chat not found"]
    monkeypatch.setattr(monitor, "read_new_log_errors", lambda *a, **k: ["Logs: " + log_err_3[0]])

    exit_code_3 = await monitor.run_check(False)
    assert exit_code_3 == 1
    assert len(alerts_sent_calls) == 2  # New alert sent!
    assert "chat not found" in alerts_sent_calls[1]["text"]

    # Check 4: Partial delivery recovery test
    # Configure fake_send_alert to fail for recipient 1002 on first try
    partial_calls = []

    async def fake_partial_send_alert(apps, text, recipients=None, delivered_recipients=None):
        partial_calls.append({"text": text, "recipients": list(recipients or []), "already": list(delivered_recipients or [])})
        if delivered_recipients is not None:
            # Deliver to 1001 only, simulate failure for 1002
            delivered_recipients.add(1001)
        return False  # Not all delivered

    monkeypatch.setattr(monitor, "send_alert", fake_partial_send_alert)
    # A new error
    log_err_4 = ["2026-03-30 14:30:00 [ERROR] Telegram server error 502"]
    monkeypatch.setattr(monitor, "read_new_log_errors", lambda *a, **k: ["Logs: " + log_err_4[0]])

    exit_code_4 = await monitor.run_check(False)
    assert exit_code_4 == 1
    state_after_partial = monitor.load_state(state_file)
    assert "issue" in state_after_partial["pending_notifications"]
    assert state_after_partial["pending_notifications"]["issue"]["delivered_recipients"] == [1001]

    # Next check: recovery delivery succeeds for 1002 without duplicating to 1001
    recovery_calls = []

    async def fake_recovery_send_alert(apps, text, recipients=None, delivered_recipients=None):
        recovery_calls.append({"text": text, "recipients": list(recipients or []), "already": list(delivered_recipients or [])})
        if delivered_recipients is not None:
            delivered_recipients.add(1002)
        return True

    monkeypatch.setattr(monitor, "send_alert", fake_recovery_send_alert)
    exit_code_5 = await monitor.run_check(False)
    assert exit_code_5 == 1

    # Verify that in recovery call, delivered_recipients already had 1001
    assert 1001 in recovery_calls[0]["already"]
    # Pending notification is cleared
    state_recovered = monitor.load_state(state_file)
    assert "issue" not in state_recovered.get("pending_notifications", {})


def test_check_disk_space_thresholds_and_signature_dedup(monkeypatch):
    import shutil
    from collections import namedtuple

    DiskUsage = namedtuple("usage", ["total", "used", "free"])
    monkeypatch.setattr(monitor, "DISK_CHECK_ENABLED", True)
    gb = 1024 ** 3

    # 1. Healthy disk (< 85%) -> no issues
    monkeypatch.setattr(shutil, "disk_usage", lambda _p: DiskUsage(151 * gb, 60 * gb, 83 * gb))
    assert monitor.check_disk_space("/") == []

    # 2. Warning threshold (>= 85% non-root usage, e.g. 125 / (125+18) = 87.4%)
    monkeypatch.setattr(shutil, "disk_usage", lambda _p: DiskUsage(151 * gb, 125 * gb, 18 * gb))
    warn_1 = monitor.check_disk_space("/")
    assert len(warn_1) == 1
    assert "Disk: WARNING" in warn_1[0]

    # Small drift within WARNING still produces the same normalized signature (no cooldown bypass)
    monkeypatch.setattr(shutil, "disk_usage", lambda _p: DiskUsage(151 * gb, 126 * gb, 17 * gb))
    warn_2 = monitor.check_disk_space("/")
    assert monitor._normalize_issue_for_signature(warn_1[0]) == monitor._normalize_issue_for_signature(warn_2[0])

    # 3. Escalation to CRITICAL (>= 92% non-root usage, e.g. 138 / (138+5) = 96.5%)
    monkeypatch.setattr(shutil, "disk_usage", lambda _p: DiskUsage(151 * gb, 138 * gb, 5 * gb))
    crit = monitor.check_disk_space("/")
    assert len(crit) == 1
    assert "Disk: CRITICAL" in crit[0]
    assert monitor._normalize_issue_for_signature(crit[0]) != monitor._normalize_issue_for_signature(warn_1[0])


@pytest.mark.asyncio
async def test_run_check_disk_alert_respects_cooldown_and_escalates_warning_to_critical(tmp_path, monkeypatch):
    import shutil
    from collections import namedtuple

    DiskUsage = namedtuple("usage", ["total", "used", "free"])
    gb = 1024 ** 3
    state_file = tmp_path / "disk_monitor_state.json"
    lock_file = tmp_path / "disk_monitor.lock"

    monkeypatch.setattr(monitor, "STATE_FILE", str(state_file))
    monkeypatch.setattr(monitor, "DEFAULT_LOCK_FILE", str(lock_file))
    monkeypatch.setattr(monitor, "DISK_CHECK_ENABLED", True)
    monkeypatch.setattr(monitor, "DISK_CHECK_PATH", "/")

    async def fake_empty_async(*_a, **_k):
        return []

    async def fake_stuck(*_a, **_k):
        return None

    monkeypatch.setattr(monitor, "get_bot_apps", lambda *a, **k: [
        {"name": "tg_autobusbusbot_new", "status": "online", "platform": "telegram", "token": "123:abc", "owner_ids": [1001]}
    ])
    monkeypatch.setattr(monitor, "check_db_schema", fake_empty_async)
    monkeypatch.setattr(monitor, "check_telegram", fake_empty_async)
    monkeypatch.setattr(monitor, "check_payment_webhooks", fake_empty_async)
    monkeypatch.setattr(monitor, "check_nl_infrastructure", fake_empty_async)
    monkeypatch.setattr(monitor, "check_stuck_dialogues", fake_stuck)
    monkeypatch.setattr(monitor, "read_new_log_errors", lambda *a, **k: [])
    monkeypatch.setattr(monitor, "get_system_diagnostic_recipients", lambda apps: [1001])

    sent_alerts = []

    async def fake_send_alert(apps, text, recipients=None, delivered_recipients=None):
        sent_alerts.append(text)
        if delivered_recipients is not None and recipients:
            delivered_recipients.update(recipients)
        return True

    monkeypatch.setattr(monitor, "send_alert", fake_send_alert)

    # 1. Warning level -> sends 1 alert
    monkeypatch.setattr(shutil, "disk_usage", lambda _p: DiskUsage(151 * gb, 125 * gb, 18 * gb))
    assert await monitor.run_check(False) == 1
    assert len(sent_alerts) == 1
    assert "host_resources" in sent_alerts[0]
    assert "Disk: WARNING" in sent_alerts[0]

    # 2. Slightly higher usage still in WARNING -> suppressed by cooldown
    monkeypatch.setattr(shutil, "disk_usage", lambda _p: DiskUsage(151 * gb, 126 * gb, 17 * gb))
    assert await monitor.run_check(False) == 1
    assert len(sent_alerts) == 1

    # 3. Escalates to CRITICAL -> sends immediate new alert
    monkeypatch.setattr(shutil, "disk_usage", lambda _p: DiskUsage(151 * gb, 138 * gb, 5 * gb))
    assert await monitor.run_check(False) == 1
    assert len(sent_alerts) == 2
    assert "Disk: CRITICAL" in sent_alerts[1]










