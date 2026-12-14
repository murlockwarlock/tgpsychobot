from __future__ import annotations

import fcntl
import io
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import sqlite3
import subprocess
import sys
import tarfile
import time
from typing import Any

import pytest

import scripts.deploy_safety as deploy_safety
import scripts.verify_bot_instances as verifier


REPO_ROOT = Path(__file__).resolve().parents[1]


def _pick_free_ports(count: int) -> list[int]:
    """Allocate distinct ephemeral TCP ports on loopback."""
    sockets: list[socket.socket] = []
    ports: list[int] = []
    try:
        for _ in range(count):
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.bind(("127.0.0.1", 0))
            sock.listen(1)
            ports.append(int(sock.getsockname()[1]))
            sockets.append(sock)
    finally:
        for sock in sockets:
            sock.close()
    assert len(set(ports)) == count
    return ports


def _wait_for_port_accepting(port: int, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            sock.settimeout(0.2)
            if sock.connect_ex(("127.0.0.1", port)) == 0:
                return
        finally:
            sock.close()
        time.sleep(0.05)
    raise TimeoutError(f"TCP listener on 127.0.0.1:{port} did not become ready")


def _wait_for_path(path: Path, timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if path.exists():
            return
        time.sleep(0.05)
    raise TimeoutError(f"Timed out waiting for {path}")


def _wait_for_pid_exit(pid: int, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        except PermissionError:
            pass
        time.sleep(0.05)
    raise TimeoutError(f"PID {pid} did not exit within {timeout}s")


def _is_pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _is_flock_busy(lock_path: Path) -> bool:
    if not lock_path.exists():
        return False
    fd = os.open(str(lock_path), os.O_RDWR)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(fd, fcntl.LOCK_UN)
            return False
        except BlockingIOError:
            return True
    finally:
        os.close(fd)


def _wait_for_flock_free(lock_path: Path, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while _is_flock_busy(lock_path) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not _is_flock_busy(lock_path), f"flock still busy on {lock_path}"


def _create_sqlite_general_config_db(db_path: Path) -> str:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS bot_general_config (
                id INTEGER PRIMARY KEY,
                ai_processing_message_enabled INTEGER NOT NULL,
                ai_processing_message_text TEXT NOT NULL,
                ai_processing_message_text_explicit INTEGER NOT NULL
            )
            """
        )
        conn.execute(
            """
            INSERT OR REPLACE INTO bot_general_config (
                id,
                ai_processing_message_enabled,
                ai_processing_message_text,
                ai_processing_message_text_explicit
            ) VALUES (1, 1, 'processing', 0)
            """
        )
        conn.commit()
    finally:
        conn.close()
    return f"sqlite+aiosqlite:///{db_path}"


def _write_executable(path: Path, content: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    path.chmod(0o755)
    return path


class IsolatedDeployHarness:
    """Self-contained isolated deploy sandbox with real git, flock, tar, sockets, and verifiers."""

    def __init__(self, tmp_path: Path, *, port_overrides: dict[str, int] | None = None) -> None:
        self.root = tmp_path
        self.origin_dir = tmp_path / "origin.git"
        self.repo_dir = tmp_path / "repo"
        self.vps_base = tmp_path / "telegram_bots"
        self.remote_dir = self.vps_base / "newbots"
        self.runtime_env_path = self.vps_base / "runtime.env"
        self.pm2_log_dir = tmp_path / "pm2_logs"
        self.db_dir = tmp_path / "dbs"
        self.bin_dir = tmp_path / "bin"
        self.state_file = tmp_path / "pm2_state.json"
        self.pm2_calls_log = tmp_path / "pm2_calls.log"
        self.remote_py_log = tmp_path / "remote_py_calls.log"
        self.sleep_log = tmp_path / "sleep_calls.log"
        self.spawned_processes: list[subprocess.Popen[bytes]] = []
        self.port_overrides = dict(port_overrides or {})

        for directory in (
            self.repo_dir,
            self.remote_dir,
            self.pm2_log_dir,
            self.db_dir,
            self.bin_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)

        self.canonical_paths = deploy_safety.canonical_lock_paths(self.remote_dir)
        self.lock_path = self.canonical_paths.lock_path
        self.deploy_state_path = self.canonical_paths.state_path
        self.stage_prefix = self.canonical_paths.stage_prefix

        self._init_shims()
        self._init_repo_and_remote()

    def close(self) -> None:
        for proc in self.spawned_processes:
            if proc.poll() is None:
                try:
                    proc.terminate()
                    proc.wait(timeout=2.0)
                except Exception:
                    try:
                        proc.kill()
                        proc.wait(timeout=1.0)
                    except Exception:
                        pass
        self.spawned_processes.clear()

    def _init_shims(self) -> None:
        # Isolated fake ssh shim executing remote command via POSIX /bin/sh.
        # Hard-refuses any host other than isolated-test.invalid.
        _write_executable(
            self.bin_dir / "ssh",
            f"""#!{sys.executable}
import os
from pathlib import Path
import subprocess
import sys
import time

args = sys.argv[1:]
idx = 0
target = None
while idx < len(args):
    arg = args[idx]
    if arg in ("-o", "-i", "-p", "-l"):
        idx += 2
        continue
    if arg.startswith("-"):
        idx += 1
        continue
    target = arg
    idx += 1
    break

if target is None or not target.endswith("@isolated-test.invalid"):
    sys.stderr.write(f"TEST SSH SHIM REFUSED TARGET: {{target!r}}\\n")
    sys.exit(99)

remote_cmd = " ".join(args[idx:])
stdin_bytes = sys.stdin.buffer.read()
corrupt_mode = os.environ.get("TEST_SSH_CORRUPT_MODE", "")
if corrupt_mode == "truncate":
    stdin_bytes = stdin_bytes[:-64] if len(stdin_bytes) > 64 else b""
elif corrupt_mode == "flip_byte" and stdin_bytes:
    mid = len(stdin_bytes) // 2
    flipped = bytes([stdin_bytes[mid] ^ 0xFF])
    stdin_bytes = stdin_bytes[:mid] + flipped + stdin_bytes[mid + 1:]

proc = subprocess.Popen(
    ["/bin/sh", "-c", remote_cmd],
    stdin=subprocess.PIPE,
    env=os.environ.copy(),
)
assert proc.stdin is not None
hold_stream_file = os.environ.get("TEST_SSH_HOLD_STREAM_FILE", "")
entered_stream_file = os.environ.get("TEST_SSH_ENTERED_STREAM_FILE", "")
try:
    if hold_stream_file and len(stdin_bytes) > 128:
        proc.stdin.write(stdin_bytes[:128])
        proc.stdin.flush()
        if entered_stream_file:
            Path(entered_stream_file).write_text(str(proc.pid), encoding="utf-8")
        deadline = time.monotonic() + 20.0
        while Path(hold_stream_file).exists() and proc.poll() is None and time.monotonic() < deadline:
            time.sleep(0.05)
        if proc.poll() is None:
            proc.stdin.write(stdin_bytes[128:])
            proc.stdin.close()
    else:
        proc.stdin.write(stdin_bytes)
        proc.stdin.close()
except BrokenPipeError:
    pass
sys.exit(proc.wait())
""",
        )

        # Isolated fake pm2 shim backed by a locked JSON state file.
        _write_executable(
            self.bin_dir / "pm2",
            f"""#!{sys.executable}
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

state_path = Path(os.environ["TEST_PM2_STATE_FILE"])
calls_log = Path(os.environ["TEST_PM2_CALLS_LOG"])
lock_path = state_path.with_suffix(".lock")
args = sys.argv[1:]

with calls_log.open("a", encoding="utf-8") as handle:
    handle.write(json.dumps(args) + "\\n")

def load_state():
    if not state_path.exists():
        return {{}}
    return json.loads(state_path.read_text(encoding="utf-8"))

def save_state(data):
    tmp = state_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, state_path)

if not args:
    sys.exit(1)

cmd = args[0]
if cmd == "jlist":
    data = load_state()
    print(json.dumps(list(data.values())))
    sys.exit(0)

if cmd == "status":
    data = load_state()
    for name, proc in sorted(data.items()):
        status = proc.get("pm2_env", {{}}).get("status", "unknown")
        print(f"{{name}} {{status}}")
    sys.exit(0)

hold_file = os.environ.get("TEST_PM2_HOLD_FILE", "")
entered_file = os.environ.get("TEST_PM2_ENTERED_FILE", "")
if cmd in ("startOrReload", "stop") and hold_file:
    if entered_file:
        Path(entered_file).write_text(
            json.dumps({{"pid": os.getpid(), "ppid": os.getppid(), "cmd": cmd}}),
            encoding="utf-8",
        )
    deadline = time.monotonic() + 20.0
    while Path(hold_file).exists() and time.monotonic() < deadline:
        time.sleep(0.05)

spawn_daemon_marker = os.environ.get("TEST_PM2_SPAWN_DETACHED_DAEMON", "")
if cmd == "startOrReload" and spawn_daemon_marker:
    daemon = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    Path(spawn_daemon_marker).write_text(str(daemon.pid), encoding="utf-8")

lock_fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
try:
    fcntl.flock(lock_fd, fcntl.LOCK_EX)
    data = load_state()
    if cmd == "startOrReload":
        names = []
        if "--only" in args:
            only_idx = args.index("--only")
            names = [n.strip() for n in args[only_idx + 1].split(",") if n.strip()]
        else:
            names = list(data.keys())
        now_ms = int(time.time() * 1000)
        for name in names:
            if name in data:
                pm2_env = data[name].setdefault("pm2_env", {{}})
                pm2_env["status"] = "online"
                pm2_env["restart_time"] = int(pm2_env.get("restart_time", 0)) + 1
                pm2_env["pm_uptime"] = now_ms
            else:
                templates = json.loads(os.environ.get("TEST_PM2_CANONICAL_TEMPLATES", "{{}}"))
                if name not in templates:
                    sys.stderr.write(f"unknown canonical template: {{name}}\\n")
                    sys.exit(1)
                tpl = templates[name]
                tpl["pm2_env"]["status"] = "online"
                tpl["pm2_env"]["pm_uptime"] = now_ms
                data[name] = tpl
        save_state(data)
        sys.exit(0)
    if cmd == "stop":
        name = args[1]
        if name in data:
            data[name]["pm2_env"]["status"] = "stopped"
            save_state(data)
        sys.exit(0)
    if cmd == "restart":
        name = args[1]
        if name in data:
            data[name]["pm2_env"]["status"] = "online"
            data[name]["pm2_env"]["restart_time"] = int(data[name]["pm2_env"].get("restart_time", 0)) + 1
            save_state(data)
        sys.exit(0)
    if cmd == "delete":
        name = args[1]
        data.pop(name, None)
        save_state(data)
        sys.exit(0)
finally:
    fcntl.flock(lock_fd, fcntl.LOCK_UN)
    os.close(lock_fd)

sys.stderr.write(f"unsupported fake pm2 command: {{args}}\\n")
sys.exit(1)
""",
        )

        # Wrapper around real Python for PROD_REMOTE_PY: records verbatim argv,
        # shortens only --startup-settle-seconds 30 / --settle-seconds 3 to 0,
        # and supports deterministic fault-injection pause barriers on real stages
        # (preflight-ports, apply-archive mid-mutation, verify_prod_runtime).
        _write_executable(
            self.bin_dir / "remote_python",
            f"""#!{sys.executable}
import json
import os
from pathlib import Path
import sys
import time

log_path = Path(os.environ["TEST_REMOTE_PY_LOG"])
orig_argv = sys.argv[1:]
with log_path.open("a", encoding="utf-8") as handle:
    handle.write(json.dumps(orig_argv) + "\\n")

def _wait_barrier(hold_env: str, entered_env: str) -> None:
    hold_path = os.environ.get(hold_env, "")
    entered_path = os.environ.get(entered_env, "")
    if not hold_path:
        return
    if entered_path:
        Path(entered_path).write_text(
            json.dumps({{"pid": os.getpid(), "ppid": os.getppid()}}),
            encoding="utf-8",
        )
    deadline = time.monotonic() + 20.0
    while Path(hold_path).exists() and time.monotonic() < deadline:
        time.sleep(0.05)

first_arg = orig_argv[0] if orig_argv else ""
if len(orig_argv) >= 2 and orig_argv[1] == "preflight-ports":
    _wait_barrier("TEST_HOLD_ON_PREFLIGHT_PORTS", "TEST_ENTERED_PREFLIGHT_PORTS")

if isinstance(first_arg, str) and first_arg.endswith("verify_prod_runtime.py") and "--log-baseline" in orig_argv:
    _wait_barrier("TEST_HOLD_ON_FINAL_VERIFY", "TEST_ENTERED_FINAL_VERIFY")

if len(orig_argv) >= 2 and orig_argv[1] == "apply-archive" and os.environ.get("TEST_HOLD_MID_APPLY_FILE"):
    # Run the real candidate deploy_safety.py in-process while pausing mid-apply
    # AFTER state="applying_archive" is written and BEFORE files are applied,
    # keeping THIS process (with inherited DEPLOY_LOCK_FD!) genuinely alive.
    import importlib.util

    spec = importlib.util.spec_from_file_location("candidate_deploy_safety", first_arg)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["candidate_deploy_safety"] = mod
    spec.loader.exec_module(mod)
    orig_extract = mod.extract_verified_archive

    def _paused_extract(*args, **kwargs):
        _wait_barrier("TEST_HOLD_MID_APPLY_FILE", "TEST_ENTERED_MID_APPLY_FILE")
        return orig_extract(*args, **kwargs)

    mod.extract_verified_archive = _paused_extract
    sys.exit(mod.main(orig_argv[1:]))

rewritten = list(orig_argv)
is_runtime_script = isinstance(first_arg, str) and (
    first_arg.endswith("verify_prod_runtime.py")
    or first_arg.endswith("cutover_bot_instance.py")
)
if is_runtime_script:
    idx = 0
    while idx < len(rewritten) - 1:
        if rewritten[idx] == "--startup-settle-seconds" and rewritten[idx + 1] == "30":
            rewritten[idx + 1] = "0"
            idx += 2
            continue
        if rewritten[idx] == "--settle-seconds" and rewritten[idx + 1] == "3":
            rewritten[idx + 1] = "0"
            idx += 2
            continue
        idx += 1
    if first_arg.endswith("verify_prod_runtime.py") and "--create-log-baseline" not in rewritten:
        if "--settle-seconds" not in rewritten:
            rewritten.extend(["--settle-seconds", "0"])

os.execv({sys.executable!r}, [{sys.executable!r}, *rewritten])
""",
        )

        # Fast sleep shim in isolated test PATH recording real sleep arguments.
        _write_executable(
            self.bin_dir / "sleep",
            f"""#!{sys.executable}
import os
from pathlib import Path
import sys

log_path = Path(os.environ["TEST_SLEEP_LOG"])
with log_path.open("a", encoding="utf-8") as handle:
    handle.write(" ".join(sys.argv[1:]) + "\\n")
sys.exit(0)
""",
        )

    def _render_registry_and_ecosystem(self) -> tuple[dict[str, Any], str]:
        registry = json.loads((REPO_ROOT / "config" / "bot_instances.json").read_text(encoding="utf-8"))
        ecosystem = (REPO_ROOT / "ecosystem.config.js").read_text(encoding="utf-8")

        # Point isolated ecosystem config paths at the isolated sandbox's REMOTE_DIR and REMOTE_PY
        # so candidate script/cwd/interpreter validation runs with real exact path matching.
        ecosystem = ecosystem.replace("/root/telegram_bots/newbots", str(self.remote_dir))
        ecosystem = ecosystem.replace(
            "/root/telegram_bots/venv/bin/python",
            str(self.bin_dir / "remote_python"),
        )

        for entry in registry["instances"]:
            pm2_name = entry["pm2_name"]
            if pm2_name in self.port_overrides:
                old_port = entry["port"]
                new_port = self.port_overrides[pm2_name]
                entry["port"] = new_port
                start = ecosystem.index(f'name: "{pm2_name}"')
                end = ecosystem.find("\n  },", start)
                block = ecosystem[start:end if end >= 0 else None]
                if entry["platform"] == "max":
                    assert f'"MAX_APP_PORT": "{old_port}"' in block
                    updated_block = block.replace(
                        f'"MAX_APP_PORT": "{old_port}"',
                        f'"MAX_APP_PORT": "{new_port}"',
                        1,
                    )
                else:
                    assert f'"APP_PORT": {old_port}' in block
                    updated_block = block.replace(
                        f'"APP_PORT": {old_port}',
                        f'"APP_PORT": {new_port}',
                        1,
                    )
                ecosystem = ecosystem[:start] + updated_block + (ecosystem[end:] if end >= 0 else "")

        return registry, ecosystem

    def _init_repo_and_remote(self) -> None:
        registry, ecosystem = self._render_registry_and_ecosystem()

        (self.repo_dir / "config").mkdir(parents=True, exist_ok=True)
        (self.repo_dir / "scripts").mkdir(parents=True, exist_ok=True)
        (self.repo_dir / "max_messenger_bot").mkdir(parents=True, exist_ok=True)

        shutil.copy2(REPO_ROOT / "deploy_prod.sh", self.repo_dir / "deploy_prod.sh")
        (self.repo_dir / "deploy_prod.sh").chmod(0o755)
        for script_name in (
            "deploy_safety.py",
            "verify_bot_instances.py",
            "verify_prod_runtime.py",
            "cutover_bot_instance.py",
        ):
            shutil.copy2(
                REPO_ROOT / "scripts" / script_name,
                self.repo_dir / "scripts" / script_name,
            )
        (self.repo_dir / "scripts" / "__init__.py").write_text("", encoding="utf-8")
        (self.repo_dir / "config" / "bot_instances.json").write_text(
            json.dumps(registry, indent=2) + "\n",
            encoding="utf-8",
        )
        (self.repo_dir / "ecosystem.config.js").write_text(ecosystem, encoding="utf-8")

        listener_bot_code = """import os
import signal
import socket
import sys

port = int(os.environ.get("APP_PORT") or os.environ.get("MAX_APP_PORT") or "0")
VERSION = "v1-candidate"
if __name__ == "__main__":
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("127.0.0.1", port))
    sock.listen(5)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    while True:
        try:
            conn, _ = sock.accept()
            conn.close()
        except OSError:
            break
"""
        (self.repo_dir / "main.py").write_text(listener_bot_code, encoding="utf-8")
        (self.repo_dir / "max_messenger_bot" / "__init__.py").write_text("", encoding="utf-8")
        (self.repo_dir / "max_messenger_bot" / "app.py").write_text(
            listener_bot_code,
            encoding="utf-8",
        )

        subprocess.run(["git", "init", "--bare", str(self.origin_dir)], check=True, capture_output=True)
        subprocess.run(["git", "init", "-b", "main"], cwd=self.repo_dir, check=True, capture_output=True)
        subprocess.run(["git", "config", "user.email", "test@example.invalid"], cwd=self.repo_dir, check=True)
        subprocess.run(["git", "config", "user.name", "Test Bot"], cwd=self.repo_dir, check=True)
        subprocess.run(["git", "add", "."], cwd=self.repo_dir, check=True)
        subprocess.run(["git", "commit", "-m", "initial candidate"], cwd=self.repo_dir, check=True, capture_output=True)
        subprocess.run(["git", "remote", "add", "origin", str(self.origin_dir)], cwd=self.repo_dir, check=True)
        subprocess.run(["git", "push", "-u", "origin", "main"], cwd=self.repo_dir, check=True, capture_output=True)

        # Seed initial production REMOTE_DIR with OLD revision + untracked runtime data.
        (self.remote_dir / "main.py").write_text(
            listener_bot_code.replace("v1-candidate", "v0-old-prod"),
            encoding="utf-8",
        )
        (self.remote_dir / "max_messenger_bot").mkdir(parents=True, exist_ok=True)
        (self.remote_dir / "max_messenger_bot" / "__init__.py").write_text("", encoding="utf-8")
        (self.remote_dir / "max_messenger_bot" / "app.py").write_text(
            listener_bot_code.replace("v1-candidate", "v0-old-prod"),
            encoding="utf-8",
        )
        (self.remote_dir / "REVISION").write_text("0000000\n", encoding="utf-8")
        (self.remote_dir / "system_prompts").mkdir(parents=True, exist_ok=True)
        (self.remote_dir / "system_prompts" / "client_prompt.txt").write_text("KEEP-ME\n", encoding="utf-8")
        (self.remote_dir / "chroma_db_custom").mkdir(parents=True, exist_ok=True)
        (self.remote_dir / "chroma_db_custom" / "index.bin").write_text("VECTOR-DATA\n", encoding="utf-8")
        (self.remote_dir / "logs").mkdir(parents=True, exist_ok=True)
        (self.remote_dir / "logs" / "history.log").write_text("OLD-LOG-HISTORY\n", encoding="utf-8")

        self.registry = registry
        self.runtime_secrets: dict[str, str] = {}
        self.canonical_templates: dict[str, dict[str, Any]] = {}
        self._build_runtime_env_and_pm2_state()

    def _build_runtime_env_and_pm2_state(self) -> None:
        env_lines: list[str] = []
        pm2_state: dict[str, dict[str, Any]] = {}
        now_ms = int((time.time() - 60) * 1000)

        for idx, entry in enumerate(verifier.managed_instances(self.registry)):
            token = f"{200000 + idx}:testtokenpayloadabcdefghij{idx:02d}"
            db_path = self.db_dir / entry["database"]
            db_url = _create_sqlite_general_config_db(db_path)
            self.runtime_secrets[entry["token_env"]] = token
            self.runtime_secrets[entry["database_env"]] = db_url
            env_lines.append(f"{entry['token_env']}={token}")
            env_lines.append(f"{entry['database_env']}={db_url}")

        for idx, entry in enumerate(verifier.managed_instances(self.registry)):
            pm2_name = entry["pm2_name"]
            token = self.runtime_secrets[entry["token_env"]]
            db_url = self.runtime_secrets[entry["database_env"]]
            log_file = self.pm2_log_dir / f"{entry['legacy_pm2_name'].replace('_', '-')}-error.log"
            log_file.write_text("historical startup log\n", encoding="utf-8")
            proc_env: dict[str, str] = {
                entry["runtime_token_env"]: token,
                entry["runtime_database_env"]: db_url,
                "BOT_INSTANCE_ID": entry.get("bot_instance_id") or pm2_name,
            }
            if entry["platform"] == "max":
                comp_env = entry.get("companion_token_env")
                if comp_env:
                    proc_env["COMPANION_TELEGRAM_BOT_TOKEN"] = self.runtime_secrets[comp_env]
                proc_env["MAX_APP_PORT"] = str(entry["port"])
                exec_path = str(self.remote_dir / "max_messenger_bot" / "app.py")
            else:
                proc_env["APP_PORT"] = str(entry["port"])
                exec_path = str(self.remote_dir / "main.py")

            proc_record = {
                "name": pm2_name,
                "pid": 10000 + idx,
                "pm2_env": {
                    "status": "online",
                    "pid": 10000 + idx,
                    "restart_time": 1,
                    "pm_uptime": now_ms,
                    "pm_exec_path": exec_path,
                    "pm_cwd": str(self.remote_dir),
                    "pm_err_log_path": str(log_file),
                    "env": proc_env,
                },
            }
            pm2_state[pm2_name] = proc_record
            self.canonical_templates[pm2_name] = json.loads(json.dumps(proc_record))

        self.runtime_env_path.write_text("\n".join(env_lines) + "\n", encoding="utf-8")
        self.save_pm2_state(pm2_state)

    def load_pm2_state(self) -> dict[str, dict[str, Any]]:
        return json.loads(self.state_file.read_text(encoding="utf-8"))

    def save_pm2_state(self, state: dict[str, dict[str, Any]]) -> None:
        self.state_file.write_text(json.dumps(state, indent=2), encoding="utf-8")

    def head_short(self) -> str:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=self.repo_dir,
            text=True,
        ).strip()

    def commit_and_push_change(self, rel_path: str, content: str, message: str = "update") -> str:
        target = self.repo_dir / rel_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        subprocess.run(["git", "add", rel_path], cwd=self.repo_dir, check=True)
        subprocess.run(["git", "commit", "-m", message], cwd=self.repo_dir, check=True, capture_output=True)
        subprocess.run(["git", "push", "origin", "main"], cwd=self.repo_dir, check=True, capture_output=True)
        return self.head_short()

    def start_managed_listener(
        self,
        pm2_name: str,
        *,
        as_legacy: bool = False,
        omit_legacy_instance_id: bool = False,
    ) -> subprocess.Popen[bytes]:
        entry = next(e for e in self.registry["instances"] if e["pm2_name"] == pm2_name)
        port = entry["port"]
        state = self.load_pm2_state()
        proc_env = dict(state[pm2_name]["pm2_env"]["env"])
        if as_legacy and omit_legacy_instance_id:
            proc_env.pop("BOT_INSTANCE_ID", None)

        env = os.environ.copy()
        for key in (
            "BOT_TOKEN",
            "MAX_BOT_TOKEN",
            "COMPANION_TELEGRAM_BOT_TOKEN",
            "DATABASE_URL",
            "BOT_INSTANCE_ID",
            "APP_PORT",
            "MAX_APP_PORT",
        ):
            env.pop(key, None)
        env.update(proc_env)

        if entry["platform"] == "max":
            env["MAX_APP_PORT"] = str(port)
            cmd = [sys.executable, "-m", "max_messenger_bot.app"]
        else:
            env["APP_PORT"] = str(port)
            cmd = [sys.executable, str(self.remote_dir / "main.py")]

        proc = subprocess.Popen(
            cmd,
            cwd=str(self.remote_dir),
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        self.spawned_processes.append(proc)
        _wait_for_port_accepting(port)

        runtime_name = entry["legacy_pm2_name"] if as_legacy else pm2_name
        if as_legacy:
            record = state.pop(pm2_name)
            record["name"] = runtime_name
            if omit_legacy_instance_id:
                record["pm2_env"]["env"].pop("BOT_INSTANCE_ID", None)
            state[runtime_name] = record
        state[runtime_name]["pid"] = proc.pid
        state[runtime_name]["pm2_env"]["pid"] = proc.pid
        self.save_pm2_state(state)
        return proc

    def start_foreign_listener(self, port: int) -> subprocess.Popen[bytes]:
        script = (
            "import signal, socket, sys\n"
            f"s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)\n"
            "s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)\n"
            f"s.bind(('127.0.0.1', {port}))\n"
            "s.listen(5)\n"
            "signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))\n"
            "while True:\n"
            "    try:\n"
            "        c, _ = s.accept(); c.close()\n"
            "    except OSError:\n"
            "        break\n"
        )
        env = os.environ.copy()
        for key in (
            "BOT_TOKEN",
            "MAX_BOT_TOKEN",
            "COMPANION_TELEGRAM_BOT_TOKEN",
            "DATABASE_URL",
            "BOT_INSTANCE_ID",
            "APP_PORT",
            "MAX_APP_PORT",
        ):
            env.pop(key, None)
        proc = subprocess.Popen(
            [sys.executable, "-c", script],
            cwd=str(self.root),
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        self.spawned_processes.append(proc)
        _wait_for_port_accepting(port)
        return proc

    def build_env(self, extra: dict[str, str] | None = None) -> dict[str, str]:
        env = os.environ.copy()
        for key in list(env):
            if (
                key in {
                    "PROD_PM2_NAMES",
                    "PROD_ALLOW_PM2_RENAME",
                    "PROD_ALLOW_PARTIAL_SHARED_RELOAD",
                    "PROD_BLOCKED_HOSTS",
                    "PROD_ALLOW_BLOCKED_HOST",
                    "PROD_PASSWORD",
                    "BOT_TOKEN",
                    "MAX_BOT_TOKEN",
                    "COMPANION_TELEGRAM_BOT_TOKEN",
                    "DATABASE_URL",
                    "BOT_INSTANCE_ID",
                    "APP_PORT",
                    "MAX_APP_PORT",
                }
                or (key.startswith(("TELEGRAM_", "MAX_")) and key.endswith(("_TOKEN", "_DATABASE_URL")))
            ):
                env.pop(key, None)
        env["PATH"] = f"{self.bin_dir}:{env.get('PATH', '')}"
        env["PROD_HOST"] = "isolated-test.invalid"
        env["PROD_USER"] = "tester"
        env["PROD_SSH_KEY"] = str(self.root / "nonexistent_key")
        env["PROD_REMOTE_DIR"] = str(self.remote_dir)
        env["PROD_REMOTE_PY"] = str(self.bin_dir / "remote_python")
        env["PROD_RUNTIME_ENV"] = str(self.runtime_env_path)
        env["PROD_PM2_CONFIG"] = "ecosystem.config.js"
        env["TEST_PM2_STATE_FILE"] = str(self.state_file)
        env["TEST_PM2_CALLS_LOG"] = str(self.pm2_calls_log)
        env["TEST_REMOTE_PY_LOG"] = str(self.remote_py_log)
        env["TEST_SLEEP_LOG"] = str(self.sleep_log)
        env["TEST_PM2_CANONICAL_TEMPLATES"] = json.dumps(self.canonical_templates)
        if extra:
            env.update(extra)
        return env

    def run_deploy(
        self,
        *,
        pm2_names: str | None = None,
        allow_rename: bool = False,
        allow_partial_shared_reload: bool = False,
        extra_env: dict[str, str] | None = None,
        repo_dir: Path | None = None,
    ) -> subprocess.CompletedProcess[str]:
        overrides = dict(extra_env or {})
        if pm2_names is not None:
            overrides["PROD_PM2_NAMES"] = pm2_names
        if allow_rename:
            overrides["PROD_ALLOW_PM2_RENAME"] = "1"
        if allow_partial_shared_reload:
            overrides["PROD_ALLOW_PARTIAL_SHARED_RELOAD"] = "1"
        return subprocess.run(
            ["bash", "deploy_prod.sh"],
            cwd=repo_dir or self.repo_dir,
            env=self.build_env(overrides),
            capture_output=True,
            text=True,
            check=False,
        )

    def spawn_deploy(
        self,
        *,
        pm2_names: str | None = None,
        allow_rename: bool = False,
        allow_partial_shared_reload: bool = False,
        extra_env: dict[str, str] | None = None,
        repo_dir: Path | None = None,
    ) -> subprocess.Popen[str]:
        overrides = dict(extra_env or {})
        if pm2_names is not None:
            overrides["PROD_PM2_NAMES"] = pm2_names
        if allow_rename:
            overrides["PROD_ALLOW_PM2_RENAME"] = "1"
        if allow_partial_shared_reload:
            overrides["PROD_ALLOW_PARTIAL_SHARED_RELOAD"] = "1"
        return subprocess.Popen(
            ["bash", "deploy_prod.sh"],
            cwd=repo_dir or self.repo_dir,
            env=self.build_env(overrides),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
            preexec_fn=lambda: signal.signal(signal.SIGHUP, signal.SIG_DFL),
        )

    def clone_second_operator_repo(self, suffix: str = "b") -> Path:
        second_repo = self.root / f"repo_operator_{suffix}"
        if second_repo.exists():
            shutil.rmtree(second_repo)
        subprocess.run(
            ["git", "clone", "-b", "main", str(self.origin_dir), str(second_repo)],
            check=True,
            capture_output=True,
        )
        return second_repo

    def read_pm2_calls(self) -> list[list[str]]:
        if not self.pm2_calls_log.exists():
            return []
        return [
            json.loads(line)
            for line in self.pm2_calls_log.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]


@pytest.fixture
def deploy_harness(tmp_path):
    ports = _pick_free_ports(3)
    harness = IsolatedDeployHarness(
        tmp_path,
        port_overrides={
            "tg_autobusbusbot_new": ports[0],
            "max_se13639182_bot_legacy": ports[1],
        },
    )
    harness.extra_free_port = ports[2]
    try:
        yield harness
    finally:
        harness.close()


# =============================================================================
# 1. Static invariants, deduplication, and shared-directory partial reload policy
# =============================================================================


def test_deploy_prod_has_no_blind_port_kill_loop_lock_override_or_dead_lock_helper():
    script = (REPO_ROOT / "deploy_prod.sh").read_text(encoding="utf-8")
    assert "{8080..8100}" not in script
    assert "kill -9" not in script
    assert "lsof -t -i" not in script
    assert "PROD_REMOTE_LOCK_PATH" not in script
    assert "PROD_ALLOW_PARTIAL_SHARED_RELOAD" in script
    assert "bootstrap-exec" in script
    assert "run-pm2" in script
    assert "mark-phase" in script
    assert "preflight-ports" in script
    assert "apply-archive" in script
    assert "deploy_lock=busy" in script
    assert not hasattr(deploy_safety, "acquire_deploy_lock")


def test_partial_pm2_names_refused_by_default_in_normal_mode(deploy_harness):
    result = deploy_harness.run_deploy(
        pm2_names="tg_autobusbusbot_new",
        allow_partial_shared_reload=False,
    )
    assert result.returncode != 0
    assert "partial_shared_reload_refused" in result.stderr
    assert "NOT an isolated single-instance deploy" in result.stderr
    assert (deploy_harness.remote_dir / "REVISION").read_text(encoding="utf-8").strip() == "0000000"
    assert deploy_harness.read_pm2_calls() == []


def test_broken_unselected_instance_in_shared_ecosystem_blocks_partial_and_rename_deploy(
    deploy_harness,
):
    # Break a DIFFERENT bot's config on the shared ecosystem.config.js.
    eco_path = deploy_harness.repo_dir / "ecosystem.config.js"
    broken = eco_path.read_text(encoding="utf-8").replace(
        '"APP_PORT": 8083',
        '"APP_PORT": 9999',
        1,
    )
    deploy_harness.commit_and_push_change("ecosystem.config.js", broken, "break unselected bot")

    partial_res = deploy_harness.run_deploy(
        pm2_names="tg_autobusbusbot_new",
        allow_partial_shared_reload=True,
    )
    assert partial_res.returncode != 0
    assert "port_config_mismatch:tg_someonewithyou01_bot_new" in partial_res.stderr

    rename_res = deploy_harness.run_deploy(
        pm2_names="tg_autobusbusbot_new",
        allow_rename=True,
    )
    assert rename_res.returncode != 0
    assert "port_config_mismatch:tg_someonewithyou01_bot_new" in rename_res.stderr
    assert (deploy_harness.remote_dir / "REVISION").read_text(encoding="utf-8").strip() == "0000000"
    assert deploy_harness.read_pm2_calls() == []


# =============================================================================
# 2. Candidate PM2 launch configuration validation BEFORE mutating REMOTE_DIR
# =============================================================================


@pytest.mark.parametrize(
    ("find_text", "replace_text", "expected_error"),
    [
        (
            'name: "tg_autobusbusbot_new",\n    script: "{REMOTE_DIR}/main.py",',
            'name: "tg_autobusbusbot_new",\n    script: "/tmp/wrong_script.py",',
            "candidate_invalid_telegram_script:tg_autobusbusbot_new",
        ),
        (
            'name: "tg_autobusbusbot_new",\n    script: "{REMOTE_DIR}/main.py",\n    error_file: `${PM2_LOG_DIR}/psy5d-new-error.log`,\n    out_file: `${PM2_LOG_DIR}/psy5d-new-out.log`,\n    interpreter: "{REMOTE_PY}",',
            'name: "tg_autobusbusbot_new",\n    script: "{REMOTE_DIR}/main.py",\n    error_file: `${PM2_LOG_DIR}/psy5d-new-error.log`,\n    out_file: `${PM2_LOG_DIR}/psy5d-new-out.log`,\n    interpreter: "/usr/bin/python3",',
            "candidate_interpreter_mismatch:tg_autobusbusbot_new",
        ),
        (
            'args: "-m max_messenger_bot.app",',
            'args: "-m wrong.module",',
            "candidate_invalid_max_args:max_se13639182_bot_legacy",
        ),
        (
            'cwd: "{REMOTE_DIR}",',
            'cwd: "/tmp",',
            "candidate_max_cwd_mismatch:max_se13639182_bot_legacy",
        ),
        (
            'app.env.BOT_INSTANCE_ID = app.name;',
            'app.env.BOT_INSTANCE_ID = "wrong_identity";',
            "candidate_bot_instance_id_mismatch",
        ),
        (
            '"BOT_TOKEN": process.env.TELEGRAM_AUTOBUSBUSBOT_TOKEN || "",',
            '"BOT_TOKEN": process.env.TELEGRAM_SOMEONEWITHYOU01_BOT_TOKEN || "",',
            "candidate_token_mapping_mismatch:tg_autobusbusbot_new",
        ),
        (
            '"DATABASE_URL": process.env.TELEGRAM_AUTOBUSBUSBOT_DATABASE_URL || "",',
            '"DATABASE_URL": process.env.TELEGRAM_SOMEONEWITHYOU01_BOT_DATABASE_URL || "",',
            "candidate_database_mapping_mismatch:tg_autobusbusbot_new",
        ),
        (
            '"COMPANION_TELEGRAM_BOT_TOKEN": process.env.TELEGRAM_VERAVEDA777_BOT_TOKEN || "",',
            '"COMPANION_TELEGRAM_BOT_TOKEN": "",',
            "candidate_ecosystem_missing_companion_token:max_se13639182_bot_legacy",
        ),
    ],
)
def test_invalid_candidate_ecosystem_config_rejected_before_mutating_remote_dir(
    deploy_harness,
    find_text,
    replace_text,
    expected_error,
):
    eco_path = deploy_harness.repo_dir / "ecosystem.config.js"
    original = eco_path.read_text(encoding="utf-8")
    needle = find_text.replace("{REMOTE_DIR}", str(deploy_harness.remote_dir)).replace(
        "{REMOTE_PY}", str(deploy_harness.bin_dir / "remote_python")
    )
    repl = replace_text.replace("{REMOTE_DIR}", str(deploy_harness.remote_dir)).replace(
        "{REMOTE_PY}", str(deploy_harness.bin_dir / "remote_python")
    )
    assert needle in original
    deploy_harness.commit_and_push_change(
        "ecosystem.config.js",
        original.replace(needle, repl, 1),
        f"break candidate config {expected_error}",
    )

    before_main = (deploy_harness.remote_dir / "main.py").read_text(encoding="utf-8")
    result = deploy_harness.run_deploy(
        pm2_names="tg_autobusbusbot_new,max_se13639182_bot_legacy",
        allow_partial_shared_reload=True,
    )

    assert result.returncode != 0
    combined = result.stdout + "\n" + result.stderr
    assert expected_error in combined
    # Production directory, REVISION, and PM2 lifecycle untouched!
    assert (deploy_harness.remote_dir / "REVISION").read_text(encoding="utf-8").strip() == "0000000"
    assert (deploy_harness.remote_dir / "main.py").read_text(encoding="utf-8") == before_main
    assert not any(call and call[0] in ("startOrReload", "stop", "delete") for call in deploy_harness.read_pm2_calls())
    # Zero raw secret values leaked to stdout/stderr!
    for secret_val in deploy_harness.runtime_secrets.values():
        assert secret_val not in combined


# =============================================================================
# 3. Normal (full 17/17 + acknowledged partial) & Rename E2E with real listeners
# =============================================================================


def test_normal_deploy_with_real_managed_listeners_preserves_runtime_and_verifies(deploy_harness):
    tg_proc = deploy_harness.start_managed_listener("tg_autobusbusbot_new")
    max_proc = deploy_harness.start_managed_listener("max_se13639182_bot_legacy")
    unmanaged_proc = deploy_harness.start_foreign_listener(deploy_harness.extra_free_port)

    state = deploy_harness.load_pm2_state()
    state["vitaliy_bot"] = {
        "name": "vitaliy_bot",
        "pid": unmanaged_proc.pid,
        "pm2_env": {
            "status": "online",
            "pid": unmanaged_proc.pid,
            "pm_exec_path": "/root/telegram_bots/vitaliy_bot/main.py",
            "env": {},
        },
    }
    deploy_harness.save_pm2_state(state)

    daemon_pid_file = deploy_harness.root / "pm2_detached_daemon.pid"
    expected_rev = deploy_harness.head_short()
    result = deploy_harness.run_deploy(
        pm2_names="tg_autobusbusbot_new,max_se13639182_bot_legacy",
        allow_partial_shared_reload=True,
        extra_env={"TEST_PM2_SPAWN_DETACHED_DAEMON": str(daemon_pid_file)},
    )

    try:
        assert result.returncode == 0, f"stdout={result.stdout}\nstderr={result.stderr}"
        assert "Deploy complete." in result.stdout
        assert "deploy_lock=acquired" in result.stdout
        assert "port_preflight=ok checked=2" in result.stdout
        assert "verification=ok" in result.stdout
        assert "deploy_state=ok phase=completed" in result.stdout
        assert "NOT an isolated single-instance deploy" in result.stderr

        assert (deploy_harness.remote_dir / "REVISION").read_text(encoding="utf-8").strip() == expected_rev
        assert "v1-candidate" in (deploy_harness.remote_dir / "main.py").read_text(encoding="utf-8")
        assert json.loads(deploy_harness.deploy_state_path.read_text(encoding="utf-8"))["state"] == "completed"

        # Untracked runtime data preserved untouched.
        assert (deploy_harness.remote_dir / "system_prompts" / "client_prompt.txt").read_text(encoding="utf-8") == "KEEP-ME\n"
        assert (deploy_harness.remote_dir / "chroma_db_custom" / "index.bin").read_text(encoding="utf-8") == "VECTOR-DATA\n"
        assert (deploy_harness.remote_dir / "logs" / "history.log").read_text(encoding="utf-8") == "OLD-LOG-HISTORY\n"

        # Managed listeners and unmanaged external bot were NOT killed.
        assert tg_proc.poll() is None
        assert max_proc.poll() is None
        assert unmanaged_proc.poll() is None

        # Existing runtime verification, settle timings, and log baseline contract preserved.
        py_calls = [
            json.loads(line)
            for line in deploy_harness.remote_py_log.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        assert any("--create-log-baseline" in call for call in py_calls)
        verify_calls = [
            call
            for call in py_calls
            if call and call[0].endswith("verify_prod_runtime.py") and "--log-baseline" in call
        ]
        assert len(verify_calls) == 1
        assert verify_calls[0][verify_calls[0].index("--startup-settle-seconds") + 1] == "30"
        baseline_arg = verify_calls[0][verify_calls[0].index("--log-baseline") + 1]
        assert not Path(baseline_arg).exists(), "log baseline temp file must be cleaned up"
        assert "10" in deploy_harness.sleep_log.read_text(encoding="utf-8").splitlines()

        # No staging directory left behind.
        assert list(deploy_harness.vps_base.glob(f"{deploy_harness.stage_prefix}*")) == []

        # Persistent PM2 daemon proof: detached child daemon spawned by pm2 is STILL ALIVE,
        # yet deploy lock was released immediately when deploy exited!
        assert daemon_pid_file.exists()
        daemon_pid = int(daemon_pid_file.read_text(encoding="utf-8").strip())
        assert _is_pid_alive(daemon_pid)
        assert not _is_flock_busy(deploy_harness.lock_path)
        os.kill(daemon_pid, signal.SIGTERM)
    finally:
        if daemon_pid_file.exists():
            try:
                os.kill(int(daemon_pid_file.read_text(encoding="utf-8").strip()), signal.SIGKILL)
            except OSError:
                pass


def test_full_all_managed_normal_deploy_without_pm2_names_env(tmp_path):
    registry = json.loads((REPO_ROOT / "config" / "bot_instances.json").read_text(encoding="utf-8"))
    managed_names = [e["pm2_name"] for e in verifier.managed_instances(registry)]
    ports = _pick_free_ports(len(managed_names))
    harness = IsolatedDeployHarness(
        tmp_path,
        port_overrides=dict(zip(managed_names, ports)),
    )
    try:
        tg_proc = harness.start_managed_listener("tg_autobusbusbot_new")
        max_proc = harness.start_managed_listener("max_se13639182_bot_legacy")
        expected_rev = harness.head_short()

        result = harness.run_deploy(pm2_names=None)

        assert result.returncode == 0, f"stdout={result.stdout}\nstderr={result.stderr}"
        assert "partial_reload=no" in result.stdout
        assert "NOT an isolated single-instance deploy" not in result.stderr
        assert "port_preflight=ok checked=17" in result.stdout
        assert "migrations_checked=15" in result.stdout
        assert "verification=ok" in result.stdout
        assert "Deploy complete." in result.stdout
        assert (harness.remote_dir / "REVISION").read_text(encoding="utf-8").strip() == expected_rev
        assert json.loads(harness.deploy_state_path.read_text(encoding="utf-8"))["state"] == "completed"
        assert tg_proc.poll() is None
        assert max_proc.poll() is None

        # Consecutive clean deploy after completed state succeeds cleanly.
        second = harness.run_deploy(pm2_names=None)
        assert second.returncode == 0, f"stdout={second.stdout}\nstderr={second.stderr}"
    finally:
        harness.close()


def test_rename_cutover_deploy_with_real_legacy_listener_without_bot_instance_id(deploy_harness):
    # Real legacy pre-cutover process may not have BOT_INSTANCE_ID set yet.
    legacy_proc = deploy_harness.start_managed_listener(
        "tg_autobusbusbot_new",
        as_legacy=True,
        omit_legacy_instance_id=True,
    )
    expected_rev = deploy_harness.head_short()

    result = deploy_harness.run_deploy(
        pm2_names="tg_autobusbusbot_new",
        allow_rename=True,
    )

    assert result.returncode == 0, f"stdout={result.stdout}\nstderr={result.stderr}"
    assert "cutover_preflight=ok pm2=tg_autobusbusbot_new state=ready_for_cutover" in result.stdout
    assert "port_preflight=ok checked=1" in result.stdout
    assert "cutover=ok pm2=tg_autobusbusbot_new result=migrated" in result.stdout
    assert "deploy_state=ok phase=completed" in result.stdout
    assert "Deploy complete." in result.stdout
    assert (deploy_harness.remote_dir / "REVISION").read_text(encoding="utf-8").strip() == expected_rev
    assert "v1-candidate" in (deploy_harness.remote_dir / "main.py").read_text(encoding="utf-8")

    final_state = deploy_harness.load_pm2_state()
    assert "tg_autobusbusbot_new" in final_state
    assert "psy5d_new" not in final_state
    assert legacy_proc.poll() is None
    assert not _is_flock_busy(deploy_harness.lock_path)


# =============================================================================
# 4. Canonical lock serialization across modes, operator clones, and path aliases
# =============================================================================


@pytest.mark.parametrize("second_mode", ["normal", "rename"])
@pytest.mark.parametrize("hold_phase", ["preflight", "pm2"])
def test_canonical_lock_blocks_concurrent_deploys_including_symlink_alias_and_env_override(
    deploy_harness,
    second_mode,
    hold_phase,
):
    deploy_harness.start_managed_listener("tg_autobusbusbot_new")

    # Create a symlink alias to REMOTE_DIR to prove path aliases share ONE canonical lock.
    alias_dir = deploy_harness.root / "alias_to_newbots"
    alias_dir.symlink_to(deploy_harness.remote_dir)

    hold_file = deploy_harness.root / f"hold_{hold_phase}.flag"
    entered_file = deploy_harness.root / f"entered_{hold_phase}.flag"
    hold_file.write_text("hold\n", encoding="utf-8")

    extra_env = (
        {
            "TEST_HOLD_ON_PREFLIGHT_PORTS": str(hold_file),
            "TEST_ENTERED_PREFLIGHT_PORTS": str(entered_file),
        }
        if hold_phase == "preflight"
        else {
            "TEST_PM2_HOLD_FILE": str(hold_file),
            "TEST_PM2_ENTERED_FILE": str(entered_file),
        }
    )

    first = deploy_harness.spawn_deploy(
        pm2_names="tg_autobusbusbot_new",
        allow_partial_shared_reload=True,
        extra_env=extra_env,
    )
    try:
        _wait_for_path(entered_file, timeout=10.0)
        assert _is_flock_busy(deploy_harness.lock_path)
        if hold_phase == "preflight":
            assert (deploy_harness.remote_dir / "REVISION").read_text(encoding="utf-8").strip() == "0000000"

        calls_before_second = len(deploy_harness.read_pm2_calls())

        # Concurrent deploy #2 from a SEPARATE operator clone using a SYMLINK ALIAS
        # and attempting to pass a rogue PROD_REMOTE_LOCK_PATH must still hit the
        # EXACT SAME canonical lock inode on VPS!
        second_operator_repo = deploy_harness.clone_second_operator_repo()
        second = deploy_harness.run_deploy(
            pm2_names="tg_autobusbusbot_new",
            allow_rename=(second_mode == "rename"),
            allow_partial_shared_reload=(second_mode == "normal"),
            repo_dir=second_operator_repo,
            extra_env={
                "PROD_REMOTE_DIR": f"{alias_dir}/",
                "PROD_REMOTE_LOCK_PATH": str(deploy_harness.root / "bypass.lock"),
            },
        )
        assert second.returncode == 75
        assert "deploy_lock=busy" in second.stderr
        assert str(deploy_harness.lock_path) in second.stderr
        assert not (deploy_harness.root / "bypass.lock").exists()
        assert len(deploy_harness.read_pm2_calls()) == calls_before_second
        if hold_phase == "preflight":
            assert (deploy_harness.remote_dir / "REVISION").read_text(encoding="utf-8").strip() == "0000000"
            assert "v0-old-prod" in (deploy_harness.remote_dir / "main.py").read_text(encoding="utf-8")

        hold_file.unlink()
        first_stdout, first_stderr = first.communicate(timeout=15.0)
        assert first.returncode == 0, f"stdout={first_stdout}\nstderr={first_stderr}"
        assert "Deploy complete." in first_stdout
    finally:
        if hold_file.exists():
            hold_file.unlink()
        if first.poll() is None:
            os.killpg(first.pid, signal.SIGKILL)
            first.wait(timeout=5.0)

    _wait_for_flock_free(deploy_harness.lock_path)


# =============================================================================
# 5. CRITICAL FAULT-INJECTION: SIGKILL of server controller across ALL 5 stages
# =============================================================================


def test_interruption_stage1_sigkill_during_archive_receipt_releases_lock_and_allows_rerun(
    deploy_harness,
):
    deploy_harness.start_managed_listener("tg_autobusbusbot_new")
    hold_file = deploy_harness.root / "hold_stream.flag"
    entered_file = deploy_harness.root / "entered_stream.flag"
    hold_file.write_text("hold\n", encoding="utf-8")

    first = deploy_harness.spawn_deploy(
        pm2_names="tg_autobusbusbot_new",
        allow_partial_shared_reload=True,
        extra_env={
            "TEST_SSH_HOLD_STREAM_FILE": str(hold_file),
            "TEST_SSH_ENTERED_STREAM_FILE": str(entered_file),
        },
    )
    try:
        _wait_for_path(entered_file, timeout=10.0)
        # Wait until remote bootstrap has written its PID to canonical lock file.
        deadline = time.monotonic() + 5.0
        bootstrap_pid = None
        while time.monotonic() < deadline:
            if deploy_harness.lock_path.exists():
                raw = deploy_harness.lock_path.read_text(encoding="utf-8").strip()
                if raw:
                    bootstrap_pid = int(json.loads(raw)["pid"])
                    break
            time.sleep(0.05)
        assert bootstrap_pid is not None
        assert _is_flock_busy(deploy_harness.lock_path)

        # SIGKILL specifically the remote bootstrap PID mid-archive-stream.
        os.kill(bootstrap_pid, signal.SIGKILL)
        _wait_for_pid_exit(bootstrap_pid, timeout=5.0)
        hold_file.unlink(missing_ok=True)
        first.wait(timeout=5.0)
    finally:
        hold_file.unlink(missing_ok=True)
        if first.poll() is None:
            os.killpg(first.pid, signal.SIGKILL)
            first.wait(timeout=5.0)

    _wait_for_flock_free(deploy_harness.lock_path)
    assert (deploy_harness.remote_dir / "REVISION").read_text(encoding="utf-8").strip() == "0000000"
    assert "v0-old-prod" in (deploy_harness.remote_dir / "main.py").read_text(encoding="utf-8")
    assert not deploy_harness.deploy_state_path.exists()

    # Clean re-run acquires lock, purges stale stage dir safely under lock, and succeeds!
    rerun = deploy_harness.run_deploy(
        pm2_names="tg_autobusbusbot_new",
        allow_partial_shared_reload=True,
    )
    assert rerun.returncode == 0, f"stdout={rerun.stdout}\nstderr={rerun.stderr}"
    assert (deploy_harness.remote_dir / "REVISION").read_text(encoding="utf-8").strip() == deploy_harness.head_short()
    assert list(deploy_harness.vps_base.glob(f"{deploy_harness.stage_prefix}*")) == []


def test_interruption_stage2_sigkill_server_bash_during_preflight_keeps_lock_until_worker_exits(
    deploy_harness,
):
    deploy_harness.start_managed_listener("tg_autobusbusbot_new")
    hold_file = deploy_harness.root / "hold_preflight.flag"
    entered_file = deploy_harness.root / "entered_preflight.flag"
    hold_file.write_text("hold\n", encoding="utf-8")

    first = deploy_harness.spawn_deploy(
        pm2_names="tg_autobusbusbot_new",
        allow_partial_shared_reload=True,
        extra_env={
            "TEST_HOLD_ON_PREFLIGHT_PORTS": str(hold_file),
            "TEST_ENTERED_PREFLIGHT_PORTS": str(entered_file),
        },
    )
    worker_pid: int | None = None
    try:
        _wait_for_path(entered_file, timeout=10.0)
        info = json.loads(entered_file.read_text(encoding="utf-8"))
        worker_pid = int(info["pid"])
        server_bash_pid = int(info["ppid"])
        lock_meta = json.loads(deploy_harness.lock_path.read_text(encoding="utf-8"))
        # Confirm bootstrap exec'd into bash in-place (same PID) and worker is a distinct child.
        assert server_bash_pid == int(lock_meta["pid"])
        assert worker_pid != server_bash_pid

        # SIGKILL ONLY the server bash controller while preflight worker stays alive!
        os.kill(server_bash_pid, signal.SIGKILL)
        _wait_for_pid_exit(server_bash_pid, timeout=5.0)
        assert _is_pid_alive(worker_pid)

        # CRITICAL INVARIANT: While old preflight worker is still alive,
        # flock MUST remain held and Deploy #2 MUST be blocked!
        assert _is_flock_busy(deploy_harness.lock_path)
        second_repo = deploy_harness.clone_second_operator_repo("stage2")
        second = deploy_harness.run_deploy(
            pm2_names="tg_autobusbusbot_new",
            allow_partial_shared_reload=True,
            repo_dir=second_repo,
        )
        assert second.returncode == 75
        assert "deploy_lock=busy" in second.stderr

        # Now release old worker and verify lock releases cleanly.
        hold_file.unlink()
        _wait_for_pid_exit(worker_pid, timeout=5.0)
        first.wait(timeout=5.0)
    finally:
        hold_file.unlink(missing_ok=True)
        if worker_pid is not None and _is_pid_alive(worker_pid):
            try:
                os.kill(worker_pid, signal.SIGKILL)
            except OSError:
                pass
        if first.poll() is None:
            os.killpg(first.pid, signal.SIGKILL)
            first.wait(timeout=5.0)

    _wait_for_flock_free(deploy_harness.lock_path)
    # Interruption happened BEFORE apply-archive -> production untouched, state clean.
    assert (deploy_harness.remote_dir / "REVISION").read_text(encoding="utf-8").strip() == "0000000"
    assert "v0-old-prod" in (deploy_harness.remote_dir / "main.py").read_text(encoding="utf-8")
    assert not deploy_harness.deploy_state_path.exists()

    # Subsequent deploy succeeds cleanly!
    rerun = deploy_harness.run_deploy(
        pm2_names="tg_autobusbusbot_new",
        allow_partial_shared_reload=True,
    )
    assert rerun.returncode == 0, f"stdout={rerun.stdout}\nstderr={rerun.stderr}"
    assert (deploy_harness.remote_dir / "REVISION").read_text(encoding="utf-8").strip() == deploy_harness.head_short()


@pytest.mark.parametrize("kill_worker_too", [False, True])
def test_interruption_stage3_sigkill_server_bash_during_apply_archive_blocks_concurrent_and_flags_incomplete(
    deploy_harness,
    kill_worker_too,
):
    """Exact regression proof for Blocker #1 & #2:

    SIGKILLs the server bash controller directly while apply-archive is alive mid-mutation.
    Proves:
    1) SECOND_LOCK_ACQUIRED=False while apply-archive is alive (zero concurrent mutation).
    2) After apply-archive exits (whether finishing or also SIGKILL'd mid-write),
       deploy_state.json records an incomplete deploy (archive_applied or applying_archive).
    3) Blind re-run fails closed (exit 76, incomplete_deploy=detected) with NO false SUCCESS.
    """
    deploy_harness.start_managed_listener("tg_autobusbusbot_new")
    hold_file = deploy_harness.root / "hold_apply.flag"
    entered_file = deploy_harness.root / "entered_apply.flag"
    hold_file.write_text("hold\n", encoding="utf-8")

    first = deploy_harness.spawn_deploy(
        pm2_names="tg_autobusbusbot_new",
        allow_partial_shared_reload=True,
        extra_env={
            "TEST_HOLD_MID_APPLY_FILE": str(hold_file),
            "TEST_ENTERED_MID_APPLY_FILE": str(entered_file),
        },
    )
    worker_pid: int | None = None
    try:
        _wait_for_path(entered_file, timeout=10.0)
        info = json.loads(entered_file.read_text(encoding="utf-8"))
        worker_pid = int(info["pid"])
        server_bash_pid = int(info["ppid"])
        assert worker_pid != server_bash_pid

        # State file was ALREADY recorded as applying_archive before first byte wrote to REMOTE_DIR!
        state_mid = json.loads(deploy_harness.deploy_state_path.read_text(encoding="utf-8"))
        assert state_mid["state"] == "applying_archive"

        # SIGKILL ONLY the server bash controller while apply-archive is STILL ALIVE!
        os.kill(server_bash_pid, signal.SIGKILL)
        _wait_for_pid_exit(server_bash_pid, timeout=5.0)
        assert _is_pid_alive(worker_pid)

        # CRITICAL INVARIANT: SECOND_LOCK_ACQUIRED MUST BE FALSE while apply-archive lives!
        assert _is_flock_busy(deploy_harness.lock_path)
        second_repo = deploy_harness.clone_second_operator_repo("stage3_concurrent")
        second = deploy_harness.run_deploy(
            pm2_names="tg_autobusbusbot_new",
            allow_partial_shared_reload=True,
            repo_dir=second_repo,
        )
        assert second.returncode == 75
        assert "deploy_lock=busy" in second.stderr

        if kill_worker_too:
            # Simulate hard crash killing apply-archive mid-write too.
            os.kill(worker_pid, signal.SIGKILL)
            _wait_for_pid_exit(worker_pid, timeout=5.0)
            expected_incomplete_state = "applying_archive"
        else:
            # Let apply-archive finish writing files after bash died (PM2 reload never ran).
            hold_file.unlink()
            _wait_for_pid_exit(worker_pid, timeout=5.0)
            expected_incomplete_state = "archive_applied"
        first.wait(timeout=5.0)
    finally:
        hold_file.unlink(missing_ok=True)
        if worker_pid is not None and _is_pid_alive(worker_pid):
            try:
                os.kill(worker_pid, signal.SIGKILL)
            except OSError:
                pass
        if first.poll() is None:
            os.killpg(first.pid, signal.SIGKILL)
            first.wait(timeout=5.0)

    _wait_for_flock_free(deploy_harness.lock_path)
    assert not any(call and call[0] == "startOrReload" for call in deploy_harness.read_pm2_calls())

    # Verify actual on-disk file & REVISION state matches exact interruption point
    # and prove no late mutations happen after flock is released.
    if kill_worker_too:
        assert (deploy_harness.remote_dir / "REVISION").read_text(encoding="utf-8").strip() == "0000000"
        assert "v0-old-prod" in (deploy_harness.remote_dir / "main.py").read_text(encoding="utf-8")
    else:
        assert (deploy_harness.remote_dir / "REVISION").read_text(encoding="utf-8").strip() == deploy_harness.head_short()
        assert "v1-candidate" in (deploy_harness.remote_dir / "main.py").read_text(encoding="utf-8")

    snapshot_main_after_exit = (deploy_harness.remote_dir / "main.py").read_text(encoding="utf-8")
    snapshot_rev_after_exit = (deploy_harness.remote_dir / "REVISION").read_text(encoding="utf-8")

    persisted_state = json.loads(deploy_harness.deploy_state_path.read_text(encoding="utf-8"))
    assert persisted_state["state"] == expected_incomplete_state

    # Blind re-run MUST fail closed and diagnose incomplete deploy without mutating files or PM2!
    calls_before_rerun = len(deploy_harness.read_pm2_calls())
    third_repo = deploy_harness.clone_second_operator_repo("stage3_rerun")
    rerun = deploy_harness.run_deploy(
        pm2_names="tg_autobusbusbot_new",
        allow_partial_shared_reload=True,
        repo_dir=third_repo,
    )
    assert rerun.returncode == 76
    assert "incomplete_deploy=detected" in rerun.stderr
    assert expected_incomplete_state in rerun.stderr
    assert len(deploy_harness.read_pm2_calls()) == calls_before_rerun
    assert (deploy_harness.remote_dir / "main.py").read_text(encoding="utf-8") == snapshot_main_after_exit
    assert (deploy_harness.remote_dir / "REVISION").read_text(encoding="utf-8") == snapshot_rev_after_exit


@pytest.mark.parametrize("mode", ["normal", "rename"])
def test_interruption_stage4_sigkill_server_bash_during_pm2_or_cutover_blocks_concurrent_and_flags_incomplete(
    deploy_harness,
    mode,
):
    deploy_harness.start_managed_listener(
        "tg_autobusbusbot_new",
        as_legacy=(mode == "rename"),
        omit_legacy_instance_id=(mode == "rename"),
    )
    hold_file = deploy_harness.root / f"hold_pm2_{mode}.flag"
    entered_file = deploy_harness.root / f"entered_pm2_{mode}.flag"
    daemon_pid_file = deploy_harness.root / f"pm2_daemon_{mode}.pid"
    hold_file.write_text("hold\n", encoding="utf-8")

    first = deploy_harness.spawn_deploy(
        pm2_names="tg_autobusbusbot_new",
        allow_rename=(mode == "rename"),
        allow_partial_shared_reload=(mode == "normal"),
        extra_env={
            "TEST_PM2_HOLD_FILE": str(hold_file),
            "TEST_PM2_ENTERED_FILE": str(entered_file),
            "TEST_PM2_SPAWN_DETACHED_DAEMON": str(daemon_pid_file),
        },
    )
    pm2_pid: int | None = None
    guard_pid: int | None = None
    try:
        _wait_for_path(entered_file, timeout=10.0)
        pm2_info = json.loads(entered_file.read_text(encoding="utf-8"))
        pm2_pid = int(pm2_info["pid"])
        guard_pid = int(pm2_info["ppid"])  # run-pm2 (normal) or cutover_bot_instance.py (rename)
        lock_meta = json.loads(deploy_harness.lock_path.read_text(encoding="utf-8"))
        server_bash_pid = int(lock_meta["pid"])
        assert server_bash_pid != guard_pid
        assert guard_pid != pm2_pid

        # SIGKILL ONLY the server bash controller while run-pm2 / cutover is actively running pm2!
        os.kill(server_bash_pid, signal.SIGKILL)
        _wait_for_pid_exit(server_bash_pid, timeout=5.0)
        assert _is_pid_alive(guard_pid)
        assert _is_pid_alive(pm2_pid)

        # While run-pm2 / cutover is alive waiting on pm2, flock MUST remain held!
        assert _is_flock_busy(deploy_harness.lock_path)
        second_repo = deploy_harness.clone_second_operator_repo(f"stage4_{mode}")
        second = deploy_harness.run_deploy(
            pm2_names="tg_autobusbusbot_new",
            allow_rename=(mode == "rename"),
            allow_partial_shared_reload=(mode == "normal"),
            repo_dir=second_repo,
        )
        assert second.returncode == 75
        assert "deploy_lock=busy" in second.stderr

        # Release pm2 so run-pm2 / cutover finishes and exits.
        hold_file.unlink()
        _wait_for_pid_exit(guard_pid, timeout=10.0)
        first.wait(timeout=5.0)
    finally:
        hold_file.unlink(missing_ok=True)
        for pid in (pm2_pid, guard_pid):
            if pid is not None and _is_pid_alive(pid):
                try:
                    os.kill(pid, signal.SIGKILL)
                except OSError:
                    pass
        if first.poll() is None:
            os.killpg(first.pid, signal.SIGKILL)
            first.wait(timeout=5.0)
        if daemon_pid_file.exists():
            try:
                os.kill(int(daemon_pid_file.read_text(encoding="utf-8").strip()), signal.SIGKILL)
            except OSError:
                pass

    # Lock is released once guard exits (detached PM2 daemon does NOT hold flock!),
    # and state is explicitly marked incomplete so blind re-run is blocked!
    _wait_for_flock_free(deploy_harness.lock_path)
    expected_phase = "reloading_pm2" if mode == "normal" else "cutting_over"
    persisted = json.loads(deploy_harness.deploy_state_path.read_text(encoding="utf-8"))
    assert persisted["state"] == expected_phase

    rerun = deploy_harness.run_deploy(
        pm2_names="tg_autobusbusbot_new",
        allow_rename=(mode == "rename"),
        allow_partial_shared_reload=(mode == "normal"),
    )
    assert rerun.returncode == 76
    assert "incomplete_deploy=detected" in rerun.stderr
    assert expected_phase in rerun.stderr


def test_interruption_stage5_sigkill_server_bash_during_final_verification_blocks_concurrent_and_flags_incomplete(
    deploy_harness,
):
    deploy_harness.start_managed_listener("tg_autobusbusbot_new")
    hold_file = deploy_harness.root / "hold_verify.flag"
    entered_file = deploy_harness.root / "entered_verify.flag"
    hold_file.write_text("hold\n", encoding="utf-8")

    first = deploy_harness.spawn_deploy(
        pm2_names="tg_autobusbusbot_new",
        allow_partial_shared_reload=True,
        extra_env={
            "TEST_HOLD_ON_FINAL_VERIFY": str(hold_file),
            "TEST_ENTERED_FINAL_VERIFY": str(entered_file),
        },
    )
    verifier_pid: int | None = None
    try:
        _wait_for_path(entered_file, timeout=10.0)
        info = json.loads(entered_file.read_text(encoding="utf-8"))
        verifier_pid = int(info["pid"])
        server_bash_pid = int(info["ppid"])
        assert verifier_pid != server_bash_pid

        # SIGKILL ONLY server bash while verify_prod_runtime.py is actively verifying!
        os.kill(server_bash_pid, signal.SIGKILL)
        _wait_for_pid_exit(server_bash_pid, timeout=5.0)
        assert _is_pid_alive(verifier_pid)

        # Lock MUST stay held while verifier is still running!
        assert _is_flock_busy(deploy_harness.lock_path)
        second_repo = deploy_harness.clone_second_operator_repo("stage5")
        second = deploy_harness.run_deploy(
            pm2_names="tg_autobusbusbot_new",
            allow_partial_shared_reload=True,
            repo_dir=second_repo,
        )
        assert second.returncode == 75
        assert "deploy_lock=busy" in second.stderr

        # Release verifier; mark-phase completed never executes because bash died!
        hold_file.unlink()
        _wait_for_pid_exit(verifier_pid, timeout=10.0)
        first.wait(timeout=5.0)
    finally:
        hold_file.unlink(missing_ok=True)
        if verifier_pid is not None and _is_pid_alive(verifier_pid):
            try:
                os.kill(verifier_pid, signal.SIGKILL)
            except OSError:
                pass
        if first.poll() is None:
            os.killpg(first.pid, signal.SIGKILL)
            first.wait(timeout=5.0)

    _wait_for_flock_free(deploy_harness.lock_path)
    persisted = json.loads(deploy_harness.deploy_state_path.read_text(encoding="utf-8"))
    assert persisted["state"] == "verifying_runtime"

    rerun = deploy_harness.run_deploy(
        pm2_names="tg_autobusbusbot_new",
        allow_partial_shared_reload=True,
    )
    assert rerun.returncode == 76
    assert "incomplete_deploy=detected" in rerun.stderr
    assert "verifying_runtime" in rerun.stderr


@pytest.mark.parametrize("kill_sig", [signal.SIGHUP, signal.SIGTERM])
def test_ssh_session_signal_during_preflight_releases_lock_and_allows_clean_rerun(
    deploy_harness,
    kill_sig,
):
    deploy_harness.start_managed_listener("tg_autobusbusbot_new")
    hold_file = deploy_harness.root / "hold_sig.flag"
    entered_file = deploy_harness.root / "entered_sig.flag"
    hold_file.write_text("hold\n", encoding="utf-8")

    first = deploy_harness.spawn_deploy(
        pm2_names="tg_autobusbusbot_new",
        allow_partial_shared_reload=True,
        extra_env={
            "TEST_HOLD_ON_PREFLIGHT_PORTS": str(hold_file),
            "TEST_ENTERED_PREFLIGHT_PORTS": str(entered_file),
        },
    )
    try:
        _wait_for_path(entered_file, timeout=10.0)
        assert _is_flock_busy(deploy_harness.lock_path)
        os.killpg(first.pid, kill_sig)
        first.wait(timeout=5.0)
    finally:
        hold_file.unlink(missing_ok=True)

    _wait_for_flock_free(deploy_harness.lock_path)
    assert (deploy_harness.remote_dir / "REVISION").read_text(encoding="utf-8").strip() == "0000000"
    assert "v0-old-prod" in (deploy_harness.remote_dir / "main.py").read_text(encoding="utf-8")

    rerun = deploy_harness.run_deploy(
        pm2_names="tg_autobusbusbot_new",
        allow_partial_shared_reload=True,
    )
    assert rerun.returncode == 0, f"stdout={rerun.stdout}\nstderr={rerun.stderr}"
    assert (deploy_harness.remote_dir / "REVISION").read_text(encoding="utf-8").strip() == deploy_harness.head_short()


# =============================================================================
# 6. Preflight failures & corrupted/incomplete artifacts leave production untouched
# =============================================================================


def test_preflight_steady_state_failure_does_not_mutate_production(deploy_harness):
    deploy_harness.start_managed_listener("tg_autobusbusbot_new", as_legacy=True)
    before_main = (deploy_harness.remote_dir / "main.py").read_text(encoding="utf-8")

    result = deploy_harness.run_deploy(
        pm2_names="tg_autobusbusbot_new",
        allow_partial_shared_reload=True,
    )

    assert result.returncode != 0
    assert "Refusing normal deploy: finish the rolling migration" in result.stderr
    assert (deploy_harness.remote_dir / "REVISION").read_text(encoding="utf-8").strip() == "0000000"
    assert (deploy_harness.remote_dir / "main.py").read_text(encoding="utf-8") == before_main
    assert not any(call and call[0] == "startOrReload" for call in deploy_harness.read_pm2_calls())
    assert not deploy_harness.deploy_state_path.exists()
    assert list(deploy_harness.vps_base.glob(f"{deploy_harness.stage_prefix}*")) == []


def test_preflight_py_compile_syntax_error_does_not_mutate_production(deploy_harness):
    deploy_harness.commit_and_push_change("broken_syntax.py", "def broken(:\n    pass\n", "add syntax error")
    before_main = (deploy_harness.remote_dir / "main.py").read_text(encoding="utf-8")

    result = deploy_harness.run_deploy(
        pm2_names="tg_autobusbusbot_new",
        allow_partial_shared_reload=True,
    )

    assert result.returncode != 0
    assert "SyntaxError" in result.stderr
    assert not (deploy_harness.remote_dir / "broken_syntax.py").exists()
    assert (deploy_harness.remote_dir / "REVISION").read_text(encoding="utf-8").strip() == "0000000"
    assert (deploy_harness.remote_dir / "main.py").read_text(encoding="utf-8") == before_main
    assert deploy_harness.read_pm2_calls() == []


def test_preflight_missing_runtime_secret_does_not_mutate_production(deploy_harness):
    filtered = [
        line
        for line in deploy_harness.runtime_env_path.read_text(encoding="utf-8").splitlines()
        if not line.startswith("TELEGRAM_AUTOBUSBUSBOT_TOKEN=")
    ]
    deploy_harness.runtime_env_path.write_text("\n".join(filtered) + "\n", encoding="utf-8")
    before_main = (deploy_harness.remote_dir / "main.py").read_text(encoding="utf-8")

    result = deploy_harness.run_deploy(
        pm2_names="tg_autobusbusbot_new",
        allow_partial_shared_reload=True,
    )

    assert result.returncode != 0
    assert "missing_runtime_secret:TELEGRAM_AUTOBUSBUSBOT_TOKEN" in result.stdout
    assert (deploy_harness.remote_dir / "REVISION").read_text(encoding="utf-8").strip() == "0000000"
    assert (deploy_harness.remote_dir / "main.py").read_text(encoding="utf-8") == before_main
    assert deploy_harness.read_pm2_calls() == []


def test_preflight_cutover_failure_in_rename_mode_does_not_mutate_production(deploy_harness):
    state = deploy_harness.load_pm2_state()
    legacy = json.loads(json.dumps(state["tg_autobusbusbot_new"]))
    legacy["name"] = "psy5d_new"
    state["psy5d_new"] = legacy
    deploy_harness.save_pm2_state(state)
    before_main = (deploy_harness.remote_dir / "main.py").read_text(encoding="utf-8")

    result = deploy_harness.run_deploy(pm2_names="tg_autobusbusbot_new", allow_rename=True)

    assert result.returncode != 0
    assert "both_migration_processes_active:tg_autobusbusbot_new:psy5d_new" in result.stderr
    assert (deploy_harness.remote_dir / "REVISION").read_text(encoding="utf-8").strip() == "0000000"
    assert (deploy_harness.remote_dir / "main.py").read_text(encoding="utf-8") == before_main
    assert not any(call and call[0] in ("stop", "startOrReload", "delete") for call in deploy_harness.read_pm2_calls())


@pytest.mark.parametrize(
    ("corrupt_mode", "expected_reason"),
    [
        ("truncate", "archive_size_mismatch"),
        ("flip_byte", "archive_sha256_mismatch"),
    ],
)
def test_corrupted_or_truncated_stream_rejected_before_mutating_remote_dir(
    deploy_harness,
    corrupt_mode,
    expected_reason,
):
    before_main = (deploy_harness.remote_dir / "main.py").read_text(encoding="utf-8")

    result = deploy_harness.run_deploy(
        pm2_names="tg_autobusbusbot_new",
        allow_partial_shared_reload=True,
        extra_env={"TEST_SSH_CORRUPT_MODE": corrupt_mode},
    )

    assert result.returncode != 0
    assert "artifact_integrity=failed" in result.stderr
    assert expected_reason in result.stderr
    assert (deploy_harness.remote_dir / "REVISION").read_text(encoding="utf-8").strip() == "0000000"
    assert (deploy_harness.remote_dir / "main.py").read_text(encoding="utf-8") == before_main
    assert deploy_harness.read_pm2_calls() == []
    assert not _is_flock_busy(deploy_harness.lock_path)
    assert list(deploy_harness.vps_base.glob(f"{deploy_harness.stage_prefix}*")) == []


def test_incomplete_traversal_and_wrong_commit_archives_fail_closed(tmp_path):
    incomplete_tar = tmp_path / "incomplete.tar.gz"
    with tarfile.open(incomplete_tar, "w:gz") as archive:
        data = b"print('ok')\n"
        info = tarfile.TarInfo("main.py")
        info.size = len(data)
        archive.addfile(info, io.BytesIO(data))
    with pytest.raises(deploy_safety.DeploySafetyError, match="missing_required_archive_files"):
        deploy_safety.inspect_archive(incomplete_tar)

    traversal_tar = tmp_path / "traversal.tar.gz"
    with tarfile.open(traversal_tar, "w:gz") as archive:
        data = b"evil\n"
        info = tarfile.TarInfo("../escape.py")
        info.size = len(data)
        archive.addfile(info, io.BytesIO(data))
    with pytest.raises(deploy_safety.DeploySafetyError, match="path_traversal_tar_member"):
        deploy_safety.inspect_archive(traversal_tar)

    symlink_tar = tmp_path / "symlink.tar.gz"
    with tarfile.open(symlink_tar, "w:gz") as archive:
        info = tarfile.TarInfo("evil_link")
        info.type = tarfile.SYMTYPE
        info.linkname = "/etc/passwd"
        archive.addfile(info)
    with pytest.raises(deploy_safety.DeploySafetyError, match="unsafe_tar_symlink"):
        deploy_safety.inspect_archive(symlink_tar)

    non_git_tar = tmp_path / "non_git.tar.gz"
    with tarfile.open(non_git_tar, "w:gz") as archive:
        for req in deploy_safety.required_archive_files("ecosystem.config.js"):
            payload = b"ok\n"
            info = tarfile.TarInfo(req)
            info.size = len(payload)
            archive.addfile(info, io.BytesIO(payload))
    with pytest.raises(deploy_safety.DeploySafetyError, match="archive_commit_mismatch"):
        deploy_safety.inspect_archive(non_git_tar, expected_full_sha="a" * 40)


# =============================================================================
# 7. Fail-closed port conflicts & strict owner verification (Remark #6)
# =============================================================================


@pytest.mark.parametrize("allow_rename", [False, True])
def test_foreign_process_port_conflict_fails_closed_without_killing_process(
    deploy_harness,
    allow_rename,
):
    target_entry = next(
        e for e in deploy_harness.registry["instances"] if e["pm2_name"] == "tg_autobusbusbot_new"
    )
    if allow_rename:
        state = deploy_harness.load_pm2_state()
        legacy = state.pop("tg_autobusbusbot_new")
        legacy["name"] = "psy5d_new"
        state["psy5d_new"] = legacy
        deploy_harness.save_pm2_state(state)

    foreign_proc = deploy_harness.start_foreign_listener(target_entry["port"])
    before_main = (deploy_harness.remote_dir / "main.py").read_text(encoding="utf-8")

    result = deploy_harness.run_deploy(
        pm2_names="tg_autobusbusbot_new",
        allow_rename=allow_rename,
        allow_partial_shared_reload=(not allow_rename),
    )

    assert result.returncode != 0
    assert "port_preflight=failed" in result.stdout
    assert "port_conflict_foreign_process:tg_autobusbusbot_new" in result.stdout
    assert foreign_proc.poll() is None
    _wait_for_port_accepting(target_entry["port"], timeout=1.0)
    assert (deploy_harness.remote_dir / "REVISION").read_text(encoding="utf-8").strip() == "0000000"
    assert (deploy_harness.remote_dir / "main.py").read_text(encoding="utf-8") == before_main
    assert not any(call and call[0] in ("stop", "startOrReload", "delete") for call in deploy_harness.read_pm2_calls())


def test_unmanaged_pm2_bot_on_target_port_fails_closed_without_killing(deploy_harness):
    target_entry = next(
        e for e in deploy_harness.registry["instances"] if e["pm2_name"] == "tg_autobusbusbot_new"
    )
    unmanaged_proc = deploy_harness.start_foreign_listener(target_entry["port"])

    state = deploy_harness.load_pm2_state()
    state["vitaliy_bot"] = {
        "name": "vitaliy_bot",
        "pid": unmanaged_proc.pid,
        "pm2_env": {
            "status": "online",
            "pid": unmanaged_proc.pid,
            "pm_exec_path": "/root/telegram_bots/vitaliy_bot/main.py",
            "env": {},
        },
    }
    deploy_harness.save_pm2_state(state)

    result = deploy_harness.run_deploy(
        pm2_names="tg_autobusbusbot_new",
        allow_partial_shared_reload=True,
    )

    assert result.returncode != 0
    assert "port_conflict_unmanaged_pm2:tg_autobusbusbot_new" in result.stdout
    assert "owner=vitaliy_bot" in result.stdout
    assert unmanaged_proc.poll() is None
    assert (deploy_harness.remote_dir / "REVISION").read_text(encoding="utf-8").strip() == "0000000"


def test_port_safety_strict_fail_closed_matrix(deploy_harness, tmp_path):
    registry = deploy_harness.registry
    apps = deploy_safety.load_ecosystem_apps(deploy_harness.repo_dir / "ecosystem.config.js")
    tg_port = next(e["port"] for e in registry["instances"] if e["pm2_name"] == "tg_autobusbusbot_new")
    max_port = next(
        e["port"] for e in registry["instances"] if e["pm2_name"] == "max_se13639182_bot_legacy"
    )
    snapshot = deploy_harness.load_pm2_state()

    # 1. Both lsof and ss unavailable -> fail-closed.
    with pytest.raises(deploy_safety.DeploySafetyError, match="port_inspector_unavailable"):
        deploy_safety.discover_tcp_listeners(tg_port, which_fn=lambda _name: None)

    # 2. ss returns LISTEN socket without pid= -> fail-closed.
    with pytest.raises(deploy_safety.DeploySafetyError, match="ss_listener_pid_inaccessible"):
        deploy_safety.discover_tcp_listeners(
            tg_port,
            which_fn=lambda name: "/usr/bin/ss" if name == "ss" else None,
            run_fn=lambda cmd, **_kw: subprocess.CompletedProcess(
                cmd, 0, stdout=f"LISTEN 0 128 0.0.0.0:{tg_port} 0.0.0.0:*\n", stderr=""
            ),
            loopback_probe_fn=lambda _p: False,
        )

    # 3. lsof hides socket owned by another UID, but loopback TCP probe connects -> fail-closed.
    with pytest.raises(deploy_safety.DeploySafetyError, match="unattributed_active_tcp_listener"):
        deploy_safety.discover_tcp_listeners(
            tg_port,
            which_fn=lambda name: "/usr/sbin/lsof" if name == "lsof" else None,
            run_fn=lambda cmd, **_kw: subprocess.CompletedProcess(cmd, 1, stdout="", stderr=""),
            loopback_probe_fn=lambda _p: True,
        )

    # 4. Unreadable /proc/<pid>/environ fails closed (no silent pass!).
    fake_proc = tmp_path / "fake_proc"
    pid_dir = fake_proc / "4242"
    pid_dir.mkdir(parents=True)
    (pid_dir / "status").write_text("Uid:\t1000\t1000\nPPid:\t1\n", encoding="utf-8")
    (pid_dir / "cmdline").write_bytes(b"python\x00main.py\x00")
    # Missing environ simulates unreadable /proc/<pid>/environ.
    with pytest.raises(deploy_safety.DeploySafetyError, match="process_environ_unverifiable"):
        deploy_safety.inspect_process(4242, proc_root=fake_proc)

    # 5. Relative main.py or `-m max_messenger_bot.app` with missing cwd MUST fail closed!
    own_tg_pid = snapshot["tg_autobusbusbot_new"]["pid"]
    _, rel_cwd_errors = deploy_safety.verify_ports_safety(
        registry,
        apps,
        ["tg_autobusbusbot_new"],
        mode="normal",
        remote_dir=deploy_harness.remote_dir,
        snapshot_loader=lambda: snapshot,
        listener_discoverer=lambda _p: [deploy_safety.ListenerRecord(pid=own_tg_pid, source="lsof")],
        process_inspector=lambda pid: deploy_safety.ProcessInfo(
            pid=pid,
            ppid=1,
            uid=os.geteuid(),
            user="tester",
            argv=(sys.executable, "main.py"),
            cmdline=f"{sys.executable} main.py",
            cwd=None,
            environ_routing={"APP_PORT": str(tg_port), "BOT_INSTANCE_ID": "tg_autobusbusbot_new"},
            environ_available=True,
        ),
    )
    assert any("port_owner_command_mismatch:tg_autobusbusbot_new" in err for err in rel_cwd_errors)

    own_max_pid = snapshot["max_se13639182_bot_legacy"]["pid"]
    _, max_cwd_errors = deploy_safety.verify_ports_safety(
        registry,
        apps,
        ["max_se13639182_bot_legacy"],
        mode="normal",
        remote_dir=deploy_harness.remote_dir,
        snapshot_loader=lambda: snapshot,
        listener_discoverer=lambda _p: [deploy_safety.ListenerRecord(pid=own_max_pid, source="lsof")],
        process_inspector=lambda pid: deploy_safety.ProcessInfo(
            pid=pid,
            ppid=1,
            uid=os.geteuid(),
            user="tester",
            argv=(sys.executable, "-m", "max_messenger_bot.app"),
            cmdline=f"{sys.executable} -m max_messenger_bot.app",
            cwd=None,
            environ_routing={
                "MAX_APP_PORT": str(max_port),
                "BOT_INSTANCE_ID": "max_se13639182_bot_legacy",
            },
            environ_available=True,
        ),
    )
    assert any("port_owner_command_mismatch:max_se13639182_bot_legacy" in err for err in max_cwd_errors)

    # 6. Missing BOT_INSTANCE_ID in normal mode on Linux /proc fails closed,
    #    while missing BOT_INSTANCE_ID on a real legacy process in rename mode (with matching APP_PORT) passes!
    _, missing_id_errors = deploy_safety.verify_ports_safety(
        registry,
        apps,
        ["tg_autobusbusbot_new"],
        mode="normal",
        remote_dir=deploy_harness.remote_dir,
        snapshot_loader=lambda: snapshot,
        listener_discoverer=lambda _p: [deploy_safety.ListenerRecord(pid=own_tg_pid, source="ss")],
        process_inspector=lambda pid: deploy_safety.ProcessInfo(
            pid=pid,
            ppid=1,
            uid=os.geteuid(),
            user="tester",
            argv=(sys.executable, str(deploy_harness.remote_dir / "main.py")),
            cmdline=f"{sys.executable} {deploy_harness.remote_dir / 'main.py'}",
            cwd=str(deploy_harness.remote_dir),
            environ_routing={"APP_PORT": str(tg_port)},
            environ_available=True,
        ),
    )
    assert any("port_owner_missing_instance_id:tg_autobusbusbot_new" in err for err in missing_id_errors)

    legacy_snapshot = json.loads(json.dumps(snapshot))
    legacy_proc = legacy_snapshot.pop("tg_autobusbusbot_new")
    legacy_proc["name"] = "psy5d_new"
    legacy_proc["pm2_env"]["env"].pop("BOT_INSTANCE_ID", None)
    legacy_snapshot["psy5d_new"] = legacy_proc
    _, legacy_ok_errors = deploy_safety.verify_ports_safety(
        registry,
        apps,
        ["tg_autobusbusbot_new"],
        mode="rename",
        remote_dir=deploy_harness.remote_dir,
        snapshot_loader=lambda: legacy_snapshot,
        listener_discoverer=lambda _p: [deploy_safety.ListenerRecord(pid=own_tg_pid, source="ss")],
        process_inspector=lambda pid: deploy_safety.ProcessInfo(
            pid=pid,
            ppid=1,
            uid=os.geteuid(),
            user="tester",
            argv=(sys.executable, str(deploy_harness.remote_dir / "main.py")),
            cmdline=f"{sys.executable} {deploy_harness.remote_dir / 'main.py'}",
            cwd=str(deploy_harness.remote_dir),
            environ_routing={"APP_PORT": str(tg_port)},
            environ_available=True,
        ),
    )
    assert legacy_ok_errors == []

    # 7. Missing APP_PORT in Linux /proc fails closed in both modes.
    _, missing_port_env_errors = deploy_safety.verify_ports_safety(
        registry,
        apps,
        ["tg_autobusbusbot_new"],
        mode="normal",
        remote_dir=deploy_harness.remote_dir,
        snapshot_loader=lambda: snapshot,
        listener_discoverer=lambda _p: [deploy_safety.ListenerRecord(pid=own_tg_pid, source="ss")],
        process_inspector=lambda pid: deploy_safety.ProcessInfo(
            pid=pid,
            ppid=1,
            uid=os.geteuid(),
            user="tester",
            argv=(sys.executable, str(deploy_harness.remote_dir / "main.py")),
            cmdline=f"{sys.executable} {deploy_harness.remote_dir / 'main.py'}",
            cwd=str(deploy_harness.remote_dir),
            environ_routing={"BOT_INSTANCE_ID": "tg_autobusbusbot_new"},
            environ_available=True,
        ),
    )
    assert any("port_owner_missing_port_env:tg_autobusbusbot_new" in err for err in missing_port_env_errors)

    # 8. Another managed PM2 instance owns the port -> fail-closed.
    other_pid = snapshot["tg_someonewithyou01_bot_new"]["pid"]
    _, other_mgr_errors = deploy_safety.verify_ports_safety(
        registry,
        apps,
        ["tg_autobusbusbot_new"],
        mode="normal",
        remote_dir=deploy_harness.remote_dir,
        snapshot_loader=lambda: snapshot,
        listener_discoverer=lambda _p: [deploy_safety.ListenerRecord(pid=other_pid, source="lsof")],
        process_inspector=lambda pid: deploy_safety.ProcessInfo(
            pid=pid,
            ppid=1,
            uid=os.geteuid(),
            user="tester",
            argv=(sys.executable, str(deploy_harness.remote_dir / "main.py")),
            cmdline=f"{sys.executable} {deploy_harness.remote_dir / 'main.py'}",
            cwd=str(deploy_harness.remote_dir),
            environ_routing={"APP_PORT": str(tg_port), "BOT_INSTANCE_ID": "tg_autobusbusbot_new"},
            environ_available=True,
        ),
    )
    assert any("port_conflict_other_managed_pm2:tg_autobusbusbot_new" in err for err in other_mgr_errors)

    # 9. Listener matches PM2 PID, but OS command line is nginx (recycled PID) -> fail-closed.
    _, cmd_errors = deploy_safety.verify_ports_safety(
        registry,
        apps,
        ["tg_autobusbusbot_new"],
        mode="normal",
        remote_dir=deploy_harness.remote_dir,
        snapshot_loader=lambda: snapshot,
        listener_discoverer=lambda _p: [deploy_safety.ListenerRecord(pid=own_tg_pid, source="lsof")],
        process_inspector=lambda pid: deploy_safety.ProcessInfo(
            pid=pid,
            ppid=1,
            uid=os.geteuid(),
            user="tester",
            argv=("/usr/sbin/nginx", "-g", "daemon off;"),
            cmdline="/usr/sbin/nginx -g daemon off;",
            cwd="/",
            environ_routing={"APP_PORT": str(tg_port), "BOT_INSTANCE_ID": "tg_autobusbusbot_new"},
            environ_available=True,
        ),
    )
    assert any("port_owner_command_mismatch:tg_autobusbusbot_new" in err for err in cmd_errors)
