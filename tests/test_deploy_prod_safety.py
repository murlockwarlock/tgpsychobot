from __future__ import annotations

import fcntl
import io
import json
import os
from pathlib import Path
import re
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
        self.lock_path = self.vps_base / ".deploy_prod.lock"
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
        # Isolated fake ssh shim that runs the remote command locally via POSIX /bin/sh.
        # Hard-refuses any host other than isolated-test.invalid.
        _write_executable(
            self.bin_dir / "ssh",
            f"""#!{sys.executable}
import os
import subprocess
import sys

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
try:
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
        Path(entered_file).write_text(str(os.getpid()), encoding="utf-8")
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
                # Cutover: derive canonical entry from template saved in env/state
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

        # Wrapper around real Python for PROD_REMOTE_PY: records verbatim argv and
        # shortens only --startup-settle-seconds 30 / --settle-seconds 3 to 0
        # so real verify_prod_runtime.py and cutover_bot_instance.py run fast.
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

hold_stage = os.environ.get("TEST_HOLD_ON_PREFLIGHT_PORTS", "")
entered_stage = os.environ.get("TEST_ENTERED_PREFLIGHT_PORTS", "")
if hold_stage and any("preflight-ports" == a for a in orig_argv):
    if entered_stage:
        Path(entered_stage).write_text(str(os.getpid()), encoding="utf-8")
    deadline = time.monotonic() + 20.0
    while Path(hold_stage).exists() and time.monotonic() < deadline:
        time.sleep(0.05)

rewritten = list(orig_argv)
first_arg = rewritten[0] if rewritten else ""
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

        # Fast sleep shim in isolated test PATH that records real sleep arguments.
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

        # Copy canonical deploy & verifier scripts verbatim into isolated repo.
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

        # Initialize bare origin + main branch cleanly synced.
        subprocess.run(["git", "init", "--bare", str(self.origin_dir)], check=True, capture_output=True)
        subprocess.run(["git", "init", "-b", "main"], cwd=self.repo_dir, check=True, capture_output=True)
        subprocess.run(["git", "config", "user.email", "test@example.invalid"], cwd=self.repo_dir, check=True)
        subprocess.run(["git", "config", "user.name", "Test Bot"], cwd=self.repo_dir, check=True)
        subprocess.run(["git", "add", "."], cwd=self.repo_dir, check=True)
        subprocess.run(["git", "commit", "-m", "initial candidate"], cwd=self.repo_dir, check=True, capture_output=True)
        subprocess.run(["git", "remote", "add", "origin", str(self.origin_dir)], cwd=self.repo_dir, check=True)
        subprocess.run(["git", "push", "-u", "origin", "main"], cwd=self.repo_dir, check=True, capture_output=True)

        # Seed initial production REMOTE_DIR with OLD revision + untracked runtime data.
        (self.remote_dir / "main.py").write_text(listener_bot_code.replace("v1-candidate", "v0-old-prod"), encoding="utf-8")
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

    def start_managed_listener(self, pm2_name: str, *, as_legacy: bool = False) -> subprocess.Popen[bytes]:
        entry = next(e for e in self.registry["instances"] if e["pm2_name"] == pm2_name)
        port = entry["port"]
        state = self.load_pm2_state()
        proc_env = dict(state[pm2_name]["pm2_env"]["env"])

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
        env["BOT_INSTANCE_ID"] = entry.get("bot_instance_id") or pm2_name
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
        env["PROD_REMOTE_LOCK_PATH"] = str(self.lock_path)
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
        extra_env: dict[str, str] | None = None,
        repo_dir: Path | None = None,
    ) -> subprocess.CompletedProcess[str]:
        overrides = dict(extra_env or {})
        if pm2_names is not None:
            overrides["PROD_PM2_NAMES"] = pm2_names
        if allow_rename:
            overrides["PROD_ALLOW_PM2_RENAME"] = "1"
        return subprocess.run(
            ["bash", "deploy_prod.sh"],
            cwd=repo_dir or self.repo_dir,
            env=self.build_env(overrides),
            capture_output=True,
            text=True,
            check=False,
        )

    def clone_second_operator_repo(self) -> Path:
        second_repo = self.root / "repo_operator_b"
        subprocess.run(
            ["git", "clone", "-b", "main", str(self.origin_dir), str(second_repo)],
            check=True,
            capture_output=True,
        )
        return second_repo

    def spawn_deploy(
        self,
        *,
        pm2_names: str | None = None,
        allow_rename: bool = False,
        extra_env: dict[str, str] | None = None,
    ) -> subprocess.Popen[str]:
        overrides = dict(extra_env or {})
        if pm2_names is not None:
            overrides["PROD_PM2_NAMES"] = pm2_names
        if allow_rename:
            overrides["PROD_ALLOW_PM2_RENAME"] = "1"
        return subprocess.Popen(
            ["bash", "deploy_prod.sh"],
            cwd=self.repo_dir,
            env=self.build_env(overrides),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )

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
# 1. Static safety & contract invariants
# =============================================================================


def test_deploy_prod_has_no_blind_port_kill_loop():
    script = (REPO_ROOT / "deploy_prod.sh").read_text(encoding="utf-8")
    assert "{8080..8100}" not in script
    assert "kill -9" not in script
    assert "lsof -t -i" not in script
    assert "preflight-ports" in script
    assert "apply-archive" in script
    assert "deploy_lock=busy" in script


def test_partial_pm2_names_discloses_shared_directory_non_isolation(deploy_harness):
    result = subprocess.run(
        [
            sys.executable,
            "scripts/deploy_safety.py",
            "analyze-targets",
            "--registry",
            "config/bot_instances.json",
            "--pm2-config",
            "ecosystem.config.js",
            "--pm2-names",
            "tg_autobusbusbot_new",
            "--mode",
            "normal",
            "--remote-dir",
            "/root/telegram_bots/newbots",
        ],
        cwd=deploy_harness.repo_dir,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0
    assert "partial_reload=yes" in result.stdout
    assert "NOT an isolated single-instance deploy" in result.stderr
    assert "shared across all managed instances" in result.stderr


# =============================================================================
# 2. Normal & Rename E2E with real managed TCP listeners and runtime data
# =============================================================================


def test_normal_deploy_with_real_managed_listeners_preserves_runtime_and_verifies(deploy_harness):
    tg_proc = deploy_harness.start_managed_listener("tg_autobusbusbot_new")
    max_proc = deploy_harness.start_managed_listener("max_se13639182_bot_legacy")
    unmanaged_proc = deploy_harness.start_foreign_listener(deploy_harness.extra_free_port)

    # Register unmanaged external bot (vitaliy_bot) on its own port in PM2 state.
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
        extra_env={"TEST_PM2_SPAWN_DETACHED_DAEMON": str(daemon_pid_file)},
    )

    try:
        assert result.returncode == 0, f"stdout={result.stdout}\nstderr={result.stderr}"
        assert "Deploy complete." in result.stdout
        assert "deploy_lock=acquired" in result.stdout
        assert "port_preflight=ok checked=2" in result.stdout
        assert "verification=ok" in result.stdout
        assert "NOT an isolated single-instance deploy" in result.stderr

        # Candidate applied and REVISION updated cleanly.
        assert (deploy_harness.remote_dir / "REVISION").read_text(encoding="utf-8").strip() == expected_rev
        assert "v1-candidate" in (deploy_harness.remote_dir / "main.py").read_text(encoding="utf-8")

        # Untracked runtime data preserved untouched.
        assert (deploy_harness.remote_dir / "system_prompts" / "client_prompt.txt").read_text(encoding="utf-8") == "KEEP-ME\n"
        assert (deploy_harness.remote_dir / "chroma_db_custom" / "index.bin").read_text(encoding="utf-8") == "VECTOR-DATA\n"
        assert (deploy_harness.remote_dir / "logs" / "history.log").read_text(encoding="utf-8") == "OLD-LOG-HISTORY\n"

        # Managed listeners and unmanaged external bot were NOT killed by port safety check.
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
        verify_calls = [call for call in py_calls if any(a.endswith("verify_prod_runtime.py") for a in call) and "--log-baseline" in call]
        assert len(verify_calls) == 1
        assert "--startup-settle-seconds" in verify_calls[0]
        assert verify_calls[0][verify_calls[0].index("--startup-settle-seconds") + 1] == "30"
        baseline_arg = verify_calls[0][verify_calls[0].index("--log-baseline") + 1]
        assert not Path(baseline_arg).exists(), "log baseline temp file must be cleaned up by EXIT trap"
        assert "10" in deploy_harness.sleep_log.read_text(encoding="utf-8").splitlines()

        # No staging directory left behind.
        assert list(deploy_harness.vps_base.glob("tgpsychobot-deploy-stage-*")) == []

        # O_CLOEXEC proof: even while detached child daemon spawned by pm2 is alive,
        # deploy lock was released cleanly when deploy exited!
        assert daemon_pid_file.exists()
        daemon_pid = int(daemon_pid_file.read_text(encoding="utf-8").strip())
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

        # Omit PROD_PM2_NAMES so deploy_prod.sh resolves all 17 managed instances canonically.
        result = harness.run_deploy(pm2_names=None)

        assert result.returncode == 0, f"stdout={result.stdout}\nstderr={result.stderr}"
        assert "partial_reload=no" in result.stdout
        assert "NOT an isolated single-instance deploy" not in result.stderr
        assert "port_preflight=ok checked=17" in result.stdout
        assert "migrations_checked=15" in result.stdout
        assert "verification=ok" in result.stdout
        assert "Deploy complete." in result.stdout
        assert (harness.remote_dir / "REVISION").read_text(encoding="utf-8").strip() == expected_rev
        assert tg_proc.poll() is None
        assert max_proc.poll() is None
    finally:
        harness.close()


def test_rename_cutover_deploy_with_real_legacy_listener(deploy_harness):
    legacy_proc = deploy_harness.start_managed_listener("tg_autobusbusbot_new", as_legacy=True)
    expected_rev = deploy_harness.head_short()

    result = deploy_harness.run_deploy(
        pm2_names="tg_autobusbusbot_new",
        allow_rename=True,
    )

    assert result.returncode == 0, f"stdout={result.stdout}\nstderr={result.stderr}"
    assert "cutover_preflight=ok pm2=tg_autobusbusbot_new state=ready_for_cutover" in result.stdout
    assert "port_preflight=ok checked=1" in result.stdout
    assert "cutover=ok pm2=tg_autobusbusbot_new result=migrated" in result.stdout
    assert "Deploy complete." in result.stdout
    assert (deploy_harness.remote_dir / "REVISION").read_text(encoding="utf-8").strip() == expected_rev
    assert "v1-candidate" in (deploy_harness.remote_dir / "main.py").read_text(encoding="utf-8")

    # Legacy process deleted after verification; canonical process now present and online.
    final_state = deploy_harness.load_pm2_state()
    assert "tg_autobusbusbot_new" in final_state
    assert "psy5d_new" not in final_state
    assert legacy_proc.poll() is None  # Port safety did not kill it; fake pm2 managed lifecycle.
    assert not _is_flock_busy(deploy_harness.lock_path)


# =============================================================================
# 3. Server-side serialization: two concurrent deploys (normal+normal, normal+rename)
# =============================================================================


@pytest.mark.parametrize("second_mode", ["normal", "rename"])
@pytest.mark.parametrize("hold_phase", ["preflight", "pm2"])
def test_concurrent_deploys_blocked_by_unified_server_lock(
    deploy_harness,
    second_mode,
    hold_phase,
):
    deploy_harness.start_managed_listener("tg_autobusbusbot_new")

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

    # Start deploy #1 and pause while holding the VPS flock (either in preflight or PM2).
    first = deploy_harness.spawn_deploy(
        pm2_names="tg_autobusbusbot_new",
        extra_env=extra_env,
    )
    try:
        _wait_for_path(entered_file, timeout=10.0)
        assert _is_flock_busy(deploy_harness.lock_path)
        if hold_phase == "preflight":
            # Lock already covers preflight BEFORE any production files are modified.
            assert (deploy_harness.remote_dir / "REVISION").read_text(encoding="utf-8").strip() == "0000000"

        # Record PM2 calls count before concurrent second deploy starts.
        calls_before_second = len(deploy_harness.read_pm2_calls())

        # Concurrent deploy #2 from a SEPARATE operator clone (proving the lock
        # lives on the VPS rather than the operator's machine) in either normal
        # or rename mode must fail-closed on the SAME server lock without
        # touching REMOTE_DIR or PM2!
        second_operator_repo = deploy_harness.clone_second_operator_repo()
        second = deploy_harness.run_deploy(
            pm2_names="tg_autobusbusbot_new",
            allow_rename=(second_mode == "rename"),
            repo_dir=second_operator_repo,
        )
        assert second.returncode == 75
        assert "deploy_lock=busy" in second.stderr
        assert "Refusing concurrent deploy" in second.stderr
        assert len(deploy_harness.read_pm2_calls()) == calls_before_second
        if hold_phase == "preflight":
            assert (deploy_harness.remote_dir / "REVISION").read_text(encoding="utf-8").strip() == "0000000"
            assert "v0-old-prod" in (deploy_harness.remote_dir / "main.py").read_text(encoding="utf-8")

        # Release deploy #1 and confirm clean completion.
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

    assert not _is_flock_busy(deploy_harness.lock_path)


# =============================================================================
# 4. SSH disconnect / abrupt crash releases kernel flock & allows clean re-run
# =============================================================================


@pytest.mark.parametrize("kill_sig", [signal.SIGHUP, signal.SIGTERM, signal.SIGKILL])
def test_ssh_interruption_releases_lock_and_allows_clean_rerun(deploy_harness, kill_sig):
    deploy_harness.start_managed_listener("tg_autobusbusbot_new")

    hold_file = deploy_harness.root / "hold_preflight.flag"
    entered_file = deploy_harness.root / "entered_preflight.flag"
    hold_file.write_text("hold\n", encoding="utf-8")

    first = deploy_harness.spawn_deploy(
        pm2_names="tg_autobusbusbot_new",
        extra_env={
            "TEST_HOLD_ON_PREFLIGHT_PORTS": str(hold_file),
            "TEST_ENTERED_PREFLIGHT_PORTS": str(entered_file),
        },
    )
    try:
        _wait_for_path(entered_file, timeout=10.0)
        assert _is_flock_busy(deploy_harness.lock_path)

        # Simulate abrupt SSH disconnect / crash by killing the entire deploy process group.
        os.killpg(first.pid, kill_sig)
        first.wait(timeout=5.0)
    finally:
        if hold_file.exists():
            hold_file.unlink()

    # Wait briefly for OS kernel to reap process & release flock.
    deadline = time.monotonic() + 3.0
    while _is_flock_busy(deploy_harness.lock_path) and time.monotonic() < deadline:
        time.sleep(0.05)

    assert not _is_flock_busy(deploy_harness.lock_path)
    # Preflight was interrupted BEFORE apply-archive: production untouched!
    assert (deploy_harness.remote_dir / "REVISION").read_text(encoding="utf-8").strip() == "0000000"
    assert "v0-old-prod" in (deploy_harness.remote_dir / "main.py").read_text(encoding="utf-8")
    assert not any(call and call[0] == "startOrReload" for call in deploy_harness.read_pm2_calls())

    # Immediate re-run acquires lock cleanly, purges any stale SIGKILL stage dirs, and succeeds!
    rerun = deploy_harness.run_deploy(pm2_names="tg_autobusbusbot_new")
    assert rerun.returncode == 0, f"stdout={rerun.stdout}\nstderr={rerun.stderr}"
    assert "Deploy complete." in rerun.stdout
    assert (deploy_harness.remote_dir / "REVISION").read_text(encoding="utf-8").strip() == deploy_harness.head_short()
    assert list(deploy_harness.vps_base.glob("tgpsychobot-deploy-stage-*")) == []


# =============================================================================
# 5. Preflight failures leave REMOTE_DIR, REVISION, and PM2 completely untouched
# =============================================================================


def test_preflight_steady_state_failure_does_not_mutate_production(deploy_harness):
    # Put target bot in legacy state so --steady-state fails in normal mode.
    deploy_harness.start_managed_listener("tg_autobusbusbot_new", as_legacy=True)
    before_main = (deploy_harness.remote_dir / "main.py").read_text(encoding="utf-8")

    result = deploy_harness.run_deploy(pm2_names="tg_autobusbusbot_new")

    assert result.returncode != 0
    assert "Refusing normal deploy: finish the rolling migration" in result.stderr
    assert (deploy_harness.remote_dir / "REVISION").read_text(encoding="utf-8").strip() == "0000000"
    assert (deploy_harness.remote_dir / "main.py").read_text(encoding="utf-8") == before_main
    assert not any(call and call[0] == "startOrReload" for call in deploy_harness.read_pm2_calls())
    assert list(deploy_harness.vps_base.glob("tgpsychobot-deploy-stage-*")) == []


def test_preflight_py_compile_syntax_error_does_not_mutate_production(deploy_harness):
    deploy_harness.commit_and_push_change("broken_syntax.py", "def broken(:\n    pass\n", "add syntax error")
    before_main = (deploy_harness.remote_dir / "main.py").read_text(encoding="utf-8")

    result = deploy_harness.run_deploy(pm2_names="tg_autobusbusbot_new")

    assert result.returncode != 0
    assert "SyntaxError" in result.stderr
    assert not (deploy_harness.remote_dir / "broken_syntax.py").exists()
    assert (deploy_harness.remote_dir / "REVISION").read_text(encoding="utf-8").strip() == "0000000"
    assert (deploy_harness.remote_dir / "main.py").read_text(encoding="utf-8") == before_main
    assert deploy_harness.read_pm2_calls() == []


def test_preflight_missing_runtime_secret_does_not_mutate_production(deploy_harness):
    # Remove target bot token from runtime.env.
    filtered = [
        line
        for line in deploy_harness.runtime_env_path.read_text(encoding="utf-8").splitlines()
        if not line.startswith("TELEGRAM_AUTOBUSBUSBOT_TOKEN=")
    ]
    deploy_harness.runtime_env_path.write_text("\n".join(filtered) + "\n", encoding="utf-8")
    before_main = (deploy_harness.remote_dir / "main.py").read_text(encoding="utf-8")

    result = deploy_harness.run_deploy(pm2_names="tg_autobusbusbot_new")

    assert result.returncode != 0
    assert "missing_runtime_secret:TELEGRAM_AUTOBUSBUSBOT_TOKEN" in result.stdout
    assert (deploy_harness.remote_dir / "REVISION").read_text(encoding="utf-8").strip() == "0000000"
    assert (deploy_harness.remote_dir / "main.py").read_text(encoding="utf-8") == before_main
    assert deploy_harness.read_pm2_calls() == []


def test_preflight_cutover_failure_in_rename_mode_does_not_mutate_production(deploy_harness):
    # Put BOTH canonical and legacy processes online -> cutover preflight must reject BEFORE apply!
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


# =============================================================================
# 6. Corrupted or incomplete release artifacts fail-closed without mutation
# =============================================================================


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
        extra_env={"TEST_SSH_CORRUPT_MODE": corrupt_mode},
    )

    assert result.returncode != 0
    assert "artifact_integrity=failed" in result.stderr
    assert expected_reason in result.stderr
    assert (deploy_harness.remote_dir / "REVISION").read_text(encoding="utf-8").strip() == "0000000"
    assert (deploy_harness.remote_dir / "main.py").read_text(encoding="utf-8") == before_main
    assert deploy_harness.read_pm2_calls() == []
    assert list(deploy_harness.vps_base.glob("tgpsychobot-deploy-stage-*")) == []


def test_incomplete_or_traversal_tar_archives_fail_closed(tmp_path):
    # Incomplete archive missing required files.
    incomplete_tar = tmp_path / "incomplete.tar.gz"
    with tarfile.open(incomplete_tar, "w:gz") as archive:
        data = b"print('ok')\n"
        info = tarfile.TarInfo("main.py")
        info.size = len(data)
        archive.addfile(info, io.BytesIO(data))

    with pytest.raises(deploy_safety.DeploySafetyError, match="missing_required_archive_files"):
        deploy_safety.inspect_archive(incomplete_tar)

    # Path traversal archive.
    traversal_tar = tmp_path / "traversal.tar.gz"
    with tarfile.open(traversal_tar, "w:gz") as archive:
        data = b"evil\n"
        info = tarfile.TarInfo("../escape.py")
        info.size = len(data)
        archive.addfile(info, io.BytesIO(data))

    with pytest.raises(deploy_safety.DeploySafetyError, match="path_traversal_tar_member"):
        deploy_safety.inspect_archive(traversal_tar)

    # Symlink escaping target directory.
    symlink_tar = tmp_path / "symlink.tar.gz"
    with tarfile.open(symlink_tar, "w:gz") as archive:
        info = tarfile.TarInfo("evil_link")
        info.type = tarfile.SYMTYPE
        info.linkname = "/etc/passwd"
        archive.addfile(info)

    with pytest.raises(deploy_safety.DeploySafetyError, match="unsafe_tar_symlink"):
        deploy_safety.inspect_archive(symlink_tar)

    # Archive missing or mismatching git commit PAX header fails closed when full SHA is verified.
    non_git_tar = tmp_path / "non_git.tar.gz"
    with tarfile.open(non_git_tar, "w:gz") as archive:
        for req in deploy_safety.required_archive_files("ecosystem.config.js"):
            payload = b"ok\n"
            info = tarfile.TarInfo(req)
            info.size = len(payload)
            archive.addfile(info, io.BytesIO(payload))

    with pytest.raises(deploy_safety.DeploySafetyError, match="archive_commit_mismatch"):
        deploy_safety.inspect_archive(
            non_git_tar,
            expected_full_sha="a" * 40,
        )


# =============================================================================
# 7. Port conflicts (foreign process, unmanaged bot, other managed bot, inspection fail)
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
        # Prepare legacy PM2 entry so cutover preflight passes and reaches port check.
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
    )

    assert result.returncode != 0
    assert "port_preflight=failed" in result.stdout
    assert "port_conflict_foreign_process:tg_autobusbusbot_new" in result.stdout

    # Foreign process MUST remain alive and accepting connections!
    assert foreign_proc.poll() is None
    _wait_for_port_accepting(target_entry["port"], timeout=1.0)

    # Production directory, REVISION, and PM2 lifecycle untouched!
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

    result = deploy_harness.run_deploy(pm2_names="tg_autobusbusbot_new")

    assert result.returncode != 0
    assert "port_conflict_unmanaged_pm2:tg_autobusbusbot_new" in result.stdout
    assert "owner=vitaliy_bot" in result.stdout
    assert unmanaged_proc.poll() is None
    assert (deploy_harness.remote_dir / "REVISION").read_text(encoding="utf-8").strip() == "0000000"


def test_port_safety_unit_fail_closed_cases(deploy_harness):
    registry = deploy_harness.registry
    apps = deploy_safety.load_ecosystem_apps(deploy_harness.repo_dir / "ecosystem.config.js")
    target_port = next(
        e["port"] for e in registry["instances"] if e["pm2_name"] == "tg_autobusbusbot_new"
    )
    snapshot = deploy_harness.load_pm2_state()

    # 1. Both lsof and ss unavailable -> fail-closed.
    with pytest.raises(deploy_safety.DeploySafetyError, match="port_inspector_unavailable"):
        deploy_safety.discover_tcp_listeners(target_port, which_fn=lambda _name: None)

    # 2. ss returns LISTEN socket without pid= (e.g. non-root permission gap) -> fail-closed.
    def fake_ss_no_pid(cmd, **_kwargs):
        return subprocess.CompletedProcess(
            cmd,
            0,
            stdout=f"LISTEN 0 128 0.0.0.0:{target_port} 0.0.0.0:*\n",
            stderr="",
        )

    with pytest.raises(deploy_safety.DeploySafetyError, match="ss_listener_pid_inaccessible"):
        deploy_safety.discover_tcp_listeners(
            target_port,
            which_fn=lambda name: "/usr/bin/ss" if name == "ss" else None,
            run_fn=fake_ss_no_pid,
            loopback_probe_fn=lambda _p: False,
        )

    # 3. lsof hides socket owned by another UID, but loopback TCP probe connects -> fail-closed!
    def fake_lsof_empty(cmd, **_kwargs):
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="")

    with pytest.raises(deploy_safety.DeploySafetyError, match="unattributed_active_tcp_listener"):
        deploy_safety.discover_tcp_listeners(
            target_port,
            which_fn=lambda name: "/usr/sbin/lsof" if name == "lsof" else None,
            run_fn=fake_lsof_empty,
            loopback_probe_fn=lambda _p: True,
        )

    # 4. Another managed PM2 instance owns the port -> fail-closed!
    other_pid = snapshot["tg_someonewithyou01_bot_new"]["pid"]
    _, errors = deploy_safety.verify_ports_safety(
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
            environ_routing={},
        ),
    )
    assert any("port_conflict_other_managed_pm2:tg_autobusbusbot_new" in err for err in errors)

    # 5. Listener matches PM2 PID, but OS command line is NOT main.py (e.g. recycled PID) -> fail-closed!
    own_pid = snapshot["tg_autobusbusbot_new"]["pid"]
    _, cmd_errors = deploy_safety.verify_ports_safety(
        registry,
        apps,
        ["tg_autobusbusbot_new"],
        mode="normal",
        remote_dir=deploy_harness.remote_dir,
        snapshot_loader=lambda: snapshot,
        listener_discoverer=lambda _p: [deploy_safety.ListenerRecord(pid=own_pid, source="lsof")],
        process_inspector=lambda pid: deploy_safety.ProcessInfo(
            pid=pid,
            ppid=1,
            uid=os.geteuid(),
            user="tester",
            argv=("/usr/sbin/nginx", "-g", "daemon off;"),
            cmdline="/usr/sbin/nginx -g daemon off;",
            cwd="/",
            environ_routing={},
        ),
    )
    assert any("port_owner_command_mismatch:tg_autobusbusbot_new" in err for err in cmd_errors)

    # 6. Process owner cannot be inspected -> fail-closed!
    _, unreadable_errors = deploy_safety.verify_ports_safety(
        registry,
        apps,
        ["tg_autobusbusbot_new"],
        mode="normal",
        remote_dir=deploy_harness.remote_dir,
        snapshot_loader=lambda: snapshot,
        listener_discoverer=lambda _p: [deploy_safety.ListenerRecord(pid=own_pid, source="lsof")],
        process_inspector=lambda pid: (_ for _ in ()).throw(
            deploy_safety.DeploySafetyError(f"process_owner_unverifiable:pid={pid}")
        ),
    )
    assert any("port_owner_unverifiable:tg_autobusbusbot_new" in err for err in unreadable_errors)


def test_ecosystem_registry_port_mismatch_rejected_before_ssh(deploy_harness):
    # Break ecosystem.config.js port parity with config/bot_instances.json and commit.
    eco_path = deploy_harness.repo_dir / "ecosystem.config.js"
    broken = eco_path.read_text(encoding="utf-8")
    target_port = next(
        e["port"] for e in deploy_harness.registry["instances"] if e["pm2_name"] == "tg_autobusbusbot_new"
    )
    broken = broken.replace(f'"APP_PORT": {target_port}', '"APP_PORT": 9999', 1)
    deploy_harness.commit_and_push_change("ecosystem.config.js", broken, "mismatch port")

    result = deploy_harness.run_deploy(pm2_names="tg_autobusbusbot_new")

    assert result.returncode != 0
    assert "port_config_mismatch:tg_autobusbusbot_new" in result.stderr
    assert (deploy_harness.remote_dir / "REVISION").read_text(encoding="utf-8").strip() == "0000000"
    assert deploy_harness.read_pm2_calls() == []
