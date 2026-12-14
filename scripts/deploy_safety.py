#!/usr/bin/env python3
"""Canonical safety helpers for deploy_prod.sh.

Single source of truth for:
- Canonical server-side lock, transaction state, and staging path derivation
  from os.path.realpath(REMOTE_DIR)
- Bootstrap archive validation, candidate extraction, and lock-inheriting exec
- Deploy transaction state tracking (fail-closed detection of interrupted mutations)
- Release archive integrity verification (SHA-256, bytes, git PAX commit, tar safety)
- Candidate PM2 ecosystem config validation (script, args, cwd, interpreter,
  BOT_INSTANCE_ID, ports, and redacted secret/database fingerprint parity)
- Partial PROD_PM2_NAMES fail-closed shared-directory policy
- Read-only cutover preflight validation before mutating REMOTE_DIR
- Fail-closed TCP listener & OS process ownership verification (zero blind kill -9)
- Lock-guarded PM2 execution preventing FD inheritance to persistent PM2 daemons
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import errno
import fcntl
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import pwd
import re
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import tarfile
import tempfile
from typing import Any, Callable


VALID_REVISION_RE = re.compile(r"^[0-9a-f]{7,40}$")
VALID_FULL_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
VALID_PM2_CONFIG_RE = re.compile(r"^[A-Za-z0-9_./-]+$")
SS_PID_RE = re.compile(r"pid=(\d+)")
ROUTING_ENV_KEYS = frozenset({"BOT_INSTANCE_ID", "APP_PORT", "MAX_APP_PORT"})

DEPLOY_PHASES = frozenset(
    {
        "applying_archive",
        "archive_applied",
        "reloading_pm2",
        "cutting_over",
        "verifying_runtime",
        "completed",
    }
)

BASE_REQUIRED_ARCHIVE_FILES = (
    "main.py",
    "max_messenger_bot/app.py",
    "config/bot_instances.json",
    "scripts/verify_bot_instances.py",
    "scripts/verify_prod_runtime.py",
    "scripts/cutover_bot_instance.py",
    "scripts/deploy_safety.py",
)

_ECOSYSTEM_LOADER_JS = r"""
const crypto = require("crypto");
const path = require("path");
const { URL } = require("url");

function fp(value) {
  if (typeof value !== "string" || value.length === 0) return null;
  return crypto.createHash("sha256").update(value, "utf8").digest("hex").slice(0, 12);
}

function dbName(value) {
  if (typeof value !== "string" || value.length === 0) return null;
  try {
    const parsed = new URL(value);
    const seg = parsed.pathname ? parsed.pathname.split("/").filter(Boolean).pop() : null;
    return seg || null;
  } catch (_err) {
    const idx = value.lastIndexOf("/");
    return idx >= 0 && idx + 1 < value.length ? value.slice(idx + 1) : null;
  }
}

const configPath = path.resolve(process.argv[1]);
const cfg = require(configPath);
if (!cfg || !Array.isArray(cfg.apps)) {
  process.stderr.write("ecosystem config missing apps array\n");
  process.exit(2);
}

const apps = cfg.apps.map((app) => {
  const env = app && typeof app.env === "object" && app.env !== null ? app.env : {};
  const argsList = app && app.args
    ? (Array.isArray(app.args) ? app.args.map(String) : String(app.args).trim().split(/\s+/).filter(Boolean))
    : [];
  return {
    name: app && app.name ? String(app.name) : "",
    script: app && app.script ? String(app.script) : "",
    args: argsList.join(" "),
    args_list: argsList,
    cwd: app && app.cwd ? String(app.cwd) : "",
    interpreter: app && app.interpreter ? String(app.interpreter) : "",
    error_file: app && app.error_file ? String(app.error_file) : "",
    out_file: app && app.out_file ? String(app.out_file) : "",
    app_port: env.APP_PORT !== undefined && env.APP_PORT !== null ? String(env.APP_PORT) : null,
    max_app_port: env.MAX_APP_PORT !== undefined && env.MAX_APP_PORT !== null ? String(env.MAX_APP_PORT) : null,
    bot_instance_id:
      env.BOT_INSTANCE_ID !== undefined && env.BOT_INSTANCE_ID !== null
        ? String(env.BOT_INSTANCE_ID)
        : null,
    bot_token_fp: fp(env.BOT_TOKEN),
    max_bot_token_fp: fp(env.MAX_BOT_TOKEN),
    companion_token_fp: fp(env.COMPANION_TELEGRAM_BOT_TOKEN),
    database_url_fp: fp(env.DATABASE_URL),
    database_name: dbName(env.DATABASE_URL),
  };
});
process.stdout.write(JSON.stringify(apps));
""".strip()


class DeploySafetyError(RuntimeError):
    """Fail-closed deployment safety error."""


class IncompleteDeployError(DeploySafetyError):
    """Raised when a prior deploy was interrupted during/after mutation."""


@dataclass(frozen=True)
class CanonicalLockPaths:
    canonical_remote_dir: Path
    target_key: str
    lock_path: Path
    state_path: Path
    stage_prefix: str


@dataclass(frozen=True)
class TargetPortSpec:
    pm2_name: str
    legacy_pm2_name: str | None
    platform: str
    port: int
    bot_instance_id: str
    script: str
    args: str
    cwd: str


@dataclass(frozen=True)
class ListenerRecord:
    pid: int
    source: str
    address: str | None = None
    command_hint: str | None = None
    uid_hint: int | None = None
    user_hint: str | None = None


@dataclass(frozen=True)
class ProcessInfo:
    pid: int
    ppid: int | None
    uid: int | None
    user: str | None
    argv: tuple[str, ...]
    cmdline: str
    cwd: str | None
    environ_routing: dict[str, str]
    environ_available: bool = False


def _load_verifier():
    scripts_dir = Path(__file__).resolve().parent
    repo_root = scripts_dir.parent
    for entry in (str(scripts_dir), str(repo_root)):
        if entry not in sys.path:
            sys.path.insert(0, entry)
    try:
        from scripts import verify_bot_instances as verifier_mod
    except ModuleNotFoundError:
        import verify_bot_instances as verifier_mod  # type: ignore[no-redef]
    return verifier_mod


def _load_cutover():
    scripts_dir = Path(__file__).resolve().parent
    repo_root = scripts_dir.parent
    for entry in (str(scripts_dir), str(repo_root)):
        if entry not in sys.path:
            sys.path.insert(0, entry)
    try:
        from scripts import cutover_bot_instance as cutover_mod
    except ModuleNotFoundError:
        import cutover_bot_instance as cutover_mod  # type: ignore[no-redef]
    return cutover_mod


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def canonical_lock_paths(remote_dir: str | Path) -> CanonicalLockPaths:
    """Derive canonical lock, state, and staging paths strictly from realpath(remote_dir).

    Cannot be overridden by operator env vars and resolves symlink/path aliases
    to the exact same lock and state files for both normal and rename modes.
    """
    resolved = Path(os.path.realpath(str(remote_dir)))
    if not resolved.is_dir():
        raise DeploySafetyError(f"remote_dir_missing:{remote_dir}")
    if resolved == resolved.parent:
        raise DeploySafetyError("remote_dir_cannot_be_filesystem_root")
    lock_dir = resolved.parent
    if not lock_dir.is_dir():
        raise DeploySafetyError(f"lock_parent_dir_missing:{lock_dir}")
    target_key = hashlib.sha256(str(resolved).encode("utf-8")).hexdigest()[:16]
    return CanonicalLockPaths(
        canonical_remote_dir=resolved,
        target_key=target_key,
        lock_path=lock_dir / f".deploy_prod.{target_key}.lock",
        state_path=lock_dir / f".deploy_prod.{target_key}.state.json",
        stage_prefix=f".deploy_prod_stage_{target_key}_",
    )


def verify_inherited_lock_fd(remote_dir: str | Path, lock_fd: int) -> CanonicalLockPaths:
    """Verify that lock_fd refers to the exact canonical lock inode for remote_dir."""
    paths = canonical_lock_paths(remote_dir)
    try:
        fd_stat = os.fstat(lock_fd)
        path_stat = os.stat(paths.lock_path)
    except OSError as exc:
        raise DeploySafetyError(f"lock_fd_invalid:{lock_fd}:{type(exc).__name__}") from exc
    if (fd_stat.st_dev, fd_stat.st_ino) != (path_stat.st_dev, path_stat.st_ino):
        raise DeploySafetyError(f"lock_fd_inode_mismatch:{paths.lock_path}")
    return paths


def _check_optional_env_lock_fd(remote_dir: str | Path) -> CanonicalLockPaths:
    paths = canonical_lock_paths(remote_dir)
    raw_fd = os.environ.get("DEPLOY_LOCK_FD", "").strip()
    if raw_fd:
        if not raw_fd.isdigit():
            raise DeploySafetyError(f"invalid_deploy_lock_fd:{raw_fd!r}")
        verify_inherited_lock_fd(remote_dir, int(raw_fd))
    return paths


def read_deploy_state(state_path: Path) -> dict[str, Any] | None:
    if not state_path.exists():
        return None
    try:
        data = json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise IncompleteDeployError(
            f"corrupted_deploy_state:{state_path}:{type(exc).__name__}"
        ) from exc
    if not isinstance(data, dict) or not isinstance(data.get("state"), str):
        raise IncompleteDeployError(f"corrupted_deploy_state:{state_path}:invalid_schema")
    return data


def ensure_deploy_state_clean(remote_dir: str | Path) -> CanonicalLockPaths:
    """Fail-closed if the previous deploy was interrupted during/after mutation."""
    paths = canonical_lock_paths(remote_dir)
    state = read_deploy_state(paths.state_path)
    if state is None:
        return paths
    phase = state.get("state")
    if phase != "completed":
        summary = json.dumps(
            {
                "state": phase,
                "mode": state.get("mode"),
                "target_revision": state.get("target_revision"),
                "previous_revision": state.get("previous_revision"),
                "pm2_names": state.get("pm2_names"),
                "started_at": state.get("started_at"),
                "updated_at": state.get("updated_at"),
                "state_path": str(paths.state_path),
            },
            ensure_ascii=True,
            sort_keys=True,
        )
        raise IncompleteDeployError(
            f"incomplete_deploy=detected detail={summary} "
            "Previous deploy was interrupted or failed after starting production mutations; "
            "refusing blind re-run until operator inspects production state."
        )
    return paths


def write_deploy_state(
    remote_dir: str | Path,
    *,
    phase: str,
    mode: str,
    target_revision: str,
    target_full_sha: str,
    pm2_names: str,
    previous_revision: str | None = None,
) -> dict[str, Any]:
    if phase not in DEPLOY_PHASES:
        raise DeploySafetyError(f"invalid_deploy_phase:{phase!r}")
    paths = _check_optional_env_lock_fd(remote_dir)
    existing = read_deploy_state(paths.state_path) if paths.state_path.exists() else None

    if previous_revision is None:
        if existing and existing.get("state") != "completed" and existing.get("previous_revision") is not None:
            previous_revision = existing.get("previous_revision")
        else:
            rev_file = paths.canonical_remote_dir / "REVISION"
            try:
                previous_revision = rev_file.read_text(encoding="utf-8").strip() or None
            except OSError:
                previous_revision = None

    now = _utc_now_iso()
    started_at = (
        existing.get("started_at")
        if existing and existing.get("state") != "completed" and existing.get("started_at")
        else now
    )
    payload: dict[str, Any] = {
        "schema_version": 1,
        "state": phase,
        "mode": mode,
        "target_revision": target_revision,
        "target_full_sha": target_full_sha,
        "previous_revision": previous_revision,
        "pm2_names": pm2_names,
        "remote_dir": str(paths.canonical_remote_dir),
        "started_at": started_at,
        "updated_at": now,
        "pid": os.getpid(),
    }
    if phase == "completed":
        payload["completed_at"] = now

    _atomic_write_bytes(
        paths.state_path,
        (json.dumps(payload, ensure_ascii=True, sort_keys=True, indent=2) + "\n").encode("utf-8"),
        mode=0o600,
    )
    return payload


def validate_relative_pm2_config(pm2_config: str) -> str:
    if not pm2_config or pm2_config.startswith("/") or not VALID_PM2_CONFIG_RE.fullmatch(pm2_config):
        raise DeploySafetyError(f"invalid_pm2_config_path:{pm2_config!r}")
    parts = PurePosixPath(pm2_config).parts
    if not parts or any(part in ("", ".", "..") for part in parts):
        raise DeploySafetyError(f"invalid_pm2_config_path:{pm2_config!r}")
    return str(PurePosixPath(*parts))


def required_archive_files(pm2_config: str = "ecosystem.config.js") -> tuple[str, ...]:
    normalized = validate_relative_pm2_config(pm2_config)
    files = list(BASE_REQUIRED_ARCHIVE_FILES)
    if normalized not in files:
        files.append(normalized)
    return tuple(files)


def _normalize_tar_member_name(name: str) -> str:
    if not name or "\x00" in name or "\\" in name:
        raise DeploySafetyError(f"unsafe_tar_member_name:{name!r}")
    stripped = name
    while stripped.startswith("./"):
        stripped = stripped[2:]
    if not stripped or stripped == ".":
        return ""
    if stripped.startswith("/"):
        raise DeploySafetyError(f"absolute_tar_member_path:{name!r}")
    pure = PurePosixPath(stripped)
    if any(part == ".." for part in pure.parts):
        raise DeploySafetyError(f"path_traversal_tar_member:{name!r}")
    return str(pure)


def _validate_target_subpath(target_root: Path, rel_path: str) -> Path:
    resolved_root = target_root.resolve()
    candidate = (resolved_root / rel_path).resolve()
    try:
        candidate.relative_to(resolved_root)
    except ValueError as exc:
        raise DeploySafetyError(f"tar_member_escapes_target:{rel_path}") from exc
    return candidate


def sha256_and_size(path: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    total = 0
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(65536)
            if not chunk:
                break
            digest.update(chunk)
            total += len(chunk)
    return digest.hexdigest(), total


def validate_tar_members(
    archive: tarfile.TarFile,
    target_root: Path,
    required_files: tuple[str, ...],
) -> tuple[list[tuple[tarfile.TarInfo, str]], int]:
    validated: list[tuple[tarfile.TarInfo, str]] = []
    regular_files: set[str] = set()
    resolved_root = target_root.resolve()

    for member in archive.getmembers():
        if member.isdev() or member.isfifo():
            raise DeploySafetyError(f"disallowed_tar_special_file:{member.name}")
        if not (member.isfile() or member.isdir() or member.issym() or member.islnk()):
            raise DeploySafetyError(f"unsupported_tar_member_type:{member.name}")

        rel_path = _normalize_tar_member_name(member.name)
        if not rel_path:
            if member.isdir():
                continue
            raise DeploySafetyError(f"invalid_root_tar_member:{member.name}")

        dest_path = _validate_target_subpath(resolved_root, rel_path)
        if member.issym():
            link_target = member.linkname
            if not link_target or link_target.startswith("/") or "\x00" in link_target:
                raise DeploySafetyError(f"unsafe_tar_symlink:{rel_path}->{link_target!r}")
            resolved_link = (dest_path.parent / link_target).resolve()
            try:
                resolved_link.relative_to(resolved_root)
            except ValueError as exc:
                raise DeploySafetyError(f"tar_symlink_escapes_target:{rel_path}") from exc
        elif member.islnk():
            link_rel = _normalize_tar_member_name(member.linkname)
            if not link_rel:
                raise DeploySafetyError(f"unsafe_tar_hardlink:{rel_path}")
            _validate_target_subpath(resolved_root, link_rel)

        if member.isfile():
            regular_files.add(rel_path)
        validated.append((member, rel_path))

    if not regular_files:
        raise DeploySafetyError("empty_release_archive")

    missing_required = sorted(req for req in required_files if req not in regular_files)
    if missing_required:
        raise DeploySafetyError("missing_required_archive_files:" + ",".join(missing_required))

    return validated, len(regular_files)


def inspect_archive(
    archive_path: str | Path,
    *,
    pm2_config: str = "ecosystem.config.js",
    expected_full_sha: str | None = None,
) -> dict[str, Any]:
    path = Path(archive_path)
    if not path.is_file():
        raise DeploySafetyError(f"archive_not_found:{path}")
    if expected_full_sha is not None and not VALID_FULL_SHA_RE.fullmatch(expected_full_sha):
        raise DeploySafetyError(f"invalid_full_sha:{expected_full_sha!r}")
    digest, byte_size = sha256_and_size(path)
    if byte_size <= 0:
        raise DeploySafetyError("empty_archive_file")
    req_files = required_archive_files(pm2_config)
    try:
        with tarfile.open(path, "r:gz") as archive:
            archive_commit = str(archive.pax_headers.get("comment") or "").strip()
            if expected_full_sha is not None and archive_commit != expected_full_sha:
                raise DeploySafetyError(
                    f"archive_commit_mismatch:expected={expected_full_sha}:actual={archive_commit or 'missing'}"
                )
            with tempfile.TemporaryDirectory(prefix="deploy-inspect-") as tmp:
                _, file_count = validate_tar_members(archive, Path(tmp), req_files)
    except DeploySafetyError:
        raise
    except (tarfile.TarError, EOFError, OSError) as exc:
        raise DeploySafetyError(f"corrupted_release_archive:{type(exc).__name__}") from exc
    return {
        "sha256": digest,
        "bytes": byte_size,
        "file_count": file_count,
        "commit": archive_commit or None,
        "required_files": list(req_files),
    }


def _atomic_write_bytes(dest: Path, content: bytes, mode: int | None = None) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dest.name}.deploy-", dir=str(dest.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        if mode is not None:
            os.chmod(tmp_path, mode)
        os.replace(tmp_path, dest)
    except Exception:
        try:
            tmp_path.unlink()
        except OSError:
            pass
        raise


def extract_verified_archive(
    archive_path: str | Path,
    dest_dir: str | Path,
    *,
    expected_sha256: str,
    expected_bytes: int,
    expected_file_count: int | None = None,
    expected_full_sha: str | None = None,
    pm2_config: str = "ecosystem.config.js",
    atomic_files: bool = True,
) -> dict[str, Any]:
    """Single canonical tar verification and extraction implementation."""
    archive_file = Path(archive_path)
    target_root = Path(dest_dir)
    if not archive_file.is_file():
        raise DeploySafetyError(f"archive_not_found:{archive_file}")
    if not target_root.is_dir():
        raise DeploySafetyError(f"target_dir_missing:{target_root}")

    actual_sha256, actual_bytes = sha256_and_size(archive_file)
    if actual_bytes != expected_bytes:
        raise DeploySafetyError(
            f"archive_size_mismatch:expected={expected_bytes}:actual={actual_bytes}"
        )
    if actual_sha256 != expected_sha256:
        raise DeploySafetyError(
            f"archive_sha256_mismatch:expected={expected_sha256[:12]}:actual={actual_sha256[:12]}"
        )

    req_files = required_archive_files(pm2_config)
    try:
        with tarfile.open(archive_file, "r:gz") as archive:
            if expected_full_sha is not None:
                archive_commit = str(archive.pax_headers.get("comment") or "").strip()
                if archive_commit != expected_full_sha:
                    raise DeploySafetyError(
                        f"archive_commit_mismatch:expected={expected_full_sha}:actual={archive_commit or 'missing'}"
                    )
            validated, file_count = validate_tar_members(archive, target_root, req_files)
            if expected_file_count is not None and file_count != expected_file_count:
                raise DeploySafetyError(
                    f"archive_file_count_mismatch:expected={expected_file_count}:actual={file_count}"
                )

            resolved_root = target_root.resolve()
            for member, rel_path in validated:
                dest = resolved_root / rel_path
                if member.isdir():
                    dest.mkdir(parents=True, exist_ok=True)
                elif member.isfile():
                    extracted = archive.extractfile(member)
                    if extracted is None:
                        raise DeploySafetyError(f"unreadable_tar_member:{rel_path}")
                    file_mode = (member.mode & 0o777) or 0o644
                    with extracted:
                        data = extracted.read()
                    if atomic_files:
                        _atomic_write_bytes(dest, data, mode=file_mode)
                    else:
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        dest.write_bytes(data)
                        os.chmod(dest, file_mode)
                elif member.issym():
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    tmp_link = dest.parent / f".{dest.name}.symlink-{os.getpid()}"
                    if tmp_link.exists() or tmp_link.is_symlink():
                        tmp_link.unlink()
                    os.symlink(member.linkname, tmp_link)
                    os.replace(tmp_link, dest)
                elif member.islnk():
                    link_target = resolved_root / _normalize_tar_member_name(member.linkname)
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    tmp_link = dest.parent / f".{dest.name}.hardlink-{os.getpid()}"
                    if tmp_link.exists() or tmp_link.is_symlink():
                        tmp_link.unlink()
                    os.link(link_target, tmp_link)
                    os.replace(tmp_link, dest)
    except DeploySafetyError:
        raise
    except (tarfile.TarError, EOFError, OSError) as exc:
        raise DeploySafetyError(f"archive_extract_failed:{type(exc).__name__}") from exc

    return {
        "file_count": file_count,
        "sha256": actual_sha256,
        "bytes": actual_bytes,
    }


def apply_verified_archive(
    archive_path: str | Path,
    target_dir: str | Path,
    *,
    revision: str,
    expected_sha256: str,
    expected_bytes: int,
    expected_file_count: int | None = None,
    expected_full_sha: str | None = None,
    pm2_config: str = "ecosystem.config.js",
    mode: str = "normal",
    pm2_names: str = "",
) -> dict[str, Any]:
    if not VALID_REVISION_RE.fullmatch(revision):
        raise DeploySafetyError(f"invalid_revision:{revision!r}")
    if expected_full_sha is not None:
        if not VALID_FULL_SHA_RE.fullmatch(expected_full_sha) or not expected_full_sha.startswith(revision):
            raise DeploySafetyError(
                f"revision_sha_mismatch:revision={revision}:full_sha={expected_full_sha!r}"
            )

    paths = _check_optional_env_lock_fd(target_dir)
    ensure_deploy_state_clean(paths.canonical_remote_dir)

    # Record mutating transaction BEFORE writing the first byte to REMOTE_DIR.
    write_deploy_state(
        paths.canonical_remote_dir,
        phase="applying_archive",
        mode=mode,
        target_revision=revision,
        target_full_sha=expected_full_sha or revision,
        pm2_names=pm2_names,
    )

    extracted = extract_verified_archive(
        archive_path,
        paths.canonical_remote_dir,
        expected_sha256=expected_sha256,
        expected_bytes=expected_bytes,
        expected_file_count=expected_file_count,
        expected_full_sha=expected_full_sha,
        pm2_config=pm2_config,
        atomic_files=True,
    )

    revision_file = paths.canonical_remote_dir / "REVISION"
    _atomic_write_bytes(revision_file, f"{revision}\n".encode("utf-8"), mode=0o644)
    actual_revision = revision_file.read_text(encoding="utf-8").strip()
    if actual_revision != revision:
        raise DeploySafetyError("revision_write_verification_failed")

    write_deploy_state(
        paths.canonical_remote_dir,
        phase="archive_applied",
        mode=mode,
        target_revision=revision,
        target_full_sha=expected_full_sha or revision,
        pm2_names=pm2_names,
    )

    return {
        "applied_files": extracted["file_count"],
        "revision": revision,
        "sha256": extracted["sha256"],
    }


def _linux_pdeathsig_preexec() -> Callable[[], None] | None:
    if sys.platform != "linux":
        return None
    import ctypes

    parent_pid = os.getpid()
    PR_SET_PDEATHSIG = 1

    def _preexec() -> None:
        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        if libc.prctl(PR_SET_PDEATHSIG, signal.SIGKILL, 0, 0, 0) != 0:
            err = ctypes.get_errno()
            raise OSError(err, f"prctl(PR_SET_PDEATHSIG) failed: errno={err}")
        if os.getppid() != parent_pid:
            os._exit(137)

    return _preexec


def run_pm2_guarded(
    command: list[str],
    *,
    remote_dir: str | Path,
    phase: str | None = None,
    mode: str = "normal",
    revision: str = "",
    full_sha: str = "",
    pm2_names: str = "",
) -> int:
    """Execute a pm2 CLI command while THIS process holds the inherited deploy flock.

    - The pm2 child runs with close_fds=True so persistent PM2 daemons/bots NEVER
      inherit DEPLOY_LOCK_FD.
    - On Linux, PR_SET_PDEATHSIG(SIGKILL) kills the short-lived pm2 CLI immediately
      if this lock-holding parent dies with SIGKILL.
    - If bash dies with SIGKILL while pm2 is running, THIS process still holds
      DEPLOY_LOCK_FD until pm2 completes, preventing any concurrent deploy.
    """
    if not command or command[0] != "pm2":
        raise DeploySafetyError(f"run_pm2_requires_pm2_command:{command!r}")

    paths = _check_optional_env_lock_fd(remote_dir)
    if phase:
        write_deploy_state(
            paths.canonical_remote_dir,
            phase=phase,
            mode=mode,
            target_revision=revision,
            target_full_sha=full_sha or revision,
            pm2_names=pm2_names,
        )

    proc = subprocess.Popen(
        command,
        cwd=str(paths.canonical_remote_dir),
        stdin=subprocess.DEVNULL,
        close_fds=True,
        preexec_fn=_linux_pdeathsig_preexec(),
    )
    return int(proc.wait())


def bootstrap_exec(payload_b64: str, stage_dir: str, lock_fd: int) -> int:
    """Validate state + release archive under inherited lock_fd and exec bash in-place.

    Replaces the current process with bash (same PID, same inherited lock_fd),
    eliminating any separate wrapper/worker process split.
    """
    import base64

    stage_path = Path(stage_dir)
    try:
        payload = json.loads(base64.b64decode(payload_b64).decode("utf-8"))
        remote_dir = str(payload["remote_dir"])
        mode = str(payload["mode"])
        revision = str(payload["revision"])
        full_sha = str(payload["full_sha"])
        pm2_names = str(payload["pm2_names"])
        pm2_config = validate_relative_pm2_config(str(payload["pm2_config"]))
        expected_sha256 = str(payload["archive_sha256"])
        expected_bytes = int(payload["archive_bytes"])
        expected_file_count = int(payload["archive_file_count"])
        deploy_script = str(payload["deploy_script"])

        if not VALID_REVISION_RE.fullmatch(revision) or not VALID_FULL_SHA_RE.fullmatch(full_sha):
            raise DeploySafetyError("invalid_revision_metadata")
        if not full_sha.startswith(revision):
            raise DeploySafetyError("revision_sha_mismatch")

        paths = verify_inherited_lock_fd(remote_dir, lock_fd)
        # Fail-closed BEFORE touching staging cleanup or extracting candidate if a prior
        # deploy was interrupted during/after mutation (preserves forensics too).
        ensure_deploy_state_clean(paths.canonical_remote_dir)

        # Exclusive lock is held & prior state is clean: safe to purge stale stage dirs
        # from any previously SIGKILL'd preflight run (except our own active stage_dir).
        resolved_stage = stage_path.resolve()
        for stale in paths.lock_path.parent.glob(f"{paths.stage_prefix}*"):
            if stale.is_dir() and not stale.is_symlink():
                try:
                    if stale.resolve() == resolved_stage:
                        continue
                except OSError:
                    continue
                shutil.rmtree(stale, ignore_errors=True)

        archive_path = stage_path / "release.tar.gz"
        candidate_dir = stage_path / "candidate"
        candidate_dir.mkdir(mode=0o700, parents=True, exist_ok=True)

        extracted = extract_verified_archive(
            archive_path,
            candidate_dir,
            expected_sha256=expected_sha256,
            expected_bytes=expected_bytes,
            expected_file_count=expected_file_count,
            expected_full_sha=full_sha,
            pm2_config=pm2_config,
            atomic_files=False,
        )
        (candidate_dir / "REVISION").write_text(f"{revision}\n", encoding="utf-8")

        sys.stdout.write(
            f"candidate_stage=ok revision={revision} files={extracted['file_count']} "
            f"sha256={extracted['sha256'][:12]}\n"
        )
        sys.stdout.flush()

        # Ensure stdin is /dev/null, signals are not inherited as SIG_IGN from
        # non-interactive wrappers, and lock_fd stays inheritable across execvp.
        devnull_fd = os.open(os.devnull, os.O_RDONLY)
        try:
            os.dup2(devnull_fd, 0)
        finally:
            os.close(devnull_fd)
        signal.signal(signal.SIGHUP, signal.SIG_DFL)
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
        os.set_inheritable(lock_fd, True)

        child_env = os.environ.copy()
        child_env.update(
            {
                "DEPLOY_STAGE_DIR": str(stage_path),
                "DEPLOY_CANDIDATE_DIR": str(candidate_dir),
                "DEPLOY_ARCHIVE_PATH": str(archive_path),
                "DEPLOY_ARCHIVE_SHA256": extracted["sha256"],
                "DEPLOY_ARCHIVE_BYTES": str(extracted["bytes"]),
                "DEPLOY_ARCHIVE_FILE_COUNT": str(extracted["file_count"]),
                "DEPLOY_LOCK_PATH": str(paths.lock_path),
                "DEPLOY_STATE_PATH": str(paths.state_path),
                "DEPLOY_LOCK_FD": str(lock_fd),
                "DEPLOY_CANONICAL_REMOTE_DIR": str(paths.canonical_remote_dir),
                "DEPLOY_MODE_ACTUAL": mode,
                "DEPLOY_REVISION": revision,
                "DEPLOY_FULL_SHA": full_sha,
                "DEPLOY_PM2_NAMES_ACTUAL": pm2_names,
            }
        )
        os.chdir(str(stage_path))
        os.execvpe("bash", ["bash", "-euo", "pipefail", "-c", deploy_script], child_env)
    except IncompleteDeployError as exc:
        shutil.rmtree(stage_path, ignore_errors=True)
        sys.stderr.write(f"deploy_preflight=failed reason={exc}\n")
        return 76
    except (DeploySafetyError, ValueError, KeyError, tarfile.TarError, EOFError, OSError) as exc:
        shutil.rmtree(stage_path, ignore_errors=True)
        sys.stderr.write(f"artifact_integrity=failed reason={exc}\n")
        return 1
    return 1


def load_ecosystem_apps(
    config_path: str | Path,
    *,
    runtime_env_path: str | Path | None = None,
    node_runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> list[dict[str, Any]]:
    path = Path(config_path)
    if not path.is_file():
        raise DeploySafetyError(f"ecosystem_config_not_found:{path}")
    env = os.environ.copy()
    if runtime_env_path:
        env["PROD_RUNTIME_ENV"] = str(runtime_env_path)
    try:
        result = node_runner(
            ["node", "-e", _ECOSYSTEM_LOADER_JS, str(path.resolve())],
            capture_output=True,
            text=True,
            check=False,
            env=env,
        )
    except OSError as exc:
        raise DeploySafetyError(f"node_unavailable:{type(exc).__name__}") from exc
    if result.returncode != 0:
        detail = (result.stderr or result.stdout or "").strip().splitlines()
        reason = detail[0][:160] if detail else f"exit_{result.returncode}"
        raise DeploySafetyError(f"ecosystem_config_load_failed:{reason}")
    try:
        payload = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise DeploySafetyError("ecosystem_config_invalid_json") from exc
    if not isinstance(payload, list) or not payload:
        raise DeploySafetyError("ecosystem_config_empty_apps")
    return payload


def _parse_valid_port(raw_value: Any, *, context: str) -> int:
    if isinstance(raw_value, bool) or raw_value is None:
        raise DeploySafetyError(f"missing_or_invalid_port:{context}")
    try:
        port = int(str(raw_value).strip())
    except (TypeError, ValueError) as exc:
        raise DeploySafetyError(f"invalid_port_value:{context}:{raw_value!r}") from exc
    if port < 1 or port > 65535:
        raise DeploySafetyError(f"port_out_of_range:{context}:{port}")
    return port


def _paths_equal_normalized(actual: str, expected: Path, *, resolve_leaf: bool = True) -> bool:
    if not actual:
        return False
    try:
        if resolve_leaf:
            return os.path.normpath(os.path.realpath(actual)) == os.path.normpath(
                os.path.realpath(str(expected))
            )
        actual_p = Path(actual)
        return (
            os.path.normpath(os.path.realpath(str(actual_p.parent)))
            == os.path.normpath(os.path.realpath(str(expected.parent)))
            and actual_p.name == expected.name
        )
    except OSError:
        return os.path.normpath(actual) == os.path.normpath(str(expected))


def validate_candidate_ecosystem_config(
    registry: dict[str, Any],
    ecosystem_apps: list[dict[str, Any]],
    target_names: list[str],
    *,
    remote_dir: str | Path | None = None,
    remote_py: str | None = None,
    candidate_dir: str | Path | None = None,
    runtime_environment: dict[str, str] | None = None,
    verify_all_managed_structure: bool = True,
) -> list[str]:
    """Validate candidate PM2 launch configuration BEFORE mutating REMOTE_DIR.

    Validates script, args, cwd, interpreter, BOT_INSTANCE_ID, log paths, ports,
    and (when runtime_environment is supplied) SHA-256 fingerprints of token,
    companion token, and database mappings without exposing any secret values.
    """
    verifier = _load_verifier()
    errors: list[str] = []

    apps_by_name: dict[str, dict[str, Any]] = {}
    for app in ecosystem_apps:
        if not isinstance(app, dict):
            errors.append("ecosystem_app_not_object")
            continue
        app_name = str(app.get("name") or "").strip()
        if not app_name:
            errors.append("ecosystem_app_missing_name")
            continue
        if app_name in apps_by_name:
            errors.append(f"duplicate_ecosystem_app:{app_name}")
            continue
        apps_by_name[app_name] = app

    structural_entries: list[dict[str, Any]] = []
    if verify_all_managed_structure:
        structural_entries = list(verifier.managed_instances(registry))
    selected_entries, sel_errors = verifier.selected_instances(registry, target_names)
    errors.extend(sel_errors)
    seen_names = {entry["pm2_name"] for entry in structural_entries}
    for entry in selected_entries:
        if entry["pm2_name"] not in seen_names:
            structural_entries.append(entry)
            seen_names.add(entry["pm2_name"])

    expected_remote = Path(remote_dir) if remote_dir else None
    expected_py = Path(remote_py) if remote_py else None
    candidate_root = Path(candidate_dir) if candidate_dir else None

    for entry in structural_entries:
        pm2_name = entry["pm2_name"]
        app = apps_by_name.get(pm2_name)
        if app is None:
            errors.append(f"candidate_missing_ecosystem_app:{pm2_name}")
            continue

        expected_instance_id = entry.get("bot_instance_id") or pm2_name
        actual_instance_id = str(app.get("bot_instance_id") or "").strip()
        if not actual_instance_id:
            errors.append(f"candidate_missing_bot_instance_id:{pm2_name}")
        elif actual_instance_id != expected_instance_id:
            errors.append(
                f"candidate_bot_instance_id_mismatch:{pm2_name}:"
                f"expected={expected_instance_id}:actual={actual_instance_id}"
            )

        if not str(app.get("error_file") or "").strip():
            errors.append(f"candidate_missing_error_file:{pm2_name}")
        if not str(app.get("out_file") or "").strip():
            errors.append(f"candidate_missing_out_file:{pm2_name}")

        script = str(app.get("script") or "").strip()
        interpreter = str(app.get("interpreter") or "").strip()
        cwd = str(app.get("cwd") or "").strip()
        args_list = [str(item) for item in (app.get("args_list") or [])]

        if entry["platform"] == "telegram":
            if not script or Path(script).name != "main.py":
                errors.append(f"candidate_invalid_telegram_script:{pm2_name}")
            elif expected_remote is not None and not _paths_equal_normalized(
                script, expected_remote / "main.py"
            ):
                errors.append(f"candidate_telegram_script_path_mismatch:{pm2_name}")
            if candidate_root is not None and not (candidate_root / "main.py").is_file():
                errors.append(f"candidate_missing_entrypoint_file:{pm2_name}:main.py")
            if not interpreter or interpreter == "none":
                errors.append(f"candidate_invalid_telegram_interpreter:{pm2_name}")
            elif expected_py is not None and not _paths_equal_normalized(
                interpreter, expected_py, resolve_leaf=False
            ):
                errors.append(f"candidate_interpreter_mismatch:{pm2_name}")
            if cwd and expected_remote is not None and not _paths_equal_normalized(cwd, expected_remote):
                errors.append(f"candidate_cwd_mismatch:{pm2_name}")
        elif entry["platform"] == "max":
            if interpreter != "none":
                errors.append(f"candidate_invalid_max_interpreter:{pm2_name}")
            if not script:
                errors.append(f"candidate_missing_max_script:{pm2_name}")
            elif expected_py is not None and not _paths_equal_normalized(
                script, expected_py, resolve_leaf=False
            ):
                errors.append(f"candidate_max_python_script_mismatch:{pm2_name}")
            has_module_args = any(
                args_list[idx] == "-m"
                and idx + 1 < len(args_list)
                and args_list[idx + 1] == "max_messenger_bot.app"
                for idx in range(len(args_list))
            )
            if not has_module_args:
                errors.append(f"candidate_invalid_max_args:{pm2_name}")
            if candidate_root is not None and not (candidate_root / "max_messenger_bot" / "app.py").is_file():
                errors.append(f"candidate_missing_entrypoint_file:{pm2_name}:max_messenger_bot/app.py")
            if not cwd:
                errors.append(f"candidate_missing_max_cwd:{pm2_name}")
            elif expected_remote is not None and not _paths_equal_normalized(cwd, expected_remote):
                errors.append(f"candidate_max_cwd_mismatch:{pm2_name}")

        if expected_py is not None and not (expected_py.is_file() and os.access(expected_py, os.X_OK)):
            if "candidate_remote_python_unexecutable" not in errors:
                errors.append("candidate_remote_python_unexecutable")

    if runtime_environment is not None:
        token_groups: dict[tuple[str, str], set[str]] = {}
        for entry in selected_entries:
            pm2_name = entry["pm2_name"]
            app = apps_by_name.get(pm2_name)
            if app is None:
                continue

            expected_token = runtime_environment.get(entry["token_env"])
            expected_token_fp = verifier.fingerprint_token(expected_token)
            actual_token_fp = (
                app.get("max_bot_token_fp")
                if entry["runtime_token_env"] == "MAX_BOT_TOKEN"
                else app.get("bot_token_fp")
            )
            if not expected_token_fp:
                errors.append(f"candidate_missing_runtime_secret:{entry['token_env']}")
            elif not actual_token_fp:
                errors.append(f"candidate_ecosystem_missing_token:{pm2_name}")
            elif actual_token_fp != expected_token_fp:
                errors.append(f"candidate_token_mapping_mismatch:{pm2_name}")
            else:
                token_groups.setdefault((entry["platform"], actual_token_fp), set()).add(pm2_name)

            expected_db = runtime_environment.get(entry["database_env"])
            expected_db_fp = verifier.fingerprint_token(expected_db)
            actual_db_fp = app.get("database_url_fp")
            actual_db_name = app.get("database_name")
            if not expected_db_fp:
                errors.append(f"candidate_missing_runtime_secret:{entry['database_env']}")
            elif not actual_db_fp:
                errors.append(f"candidate_ecosystem_missing_database:{pm2_name}")
            elif actual_db_fp != expected_db_fp:
                errors.append(f"candidate_database_mapping_mismatch:{pm2_name}")
            if actual_db_name != entry["database"]:
                errors.append(f"candidate_database_name_mismatch:{pm2_name}")

            if entry["platform"] == "max":
                companion_env_key = entry.get("companion_token_env")
                if companion_env_key:
                    expected_comp_fp = verifier.fingerprint_token(
                        runtime_environment.get(companion_env_key)
                    )
                    actual_comp_fp = app.get("companion_token_fp")
                    if not expected_comp_fp:
                        errors.append(f"candidate_missing_runtime_secret:{companion_env_key}")
                    elif not actual_comp_fp:
                        errors.append(f"candidate_ecosystem_missing_companion_token:{pm2_name}")
                    elif actual_comp_fp != expected_comp_fp:
                        errors.append(f"candidate_companion_token_mismatch:{pm2_name}")

        for (platform, fp_val), names in token_groups.items():
            if len(names) > 1:
                errors.append(
                    f"candidate_duplicate_token_mapping:{platform}:{fp_val}:{','.join(sorted(names))}"
                )

    return errors


def resolve_target_ports(
    registry: dict[str, Any],
    ecosystem_apps: list[dict[str, Any]],
    target_names: list[str],
) -> tuple[list[TargetPortSpec], list[str]]:
    verifier = _load_verifier()
    errors: list[str] = []
    if not target_names:
        return [], ["empty_target_pm2_names"]
    if len(set(target_names)) != len(target_names):
        seen: set[str] = set()
        for name in target_names:
            if name in seen:
                errors.append(f"duplicate_target_pm2_name:{name}")
            seen.add(name)

    entries, selection_errors = verifier.selected_instances(registry, target_names)
    errors.extend(selection_errors)

    apps_by_name: dict[str, dict[str, Any]] = {}
    eco_ports_seen: dict[int, str] = {}
    for app in ecosystem_apps:
        if not isinstance(app, dict):
            errors.append("ecosystem_app_not_object")
            continue
        app_name = str(app.get("name") or "").strip()
        if not app_name:
            errors.append("ecosystem_app_missing_name")
            continue
        if app_name in apps_by_name:
            errors.append(f"duplicate_ecosystem_app:{app_name}")
            continue
        apps_by_name[app_name] = app
        raw_port = app.get("max_app_port") if app.get("max_app_port") is not None else app.get("app_port")
        if raw_port is not None:
            try:
                parsed_port = _parse_valid_port(raw_port, context=f"ecosystem:{app_name}")
            except DeploySafetyError as exc:
                errors.append(str(exc))
            else:
                if parsed_port in eco_ports_seen:
                    errors.append(
                        f"duplicate_ecosystem_port:{parsed_port}:{eco_ports_seen[parsed_port]}:{app_name}"
                    )
                else:
                    eco_ports_seen[parsed_port] = app_name

    registry_ports: dict[int, list[str]] = {}
    for item in registry.get("instances", []):
        if isinstance(item, dict) and isinstance(item.get("port"), int):
            registry_ports.setdefault(item["port"], []).append(str(item.get("pm2_name") or ""))

    # Verify port parity for ALL managed instances too since REMOTE_DIR/ecosystem is shared.
    managed_names = {entry["pm2_name"] for entry in verifier.managed_instances(registry)}
    target_set = set(target_names)
    all_to_check = list(entries) + [
        entry
        for entry in verifier.managed_instances(registry)
        if entry["pm2_name"] not in target_set
    ]

    specs: list[TargetPortSpec] = []
    for entry in all_to_check:
        pm2_name = entry["pm2_name"]
        is_target = pm2_name in target_set
        app = apps_by_name.get(pm2_name)
        if app is None:
            errors.append(f"missing_ecosystem_app:{pm2_name}")
            continue
        try:
            reg_port = _parse_valid_port(entry.get("port"), context=f"registry:{pm2_name}")
        except DeploySafetyError as exc:
            errors.append(str(exc))
            continue

        port_key = "max_app_port" if entry["platform"] == "max" else "app_port"
        try:
            eco_port = _parse_valid_port(app.get(port_key), context=f"ecosystem:{pm2_name}:{port_key}")
        except DeploySafetyError as exc:
            errors.append(str(exc))
            continue

        if reg_port != eco_port:
            errors.append(
                f"port_config_mismatch:{pm2_name}:registry={reg_port}:ecosystem={eco_port}"
            )
            continue

        colliding_reg = [name for name in registry_ports.get(reg_port, []) if name != pm2_name]
        if colliding_reg:
            errors.append(
                f"duplicate_registry_port:{reg_port}:{pm2_name}:{','.join(sorted(colliding_reg))}"
            )
            continue

        expected_instance_id = entry.get("bot_instance_id") or pm2_name
        eco_instance_id = app.get("bot_instance_id")
        if eco_instance_id and eco_instance_id != expected_instance_id:
            errors.append(
                f"ecosystem_bot_instance_id_mismatch:{pm2_name}:expected={expected_instance_id}:actual={eco_instance_id}"
            )
            continue

        if is_target:
            specs.append(
                TargetPortSpec(
                    pm2_name=pm2_name,
                    legacy_pm2_name=entry.get("legacy_pm2_name"),
                    platform=entry["platform"],
                    port=reg_port,
                    bot_instance_id=expected_instance_id,
                    script=str(app.get("script") or ""),
                    args=str(app.get("args") or ""),
                    cwd=str(app.get("cwd") or ""),
                )
            )
        elif pm2_name not in managed_names:
            continue

    return specs, errors


def analyze_target_scope(
    registry: dict[str, Any],
    ecosystem_apps: list[dict[str, Any]],
    target_names: list[str],
    *,
    mode: str,
    remote_dir: str | None = None,
    allow_partial_shared_reload: bool = False,
) -> dict[str, Any]:
    verifier = _load_verifier()
    if mode not in {"normal", "rename"}:
        raise DeploySafetyError(f"invalid_deploy_mode:{mode}")
    if mode == "rename" and len(target_names) != 1:
        raise DeploySafetyError("rename_mode_requires_single_target")

    specs, errors = resolve_target_ports(registry, ecosystem_apps, target_names)
    config_errors = validate_candidate_ecosystem_config(
        registry,
        ecosystem_apps,
        target_names,
        verify_all_managed_structure=True,
    )
    all_errors = errors + config_errors
    if all_errors:
        raise DeploySafetyError(",".join(dict.fromkeys(all_errors)))

    all_managed = verifier.registry_pm2_names(registry)
    selected_set = set(target_names)
    managed_set = set(all_managed)
    omitted_managed = [name for name in all_managed if name not in selected_set]
    is_partial_reload = mode == "normal" and selected_set != managed_set
    target_label = remote_dir or "REMOTE_DIR"

    if is_partial_reload and not allow_partial_shared_reload:
        raise DeploySafetyError(
            f"partial_shared_reload_refused:selected={len(target_names)}/{len(all_managed)} "
            f"Refusing partial PROD_PM2_NAMES in normal mode: {target_label} is shared by all "
            f"{len(all_managed)} managed instances, so partial reload causes mixed-revision skew "
            f"and is NOT an isolated single-instance deploy. Omit PROD_PM2_NAMES to reload all "
            f"managed instances, or set PROD_ALLOW_PARTIAL_SHARED_RELOAD=1 to explicitly acknowledge "
            f"shared-directory mixed-revision risk."
        )

    warning: str | None = None
    if is_partial_reload:
        warning = (
            f"WARNING [acknowledged non-isolated partial reload]: PROD_PM2_NAMES selects "
            f"{len(target_names)}/{len(all_managed)} managed instance(s) "
            f"({','.join(target_names)}), while {target_label} is shared across all "
            f"managed instances. Updating files in {target_label} changes on-disk code "
            f"for ALL instances; non-reloaded instances ({len(omitted_managed)}) will "
            f"run old in-memory code until restarted and then load the new code. "
            f"Partial PROD_PM2_NAMES is NOT an isolated single-instance deploy."
        )
    elif mode == "rename":
        warning = (
            f"NOTE [shared code directory cutover]: rename mode updates shared "
            f"{target_label} on disk (all {len(all_managed)} managed configs validated) "
            f"while cutting over only '{target_names[0]}'."
        )

    return {
        "mode": mode,
        "selected_names": list(target_names),
        "selected_ports": {spec.pm2_name: spec.port for spec in specs},
        "managed_total": len(all_managed),
        "is_partial_reload": is_partial_reload,
        "omitted_managed_count": len(omitted_managed),
        "warning": warning,
    }


def preflight_cutover(
    registry: dict[str, Any],
    environment: dict[str, str],
    pm2_name: str,
    *,
    snapshot_loader: Callable[[], dict[str, dict[str, Any]]] | None = None,
) -> str:
    """Read-only cutover preflight executed BEFORE mutating REMOTE_DIR or PM2."""
    verifier = _load_verifier()
    cutover = _load_cutover()
    loader = snapshot_loader or verifier.load_pm2_snapshot
    entries, errors = verifier.selected_instances(registry, [pm2_name])
    if errors:
        raise DeploySafetyError(",".join(errors))
    if not entries:
        raise DeploySafetyError(f"unregistered_pm2_name:{pm2_name}")
    entry = entries[0]
    try:
        snapshot = loader()
    except Exception as exc:
        raise DeploySafetyError(f"pm2_snapshot_unavailable:{type(exc).__name__}") from exc

    canonical_name = entry["pm2_name"]
    legacy_name = entry.get("legacy_pm2_name")
    try:
        if not legacy_name:
            cutover.verify_canonical_mapping(
                entry,
                registry,
                snapshot,
                environment,
                cutover=False,
            )
            return "already_migrated"

        canonical_process = snapshot.get(canonical_name)
        legacy_process = snapshot.get(legacy_name)
        canonical_online = (
            canonical_process is not None
            and verifier.process_status(canonical_process) == "online"
        )
        legacy_online = (
            legacy_process is not None
            and verifier.process_status(legacy_process) == "online"
        )
        if canonical_online and legacy_online:
            raise DeploySafetyError(
                f"both_migration_processes_active:{canonical_name}:{legacy_name}"
            )
        if canonical_online and legacy_process is None:
            cutover.verify_canonical_mapping(
                entry,
                registry,
                snapshot,
                environment,
                cutover=False,
            )
            return "already_migrated"
        if legacy_process is None:
            raise DeploySafetyError(f"missing_legacy_process:{canonical_name}")
        if not legacy_online and not canonical_online:
            raise DeploySafetyError(f"legacy_not_online:{legacy_name}")
        if legacy_online:
            cutover.verify_legacy_mapping(entry, registry, snapshot, environment)
            return "ready_for_cutover"
        raise DeploySafetyError(f"unexpected_cutover_state:{canonical_name}")
    except cutover.CutoverError as exc:
        raise DeploySafetyError(str(exc)) from exc


def _is_harmless_lsof_stderr(stderr: str) -> bool:
    for line in stderr.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("lsof: WARNING: can't stat("):
            continue
        return False
    return True


def _parse_lsof_machine_output(stdout: str) -> list[ListenerRecord]:
    records: list[ListenerRecord] = []
    current_pid: int | None = None
    current_cmd: str | None = None
    current_uid: int | None = None
    current_user: str | None = None
    saw_any_field = False

    for raw_line in stdout.splitlines():
        if not raw_line:
            continue
        saw_any_field = True
        tag, value = raw_line[0], raw_line[1:]
        if tag == "p":
            if not value.isdigit():
                raise DeploySafetyError(f"lsof_invalid_pid:{value!r}")
            current_pid = int(value)
            current_cmd = None
            current_uid = None
            current_user = None
        elif tag == "c":
            current_cmd = value
        elif tag == "u":
            current_uid = int(value) if value.isdigit() else None
        elif tag == "L":
            current_user = value
        elif tag == "n":
            if current_pid is None:
                raise DeploySafetyError("lsof_listener_without_pid")
            records.append(
                ListenerRecord(
                    pid=current_pid,
                    source="lsof",
                    address=value,
                    command_hint=current_cmd,
                    uid_hint=current_uid,
                    user_hint=current_user,
                )
            )

    if saw_any_field and not records:
        if current_pid is not None:
            records.append(
                ListenerRecord(
                    pid=current_pid,
                    source="lsof",
                    address=None,
                    command_hint=current_cmd,
                    uid_hint=current_uid,
                    user_hint=current_user,
                )
            )
        else:
            raise DeploySafetyError("lsof_unparsable_listener_output")
    return records


def _parse_ss_listen_output(stdout: str) -> list[ListenerRecord]:
    records: list[ListenerRecord] = []
    for raw_line in stdout.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split()
        first = parts[0].upper()
        if first in {"STATE", "NETID"}:
            continue
        if first == "LISTEN":
            address = parts[3] if len(parts) >= 4 else None
        elif len(parts) >= 2 and first in {"TCP", "TCP6"} and parts[1].upper() == "LISTEN":
            address = parts[4] if len(parts) >= 5 else None
        else:
            raise DeploySafetyError(f"ss_unexpected_listen_row:{parts[0]}")
        pids = [int(match) for match in SS_PID_RE.findall(line)]
        if not pids:
            raise DeploySafetyError("ss_listener_pid_inaccessible")
        for pid in pids:
            records.append(
                ListenerRecord(
                    pid=pid,
                    source="ss",
                    address=address,
                )
            )
    return records


def _probe_loopback_listener(port: int, timeout: float = 0.25) -> bool:
    """Return True if a loopback TCP listener accepts a connection on port."""
    targets = [(socket.AF_INET, ("127.0.0.1", port))]
    if socket.has_ipv6:
        targets.append((socket.AF_INET6, ("::1", port, 0, 0)))

    for family, addr in targets:
        sock: socket.socket | None = None
        try:
            sock = socket.socket(family, socket.SOCK_STREAM)
            sock.settimeout(timeout)
            code = sock.connect_ex(addr)
            if code == 0:
                return True
            if code in (
                errno.ECONNREFUSED,
                errno.EHOSTUNREACH,
                errno.ENETUNREACH,
                errno.EADDRNOTAVAIL,
                errno.EAFNOSUPPORT,
            ):
                continue
        except OSError:
            continue
        finally:
            if sock is not None:
                try:
                    sock.close()
                except OSError:
                    pass
    return False


def discover_tcp_listeners(
    port: int,
    *,
    which_fn: Callable[[str], str | None] = shutil.which,
    run_fn: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
    loopback_probe_fn: Callable[[int], bool] = _probe_loopback_listener,
) -> list[ListenerRecord]:
    """Discover actual TCP LISTEN sockets on port with fail-closed semantics."""
    if isinstance(port, bool) or not isinstance(port, int) or port < 1 or port > 65535:
        raise DeploySafetyError(f"invalid_port:{port!r}")

    inspectors_run = 0
    by_pid: dict[int, ListenerRecord] = {}

    lsof_bin = which_fn("lsof")
    if lsof_bin:
        inspectors_run += 1
        try:
            proc = run_fn(
                [lsof_bin, "-nP", f"-iTCP:{port}", "-sTCP:LISTEN", "-F", "pcuLn"],
                capture_output=True,
                text=True,
                check=False,
            )
        except OSError as exc:
            raise DeploySafetyError(f"lsof_exec_failed:{type(exc).__name__}") from exc
        if proc.returncode == 0:
            for record in _parse_lsof_machine_output(proc.stdout):
                by_pid.setdefault(record.pid, record)
        elif proc.returncode == 1 and not proc.stdout.strip():
            if not _is_harmless_lsof_stderr(proc.stderr or ""):
                raise DeploySafetyError(f"lsof_inspection_error:port={port}")
        else:
            raise DeploySafetyError(f"lsof_failed:port={port}:rc={proc.returncode}")

    ss_bin = which_fn("ss")
    if ss_bin:
        inspectors_run += 1
        try:
            proc = run_fn(
                [ss_bin, "-H", "-ltnp", "sport", "=", f":{port}"],
                capture_output=True,
                text=True,
                check=False,
            )
        except OSError as exc:
            raise DeploySafetyError(f"ss_exec_failed:{type(exc).__name__}") from exc
        if proc.returncode != 0:
            raise DeploySafetyError(f"ss_failed:port={port}:rc={proc.returncode}")
        for record in _parse_ss_listen_output(proc.stdout):
            by_pid.setdefault(record.pid, record)

    if inspectors_run == 0:
        raise DeploySafetyError(f"port_inspector_unavailable:port={port}")

    if not by_pid and loopback_probe_fn(port):
        raise DeploySafetyError(f"unattributed_active_tcp_listener:port={port}")

    return list(by_pid.values())


def _resolve_username(uid: int | None) -> str | None:
    if uid is None:
        return None
    try:
        return pwd.getpwuid(uid).pw_name
    except KeyError:
        return str(uid)


def inspect_process(
    pid: int,
    *,
    proc_root: Path = Path("/proc"),
    run_fn: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> ProcessInfo:
    """Inspect real OS process owner, PPID, cmdline, cwd, and non-secret routing env.

    Fail-closed on unreadable /proc/<pid>/status, /proc/<pid>/cmdline, or /proc/<pid>/environ.
    """
    if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0:
        raise DeploySafetyError(f"invalid_pid:{pid!r}")

    proc_dir = proc_root / str(pid)
    if proc_dir.is_dir():
        try:
            status_text = (proc_dir / "status").read_text(encoding="utf-8", errors="replace")
            raw_cmdline = (proc_dir / "cmdline").read_bytes()
        except OSError as exc:
            raise DeploySafetyError(f"process_owner_unverifiable:pid={pid}") from exc

        uid: int | None = None
        ppid: int | None = None
        for line in status_text.splitlines():
            if line.startswith("Uid:"):
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    uid = int(parts[1])
            elif line.startswith("PPid:"):
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    ppid = int(parts[1])
        if uid is None:
            raise DeploySafetyError(f"process_uid_unverifiable:pid={pid}")

        argv = tuple(part.decode("utf-8", errors="replace") for part in raw_cmdline.split(b"\0") if part)
        cmdline = " ".join(argv)
        if not cmdline:
            raise DeploySafetyError(f"process_cmdline_unverifiable:pid={pid}")

        cwd: str | None = None
        try:
            cwd = os.readlink(proc_dir / "cwd")
        except OSError:
            cwd = None

        # On Linux /proc/<pid>/environ MUST be readable so routing env is never silently skipped.
        environ_routing: dict[str, str] = {}
        try:
            raw_env = (proc_dir / "environ").read_bytes()
        except OSError as exc:
            raise DeploySafetyError(f"process_environ_unverifiable:pid={pid}") from exc
        for item in raw_env.split(b"\0"):
            key, sep, val = item.partition(b"=")
            if not sep:
                continue
            key_str = key.decode("utf-8", errors="ignore")
            if key_str in ROUTING_ENV_KEYS:
                environ_routing[key_str] = val.decode("utf-8", errors="ignore")

        return ProcessInfo(
            pid=pid,
            ppid=ppid,
            uid=uid,
            user=_resolve_username(uid),
            argv=argv,
            cmdline=cmdline,
            cwd=cwd,
            environ_routing=environ_routing,
            environ_available=True,
        )

    # macOS / BSD fallback via ps + lsof
    try:
        ps_proc = run_fn(
            ["ps", "-p", str(pid), "-o", "uid=,ppid=,user=,command="],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError as exc:
        raise DeploySafetyError(f"process_inspection_unavailable:pid={pid}") from exc
    if ps_proc.returncode != 0 or not ps_proc.stdout.strip():
        raise DeploySafetyError(f"process_owner_unverifiable:pid={pid}")

    line = ps_proc.stdout.strip().splitlines()[0].strip()
    parts = line.split(None, 3)
    if len(parts) < 4 or not parts[0].isdigit() or not parts[1].isdigit():
        raise DeploySafetyError(f"process_ps_unparsable:pid={pid}")

    uid = int(parts[0])
    ppid = int(parts[1])
    user = parts[2]
    cmdline = parts[3]
    try:
        argv = tuple(shlex.split(cmdline))
    except ValueError:
        argv = tuple(cmdline.split())

    cwd = None
    lsof_bin = shutil.which("lsof")
    if lsof_bin:
        try:
            lsof_cwd = run_fn(
                [lsof_bin, "-a", "-p", str(pid), "-d", "cwd", "-Fn"],
                capture_output=True,
                text=True,
                check=False,
            )
            if lsof_cwd.returncode == 0:
                for entry in lsof_cwd.stdout.splitlines():
                    if entry.startswith("n") and len(entry) > 1:
                        cwd = entry[1:]
                        break
        except OSError:
            cwd = None

    return ProcessInfo(
        pid=pid,
        ppid=ppid,
        uid=uid,
        user=user,
        argv=argv,
        cmdline=cmdline,
        cwd=cwd,
        environ_routing={},
        environ_available=False,
    )


def _pm2_process_pid(process: dict[str, Any]) -> int | None:
    pm2_env = process.get("pm2_env")
    raw = pm2_env.get("pid") if isinstance(pm2_env, dict) and pm2_env.get("pid") else process.get("pid")
    if isinstance(raw, bool):
        return None
    try:
        pid = int(raw)
    except (TypeError, ValueError):
        return None
    return pid if pid > 0 else None


def _pm2_process_username(process: dict[str, Any]) -> str | None:
    pm2_env = process.get("pm2_env")
    if isinstance(pm2_env, dict):
        username = pm2_env.get("username")
        if isinstance(username, str) and username.strip():
            return username.strip()
    return None


def _command_matches_managed_entrypoint(
    spec: TargetPortSpec,
    proc_info: ProcessInfo,
    remote_dir: Path,
) -> bool:
    """Strictly verify OS command line & cwd match the managed entrypoint.

    Never returns True when cwd is required to disambiguate a relative path or
    `-m max_messenger_bot.app` invocation and cwd is unavailable.
    """
    resolved_remote = remote_dir.resolve()
    argv = proc_info.argv

    if spec.platform == "telegram":
        expected_main = (resolved_remote / "main.py").resolve()
        for token in argv:
            token_path = Path(token)
            if token_path.name != "main.py":
                continue
            if token_path.is_absolute():
                try:
                    if token_path.resolve() == expected_main:
                        return True
                except OSError:
                    continue
            else:
                if not proc_info.cwd:
                    return False
                try:
                    if (Path(proc_info.cwd) / token_path).resolve() == expected_main:
                        return True
                except OSError:
                    return False
        return False

    if spec.platform == "max":
        expected_max_app = (resolved_remote / "max_messenger_bot" / "app.py").resolve()
        for idx, token in enumerate(argv):
            if token == "-m" and idx + 1 < len(argv) and argv[idx + 1] == "max_messenger_bot.app":
                if not proc_info.cwd:
                    return False
                try:
                    return Path(proc_info.cwd).resolve() == resolved_remote
                except OSError:
                    return False
            if token.endswith("max_messenger_bot/app.py"):
                token_path = Path(token)
                if token_path.is_absolute():
                    try:
                        if token_path.resolve() == expected_max_app:
                            return True
                    except OSError:
                        continue
                else:
                    if not proc_info.cwd:
                        return False
                    try:
                        if (Path(proc_info.cwd) / token_path).resolve() == expected_max_app:
                            return True
                    except OSError:
                        return False
        return False

    return False


def _sanitize_command_label(proc_info: ProcessInfo) -> str:
    if not proc_info.argv:
        return "unknown"
    return Path(proc_info.argv[0]).name[:64] or "unknown"


def verify_ports_safety(
    registry: dict[str, Any],
    ecosystem_apps: list[dict[str, Any]],
    target_names: list[str],
    *,
    mode: str,
    remote_dir: str | Path,
    remote_py: str | None = None,
    candidate_dir: str | Path | None = None,
    runtime_environment: dict[str, str] | None = None,
    snapshot_loader: Callable[[], dict[str, dict[str, Any]]] | None = None,
    listener_discoverer: Callable[[int], list[ListenerRecord]] = discover_tcp_listeners,
    process_inspector: Callable[[int], ProcessInfo] = inspect_process,
    current_euid: int | None = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Fail-closed verification of candidate PM2 config + actual TCP listeners.

    Never sends signals or terminates any process.
    """
    verifier = _load_verifier()
    loader = snapshot_loader or verifier.load_pm2_snapshot
    if mode not in {"normal", "rename"}:
        return [], [f"invalid_deploy_mode:{mode}"]

    specs, port_config_errors = resolve_target_ports(registry, ecosystem_apps, target_names)
    candidate_errors = validate_candidate_ecosystem_config(
        registry,
        ecosystem_apps,
        target_names,
        remote_dir=remote_dir,
        remote_py=remote_py,
        candidate_dir=candidate_dir,
        runtime_environment=runtime_environment,
        verify_all_managed_structure=True,
    )
    config_errors = list(dict.fromkeys(port_config_errors + candidate_errors))
    if config_errors:
        return [], config_errors

    try:
        snapshot = loader()
    except Exception as exc:
        return [], [f"pm2_snapshot_unavailable:{type(exc).__name__}"]

    known_managed_names: set[str] = set()
    for item in registry.get("instances", []):
        if isinstance(item, dict):
            if item.get("pm2_name"):
                known_managed_names.add(str(item["pm2_name"]))
            if item.get("legacy_pm2_name"):
                known_managed_names.add(str(item["legacy_pm2_name"]))

    pid_to_pm2: dict[int, list[str]] = {}
    for proc_name, proc in snapshot.items():
        pid = _pm2_process_pid(proc)
        if pid is not None:
            pid_to_pm2.setdefault(pid, []).append(proc_name)

    effective_uid = os.geteuid() if current_euid is None else current_euid
    remote_path = Path(remote_dir)
    results: list[dict[str, Any]] = []
    errors: list[str] = []

    for spec in specs:
        allowed_owners: set[str] = {spec.pm2_name}
        is_legacy_owner_expected = False
        if mode == "rename" and spec.legacy_pm2_name:
            canonical_proc = snapshot.get(spec.pm2_name)
            legacy_proc = snapshot.get(spec.legacy_pm2_name)
            canonical_online = (
                canonical_proc is not None
                and verifier.process_status(canonical_proc) == "online"
            )
            legacy_online = (
                legacy_proc is not None
                and verifier.process_status(legacy_proc) == "online"
            )
            if legacy_online and not canonical_online:
                allowed_owners = {spec.legacy_pm2_name}
                is_legacy_owner_expected = True
            elif canonical_online and legacy_proc is None:
                allowed_owners = {spec.pm2_name}

        try:
            listeners = listener_discoverer(spec.port)
        except DeploySafetyError as exc:
            errors.append(f"port_inspection_failed:{spec.pm2_name}:{spec.port}:{exc}")
            results.append(
                {
                    "pm2_name": spec.pm2_name,
                    "port": spec.port,
                    "status": "inspection_failed",
                    "error": str(exc),
                }
            )
            continue

        if not listeners:
            results.append(
                {
                    "pm2_name": spec.pm2_name,
                    "port": spec.port,
                    "status": "free",
                    "listeners": [],
                }
            )
            continue

        port_ok = True
        verified_listeners: list[dict[str, Any]] = []
        for listener in listeners:
            pid = listener.pid
            try:
                proc_info = process_inspector(pid)
            except DeploySafetyError as exc:
                errors.append(
                    f"port_owner_unverifiable:{spec.pm2_name}:{spec.port}:pid={pid}:{exc}"
                )
                port_ok = False
                continue

            if proc_info.uid is None:
                errors.append(f"port_owner_uid_unavailable:{spec.pm2_name}:{spec.port}:pid={pid}")
                port_ok = False
                continue

            direct_owners = pid_to_pm2.get(pid, [])
            parent_owners = (
                pid_to_pm2.get(proc_info.ppid, [])
                if not direct_owners and proc_info.ppid is not None
                else []
            )
            candidate_owners = direct_owners or parent_owners

            other_owners = [name for name in candidate_owners if name not in allowed_owners]
            if other_owners:
                unmanaged = [name for name in other_owners if name not in known_managed_names]
                if unmanaged:
                    errors.append(
                        f"port_conflict_unmanaged_pm2:{spec.pm2_name}:{spec.port}:"
                        f"pid={pid}:owner={','.join(sorted(unmanaged))}"
                    )
                else:
                    errors.append(
                        f"port_conflict_other_managed_pm2:{spec.pm2_name}:{spec.port}:"
                        f"pid={pid}:owner={','.join(sorted(other_owners))}"
                    )
                port_ok = False
                continue

            matched_allowed = [
                name
                for name in candidate_owners
                if name in allowed_owners
                and name in snapshot
                and verifier.process_status(snapshot[name]) == "online"
            ]
            if not matched_allowed:
                errors.append(
                    f"port_conflict_foreign_process:{spec.pm2_name}:{spec.port}:"
                    f"pid={pid}:user={proc_info.user or proc_info.uid}:"
                    f"cmd={_sanitize_command_label(proc_info)}"
                )
                port_ok = False
                continue

            matched_name = matched_allowed[0]
            matched_proc = snapshot[matched_name]
            pm2_user = _pm2_process_username(matched_proc)
            if pm2_user and proc_info.user and proc_info.user != pm2_user:
                errors.append(
                    f"port_owner_user_mismatch:{spec.pm2_name}:{spec.port}:"
                    f"pid={pid}:expected={pm2_user}:actual={proc_info.user}"
                )
                port_ok = False
                continue

            if effective_uid != 0 and proc_info.uid != effective_uid:
                errors.append(
                    f"port_owner_uid_mismatch:{spec.pm2_name}:{spec.port}:"
                    f"pid={pid}:expected_uid={effective_uid}:actual_uid={proc_info.uid}"
                )
                port_ok = False
                continue

            if not _command_matches_managed_entrypoint(spec, proc_info, remote_path):
                errors.append(
                    f"port_owner_command_mismatch:{spec.pm2_name}:{spec.port}:"
                    f"pid={pid}:owner={matched_name}:cmd={_sanitize_command_label(proc_info)}"
                )
                port_ok = False
                continue

            port_env_key = "MAX_APP_PORT" if spec.platform == "max" else "APP_PORT"
            pm2_proc_env = verifier.process_env(matched_proc)

            # Verify port env and BOT_INSTANCE_ID fail-closed.
            # Legacy pre-cutover processes may legitimately lack BOT_INSTANCE_ID,
            # so BOT_INSTANCE_ID is mandatory in normal mode and checked if present in rename mode.
            if proc_info.environ_available:
                actual_port_env = proc_info.environ_routing.get(port_env_key)
                if not actual_port_env:
                    errors.append(
                        f"port_owner_missing_port_env:{spec.pm2_name}:{spec.port}:pid={pid}:{port_env_key}"
                    )
                    port_ok = False
                    continue
                if actual_port_env.strip() != str(spec.port):
                    errors.append(
                        f"port_owner_env_port_mismatch:{spec.pm2_name}:{spec.port}:"
                        f"pid={pid}:expected={spec.port}:actual={actual_port_env}"
                    )
                    port_ok = False
                    continue

                actual_instance_id = proc_info.environ_routing.get("BOT_INSTANCE_ID")
                if mode == "normal" and not actual_instance_id:
                    errors.append(
                        f"port_owner_missing_instance_id:{spec.pm2_name}:{spec.port}:pid={pid}"
                    )
                    port_ok = False
                    continue
                if actual_instance_id and actual_instance_id != spec.bot_instance_id:
                    errors.append(
                        f"port_owner_instance_id_mismatch:{spec.pm2_name}:{spec.port}:"
                        f"pid={pid}:expected={spec.bot_instance_id}:actual={actual_instance_id}"
                    )
                    port_ok = False
                    continue
            else:
                # Non-/proc OS (e.g. macOS): still strictly verify PM2 process env metadata.
                pm2_port_env = pm2_proc_env.get(port_env_key)
                if not pm2_port_env:
                    errors.append(
                        f"port_owner_missing_port_env:{spec.pm2_name}:{spec.port}:pid={pid}:{port_env_key}"
                    )
                    port_ok = False
                    continue
                if str(pm2_port_env).strip() != str(spec.port):
                    errors.append(
                        f"port_owner_env_port_mismatch:{spec.pm2_name}:{spec.port}:"
                        f"pid={pid}:expected={spec.port}:actual={pm2_port_env}"
                    )
                    port_ok = False
                    continue

                pm2_instance_id = pm2_proc_env.get("BOT_INSTANCE_ID")
                if mode == "normal" and not is_legacy_owner_expected and not pm2_instance_id:
                    errors.append(
                        f"port_owner_missing_instance_id:{spec.pm2_name}:{spec.port}:pid={pid}"
                    )
                    port_ok = False
                    continue
                if pm2_instance_id and pm2_instance_id != spec.bot_instance_id:
                    errors.append(
                        f"port_owner_instance_id_mismatch:{spec.pm2_name}:{spec.port}:"
                        f"pid={pid}:expected={spec.bot_instance_id}:actual={pm2_instance_id}"
                    )
                    port_ok = False
                    continue

            verified_listeners.append(
                {
                    "pid": pid,
                    "owner_pm2": matched_name,
                    "user": proc_info.user,
                    "uid": proc_info.uid,
                    "source": listener.source,
                }
            )

        results.append(
            {
                "pm2_name": spec.pm2_name,
                "port": spec.port,
                "status": "managed_ok" if port_ok else "conflict",
                "listeners": verified_listeners,
            }
        )

    return results, errors


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    boot_p = subparsers.add_parser("bootstrap-exec")
    boot_p.add_argument("--payload-b64", required=True)
    boot_p.add_argument("--stage-dir", required=True)
    boot_p.add_argument("--lock-fd", type=int, required=True)

    analyze_p = subparsers.add_parser("analyze-targets")
    analyze_p.add_argument("--registry", required=True)
    analyze_p.add_argument("--pm2-config", default="ecosystem.config.js")
    analyze_p.add_argument("--pm2-names", required=True)
    analyze_p.add_argument("--mode", choices=("normal", "rename"), required=True)
    analyze_p.add_argument("--remote-dir", default="")
    analyze_p.add_argument("--runtime-env", default="")
    analyze_p.add_argument("--allow-partial-shared-reload", action="store_true")

    inspect_p = subparsers.add_parser("inspect-archive")
    inspect_p.add_argument("--archive", required=True)
    inspect_p.add_argument("--pm2-config", default="ecosystem.config.js")
    inspect_p.add_argument("--expected-full-sha")

    cutover_p = subparsers.add_parser("preflight-cutover")
    cutover_p.add_argument("--registry", required=True)
    cutover_p.add_argument("--runtime-env", required=True)
    cutover_p.add_argument("--pm2-name", required=True)

    ports_p = subparsers.add_parser("preflight-ports")
    ports_p.add_argument("--mode", choices=("normal", "rename"), required=True)
    ports_p.add_argument("--registry", required=True)
    ports_p.add_argument("--pm2-config", required=True)
    ports_p.add_argument("--pm2-names", required=True)
    ports_p.add_argument("--remote-dir", required=True)
    ports_p.add_argument("--remote-py", default="")
    ports_p.add_argument("--candidate-dir", default="")
    ports_p.add_argument("--runtime-env", default="")

    apply_p = subparsers.add_parser("apply-archive")
    apply_p.add_argument("--archive", required=True)
    apply_p.add_argument("--target-dir", required=True)
    apply_p.add_argument("--revision", required=True)
    apply_p.add_argument("--expected-sha256", required=True)
    apply_p.add_argument("--expected-bytes", type=int, required=True)
    apply_p.add_argument("--expected-file-count", type=int)
    apply_p.add_argument("--expected-full-sha")
    apply_p.add_argument("--pm2-config", default="ecosystem.config.js")
    apply_p.add_argument("--mode", choices=("normal", "rename"), default="normal")
    apply_p.add_argument("--pm2-names", default="")

    pm2_p = subparsers.add_parser("run-pm2")
    pm2_p.add_argument("--remote-dir", required=True)
    pm2_p.add_argument("--phase", default="")
    pm2_p.add_argument("--mode", choices=("normal", "rename"), default="normal")
    pm2_p.add_argument("--revision", default="")
    pm2_p.add_argument("--full-sha", default="")
    pm2_p.add_argument("--pm2-names", default="")
    pm2_p.add_argument("pm2_command", nargs=argparse.REMAINDER)

    phase_p = subparsers.add_parser("mark-phase")
    phase_p.add_argument("--remote-dir", required=True)
    phase_p.add_argument("--phase", required=True)
    phase_p.add_argument("--mode", choices=("normal", "rename"), default="normal")
    phase_p.add_argument("--revision", required=True)
    phase_p.add_argument("--full-sha", required=True)
    phase_p.add_argument("--pm2-names", required=True)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "bootstrap-exec":
            return bootstrap_exec(args.payload_b64, args.stage_dir, args.lock_fd)

        if args.command == "analyze-targets":
            verifier = _load_verifier()
            registry = verifier.load_registry(args.registry)
            count_errors = verifier.validate_deploy_managed_count(registry)
            if count_errors:
                raise DeploySafetyError(",".join(count_errors))
            apps = load_ecosystem_apps(
                args.pm2_config,
                runtime_env_path=args.runtime_env or None,
            )
            names = verifier.parse_names(args.pm2_names)
            report = analyze_target_scope(
                registry,
                apps,
                names,
                mode=args.mode,
                remote_dir=args.remote_dir or None,
                allow_partial_shared_reload=args.allow_partial_shared_reload,
            )
            if report["warning"]:
                print(report["warning"], file=sys.stderr)
            print(
                f"targets=ok mode={report['mode']} selected={len(report['selected_names'])} "
                f"managed_total={report['managed_total']} "
                f"partial_reload={'yes' if report['is_partial_reload'] else 'no'}"
            )
            return 0

        if args.command == "inspect-archive":
            info = inspect_archive(
                args.archive,
                pm2_config=args.pm2_config,
                expected_full_sha=args.expected_full_sha,
            )
            print(json.dumps(info, ensure_ascii=True, sort_keys=True))
            return 0

        if args.command == "preflight-cutover":
            verifier = _load_verifier()
            registry = verifier.load_registry(args.registry)
            count_errors = verifier.validate_deploy_managed_count(registry)
            if count_errors:
                raise DeploySafetyError(",".join(count_errors))
            env = verifier.canonical_environment(runtime_env_path=args.runtime_env)
            state = preflight_cutover(registry, env, args.pm2_name)
            print(f"cutover_preflight=ok pm2={args.pm2_name} state={state}")
            return 0

        if args.command == "preflight-ports":
            verifier = _load_verifier()
            registry = verifier.load_registry(args.registry)
            count_errors = verifier.validate_deploy_managed_count(registry)
            if count_errors:
                raise DeploySafetyError(",".join(count_errors))
            apps = load_ecosystem_apps(
                args.pm2_config,
                runtime_env_path=args.runtime_env or None,
            )
            runtime_env = (
                verifier.canonical_environment(runtime_env_path=args.runtime_env)
                if args.runtime_env
                else None
            )
            names = verifier.parse_names(args.pm2_names)
            results, errors = verify_ports_safety(
                registry,
                apps,
                names,
                mode=args.mode,
                remote_dir=args.remote_dir,
                remote_py=args.remote_py or None,
                candidate_dir=args.candidate_dir or None,
                runtime_environment=runtime_env,
            )
            for item in results:
                print(
                    f"port_check pm2={item['pm2_name']} port={item['port']} "
                    f"status={item['status']}"
                )
            if errors:
                print("port_preflight=failed")
                print("errors=" + ",".join(errors))
                return 1
            print(f"port_preflight=ok checked={len(results)}")
            return 0

        if args.command == "apply-archive":
            result = apply_verified_archive(
                args.archive,
                args.target_dir,
                revision=args.revision,
                expected_sha256=args.expected_sha256,
                expected_bytes=args.expected_bytes,
                expected_file_count=args.expected_file_count,
                expected_full_sha=args.expected_full_sha,
                pm2_config=args.pm2_config,
                mode=args.mode,
                pm2_names=args.pm2_names,
            )
            print(
                f"archive_apply=ok revision={result['revision']} "
                f"files={result['applied_files']} sha256={result['sha256'][:12]}"
            )
            return 0

        if args.command == "run-pm2":
            pm2_cmd = list(args.pm2_command)
            if pm2_cmd and pm2_cmd[0] == "--":
                pm2_cmd = pm2_cmd[1:]
            return run_pm2_guarded(
                pm2_cmd,
                remote_dir=args.remote_dir,
                phase=args.phase or None,
                mode=args.mode,
                revision=args.revision,
                full_sha=args.full_sha,
                pm2_names=args.pm2_names,
            )

        if args.command == "mark-phase":
            payload = write_deploy_state(
                args.remote_dir,
                phase=args.phase,
                mode=args.mode,
                target_revision=args.revision,
                target_full_sha=args.full_sha,
                pm2_names=args.pm2_names,
            )
            print(f"deploy_state=ok phase={payload['state']} revision={payload['target_revision']}")
            return 0
    except IncompleteDeployError as exc:
        print(f"deploy_safety=failed reason={exc}", file=sys.stderr)
        return 76
    except (DeploySafetyError, ValueError, OSError, RuntimeError) as exc:
        print(f"deploy_safety=failed reason={exc}", file=sys.stderr)
        return 1
    return 1


if __name__ == "__main__":
    sys.exit(main())
