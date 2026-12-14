#!/usr/bin/env python3
"""Canonical safety helpers for deploy_prod.sh.

Provides:
- Non-blocking server-side deploy locking (fcntl.flock with O_CLOEXEC)
- Release archive integrity verification and safe atomic file extraction
- Target/ecosystem/registry parity validation and partial PROD_PM2_NAMES disclosure
- Read-only cutover preflight validation before mutating REMOTE_DIR
- Fail-closed TCP listener & process ownership verification (zero blind kill -9)
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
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
import socket
import subprocess
import sys
import tarfile
import tempfile
from typing import Any, Callable, Iterator


_SCRIPTS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPTS_DIR.parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

try:
    from scripts import cutover_bot_instance as cutover
    from scripts import verify_bot_instances as verifier
except ModuleNotFoundError:
    import cutover_bot_instance as cutover  # type: ignore[no-redef]
    import verify_bot_instances as verifier  # type: ignore[no-redef]


VALID_REVISION_RE = re.compile(r"^[0-9a-f]{7,40}$")
VALID_FULL_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
VALID_PM2_CONFIG_RE = re.compile(r"^[A-Za-z0-9_./-]+$")
SS_PID_RE = re.compile(r"pid=(\d+)")
ROUTING_ENV_KEYS = frozenset({"BOT_INSTANCE_ID", "APP_PORT", "MAX_APP_PORT"})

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
const path = require("path");
const configPath = path.resolve(process.argv[1]);
const cfg = require(configPath);
if (!cfg || !Array.isArray(cfg.apps)) {
  process.stderr.write("ecosystem config missing apps array\n");
  process.exit(2);
}
const apps = cfg.apps.map((app) => ({
  name: app && app.name ? String(app.name) : "",
  script: app && app.script ? String(app.script) : "",
  args: app && app.args
    ? (Array.isArray(app.args) ? app.args.map(String).join(" ") : String(app.args))
    : "",
  cwd: app && app.cwd ? String(app.cwd) : "",
  interpreter: app && app.interpreter ? String(app.interpreter) : "",
  app_port:
    app && app.env && app.env.APP_PORT !== undefined && app.env.APP_PORT !== null
      ? String(app.env.APP_PORT)
      : null,
  max_app_port:
    app && app.env && app.env.MAX_APP_PORT !== undefined && app.env.MAX_APP_PORT !== null
      ? String(app.env.MAX_APP_PORT)
      : null,
  bot_instance_id:
    app && app.env && app.env.BOT_INSTANCE_ID !== undefined && app.env.BOT_INSTANCE_ID !== null
      ? String(app.env.BOT_INSTANCE_ID)
      : null,
}));
process.stdout.write(JSON.stringify(apps));
""".strip()


class DeploySafetyError(RuntimeError):
    """Fail-closed deployment safety error."""


class DeployLockBusyError(DeploySafetyError):
    """Raised when the server-side deploy lock is already held."""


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
) -> dict[str, Any]:
    if not VALID_REVISION_RE.fullmatch(revision):
        raise DeploySafetyError(f"invalid_revision:{revision!r}")
    if expected_full_sha is not None:
        if not VALID_FULL_SHA_RE.fullmatch(expected_full_sha) or not expected_full_sha.startswith(revision):
            raise DeploySafetyError(f"revision_sha_mismatch:revision={revision}:full_sha={expected_full_sha!r}")
    archive_file = Path(archive_path)
    target_root = Path(target_dir)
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
                    with extracted:
                        data = extracted.read()
                    file_mode = (member.mode & 0o777) or 0o644
                    _atomic_write_bytes(dest, data, mode=file_mode)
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
        raise DeploySafetyError(f"archive_apply_failed:{type(exc).__name__}") from exc

    revision_file = target_root / "REVISION"
    _atomic_write_bytes(revision_file, f"{revision}\n".encode("utf-8"), mode=0o644)
    actual_revision = revision_file.read_text(encoding="utf-8").strip()
    if actual_revision != revision:
        raise DeploySafetyError("revision_write_verification_failed")

    return {
        "applied_files": file_count,
        "revision": revision,
        "sha256": actual_sha256,
    }


@contextmanager
def acquire_deploy_lock(
    lock_path: str | Path,
    *,
    metadata: dict[str, Any] | None = None,
) -> Iterator[int]:
    """Acquire a non-blocking exclusive kernel flock with O_CLOEXEC.

    Never unlinks lock_path so all concurrent processes synchronize on the exact
    same inode; kernel automatically releases the lock on crash or SSH drop.
    """
    path = Path(lock_path)
    if not path.parent.is_dir():
        raise DeploySafetyError(f"lock_parent_dir_missing:{path.parent}")

    flags = os.O_CREAT | os.O_RDWR | getattr(os, "O_CLOEXEC", 0)
    fd = os.open(str(path), flags, 0o600)
    locked = False
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            locked = True
        except BlockingIOError as exc:
            holder = ""
            try:
                os.lseek(fd, 0, os.SEEK_SET)
                holder = os.read(fd, 4096).decode("utf-8", errors="replace").strip()
            except OSError:
                pass
            raise DeployLockBusyError(
                f"deploy_lock_busy:{path}:holder={holder or 'unknown'}"
            ) from exc

        payload = dict(metadata or {})
        payload.setdefault("pid", os.getpid())
        payload.setdefault(
            "started_at",
            datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        )
        encoded = (json.dumps(payload, ensure_ascii=True, sort_keys=True) + "\n").encode("utf-8")
        os.ftruncate(fd, 0)
        os.lseek(fd, 0, os.SEEK_SET)
        os.write(fd, encoded)
        try:
            os.fsync(fd)
        except OSError:
            pass
        yield fd
    finally:
        if locked:
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            except OSError:
                pass
        try:
            os.close(fd)
        except OSError:
            pass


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


def resolve_target_ports(
    registry: dict[str, Any],
    ecosystem_apps: list[dict[str, Any]],
    target_names: list[str],
) -> tuple[list[TargetPortSpec], list[str]]:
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

    specs: list[TargetPortSpec] = []
    for entry in entries:
        pm2_name = entry["pm2_name"]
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

    return specs, errors


def analyze_target_scope(
    registry: dict[str, Any],
    ecosystem_apps: list[dict[str, Any]],
    target_names: list[str],
    *,
    mode: str,
    remote_dir: str | None = None,
) -> dict[str, Any]:
    if mode not in {"normal", "rename"}:
        raise DeploySafetyError(f"invalid_deploy_mode:{mode}")
    if mode == "rename" and len(target_names) != 1:
        raise DeploySafetyError("rename_mode_requires_single_target")

    specs, errors = resolve_target_ports(registry, ecosystem_apps, target_names)
    if errors:
        raise DeploySafetyError(",".join(errors))

    all_managed = verifier.registry_pm2_names(registry)
    selected_set = set(target_names)
    managed_set = set(all_managed)
    omitted_managed = [name for name in all_managed if name not in selected_set]
    is_partial_reload = mode == "normal" and selected_set != managed_set
    target_label = remote_dir or "REMOTE_DIR"

    warning: str | None = None
    if is_partial_reload:
        warning = (
            f"WARNING [non-isolated partial reload]: PROD_PM2_NAMES selects "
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
            f"{target_label} on disk while cutting over only '{target_names[0]}'."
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
    snapshot_loader: Callable[[], dict[str, dict[str, Any]]] = verifier.load_pm2_snapshot,
) -> str:
    """Read-only cutover preflight executed BEFORE mutating REMOTE_DIR or PM2."""
    entries, errors = verifier.selected_instances(registry, [pm2_name])
    if errors:
        raise DeploySafetyError(",".join(errors))
    if not entries:
        raise DeploySafetyError(f"unregistered_pm2_name:{pm2_name}")
    entry = entries[0]
    try:
        snapshot = snapshot_loader()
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
    """Inspect real OS process owner, PPID, cmdline, cwd, and non-secret routing env."""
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

        environ_routing: dict[str, str] = {}
        try:
            raw_env = (proc_dir / "environ").read_bytes()
            for item in raw_env.split(b"\0"):
                key, sep, val = item.partition(b"=")
                if not sep:
                    continue
                key_str = key.decode("utf-8", errors="ignore")
                if key_str in ROUTING_ENV_KEYS:
                    environ_routing[key_str] = val.decode("utf-8", errors="ignore")
        except OSError:
            pass

        return ProcessInfo(
            pid=pid,
            ppid=ppid,
            uid=uid,
            user=_resolve_username(uid),
            argv=argv,
            cmdline=cmdline,
            cwd=cwd,
            environ_routing=environ_routing,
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
                if proc_info.cwd:
                    try:
                        if (Path(proc_info.cwd) / token_path).resolve() == expected_main:
                            return True
                    except OSError:
                        continue
                else:
                    return True
        return False

    if spec.platform == "max":
        expected_max_app = (resolved_remote / "max_messenger_bot" / "app.py").resolve()
        for idx, token in enumerate(argv):
            if token == "-m" and idx + 1 < len(argv) and argv[idx + 1] == "max_messenger_bot.app":
                if proc_info.cwd:
                    try:
                        if Path(proc_info.cwd).resolve() == resolved_remote:
                            return True
                    except OSError:
                        return False
                else:
                    return True
            if token.endswith("max_messenger_bot/app.py"):
                token_path = Path(token)
                if token_path.is_absolute():
                    try:
                        if token_path.resolve() == expected_max_app:
                            return True
                    except OSError:
                        continue
                elif proc_info.cwd:
                    try:
                        if (Path(proc_info.cwd) / token_path).resolve() == expected_max_app:
                            return True
                    except OSError:
                        continue
                else:
                    return True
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
    snapshot_loader: Callable[[], dict[str, dict[str, Any]]] = verifier.load_pm2_snapshot,
    listener_discoverer: Callable[[int], list[ListenerRecord]] = discover_tcp_listeners,
    process_inspector: Callable[[int], ProcessInfo] = inspect_process,
    current_euid: int | None = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Fail-closed verification of actual TCP listeners for configured target ports.

    Never sends signals or terminates any process.
    """
    if mode not in {"normal", "rename"}:
        return [], [f"invalid_deploy_mode:{mode}"]

    specs, config_errors = resolve_target_ports(registry, ecosystem_apps, target_names)
    if config_errors:
        return [], config_errors

    try:
        snapshot = snapshot_loader()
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
            pm2_user = _pm2_process_username(snapshot[matched_name])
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

            actual_instance_id = proc_info.environ_routing.get("BOT_INSTANCE_ID")
            if actual_instance_id and actual_instance_id != spec.bot_instance_id:
                errors.append(
                    f"port_owner_instance_id_mismatch:{spec.pm2_name}:{spec.port}:"
                    f"pid={pid}:expected={spec.bot_instance_id}:actual={actual_instance_id}"
                )
                port_ok = False
                continue

            port_env_key = "MAX_APP_PORT" if spec.platform == "max" else "APP_PORT"
            actual_port_env = proc_info.environ_routing.get(port_env_key)
            if actual_port_env and actual_port_env.strip() != str(spec.port):
                errors.append(
                    f"port_owner_env_port_mismatch:{spec.pm2_name}:{spec.port}:"
                    f"pid={pid}:expected={spec.port}:actual={actual_port_env}"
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

    analyze_p = subparsers.add_parser("analyze-targets")
    analyze_p.add_argument("--registry", default=str(verifier.DEFAULT_REGISTRY))
    analyze_p.add_argument("--pm2-config", default="ecosystem.config.js")
    analyze_p.add_argument("--pm2-names", required=True)
    analyze_p.add_argument("--mode", choices=("normal", "rename"), required=True)
    analyze_p.add_argument("--remote-dir", default="")
    analyze_p.add_argument("--runtime-env", default="")

    inspect_p = subparsers.add_parser("inspect-archive")
    inspect_p.add_argument("--archive", required=True)
    inspect_p.add_argument("--pm2-config", default="ecosystem.config.js")
    inspect_p.add_argument("--expected-full-sha")

    cutover_p = subparsers.add_parser("preflight-cutover")
    cutover_p.add_argument("--registry", default=str(verifier.DEFAULT_REGISTRY))
    cutover_p.add_argument("--runtime-env", required=True)
    cutover_p.add_argument("--pm2-name", required=True)

    ports_p = subparsers.add_parser("preflight-ports")
    ports_p.add_argument("--mode", choices=("normal", "rename"), required=True)
    ports_p.add_argument("--registry", default=str(verifier.DEFAULT_REGISTRY))
    ports_p.add_argument("--pm2-config", required=True)
    ports_p.add_argument("--pm2-names", required=True)
    ports_p.add_argument("--remote-dir", required=True)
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

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "analyze-targets":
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
            registry = verifier.load_registry(args.registry)
            count_errors = verifier.validate_deploy_managed_count(registry)
            if count_errors:
                raise DeploySafetyError(",".join(count_errors))
            env = verifier.canonical_environment(runtime_env_path=args.runtime_env)
            state = preflight_cutover(registry, env, args.pm2_name)
            print(f"cutover_preflight=ok pm2={args.pm2_name} state={state}")
            return 0

        if args.command == "preflight-ports":
            registry = verifier.load_registry(args.registry)
            count_errors = verifier.validate_deploy_managed_count(registry)
            if count_errors:
                raise DeploySafetyError(",".join(count_errors))
            apps = load_ecosystem_apps(
                args.pm2_config,
                runtime_env_path=args.runtime_env or None,
            )
            names = verifier.parse_names(args.pm2_names)
            results, errors = verify_ports_safety(
                registry,
                apps,
                names,
                mode=args.mode,
                remote_dir=args.remote_dir,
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
            )
            print(
                f"archive_apply=ok revision={result['revision']} "
                f"files={result['applied_files']} sha256={result['sha256'][:12]}"
            )
            return 0
    except (DeploySafetyError, ValueError, OSError, RuntimeError) as exc:
        print(f"deploy_safety=failed reason={exc}", file=sys.stderr)
        return 1
    return 1


if __name__ == "__main__":
    sys.exit(main())
