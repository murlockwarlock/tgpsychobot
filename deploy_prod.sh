#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

if [[ -f "$ROOT_DIR/.env.deploy" ]]; then
    set -a
    source "$ROOT_DIR/.env.deploy"
    set +a
fi

HOST="${PROD_HOST:-}"
USER_NAME="${PROD_USER:-root}"
PASSWORD="${PROD_PASSWORD:-}"
SSH_KEY="${PROD_SSH_KEY:-$HOME/.ssh/yc_key}"
REMOTE_DIR="${PROD_REMOTE_DIR:-/root/telegram_bots/newbots}"
REMOTE_PY="${PROD_REMOTE_PY:-/root/telegram_bots/venv/bin/python}"
REMOTE_RUNTIME_ENV="${PROD_RUNTIME_ENV:-/root/telegram_bots/runtime.env}"
PM2_CONFIG="${PROD_PM2_CONFIG:-ecosystem.config.js}"
REQUESTED_PM2_NAMES="${PROD_PM2_NAMES:-}"
ALLOW_BOT_INSTANCE_PM2_RENAME="${PROD_ALLOW_PM2_RENAME:-0}"

for arg in "$@"; do
    case "$arg" in
        -h|--help)
            cat <<'EOF'
Usage: ./deploy_prod.sh

Environment variables:
  PROD_PASSWORD          Optional. SSH password; without it an SSH key is used.
  PROD_SSH_KEY           Optional. Defaults to ~/.ssh/yc_key.
  PROD_HOST              Required. It may be set in the local .env.deploy.
  PROD_USER              Optional. Defaults to root.
  PROD_REMOTE_DIR        Optional. Defaults to /root/telegram_bots/newbots.
  PROD_REMOTE_LOCK_PATH  Optional. Canonical server-side flock path shared by normal
                         and rename modes. Defaults to <dirname(PROD_REMOTE_DIR)>/.deploy_prod.lock.
  PROD_REMOTE_PY         Optional. Defaults to /root/telegram_bots/venv/bin/python.
  PROD_RUNTIME_ENV       Optional. Remote untracked runtime environment file.
  PROD_PM2_CONFIG        Optional. Relative PM2 ecosystem config path (default: ecosystem.config.js).
  PROD_PM2_NAMES         Optional in normal mode; canonical subset, or exactly one in rename mode.
                         NOTE: PROD_REMOTE_DIR is shared by all managed instances, so partial
                         PROD_PM2_NAMES only limits PM2 reloads and is NOT an isolated code deploy.
  PROD_ALLOW_PM2_RENAME=1 enables one-instance legacy-to-canonical cutover.
  PROD_BLOCKED_HOSTS     Optional comma-separated denylist for accidental deploy protection.
  PROD_ALLOW_BLOCKED_HOST=1 overrides that protection for an intentional rollback.
EOF
            exit 0
            ;;
        *)
            echo "Unknown argument: $arg" >&2
            exit 1
            ;;
    esac
done

if [[ "$ALLOW_BOT_INSTANCE_PM2_RENAME" != "0" && "$ALLOW_BOT_INSTANCE_PM2_RENAME" != "1" ]]; then
    echo "Refusing to deploy: PROD_ALLOW_PM2_RENAME must be 0 or 1." >&2
    exit 1
fi
export PYTHONDONTWRITEBYTECODE=1
if [[ "$ALLOW_BOT_INSTANCE_PM2_RENAME" == "1" ]]; then
    if [[ -z "$REQUESTED_PM2_NAMES" ]]; then
        echo "Refusing to deploy: rename mode requires exactly one canonical PROD_PM2_NAMES value." >&2
        exit 1
    fi
    PM2_NAMES="$REQUESTED_PM2_NAMES"
    if [[ ! "$PM2_NAMES" =~ ^[A-Za-z0-9_-]+$ ]]; then
        echo "Refusing to deploy: rename mode requires exactly one valid canonical process name." >&2
        exit 1
    fi
    DEPLOY_MODE="rename"
else
    PM2_NAMES="${REQUESTED_PM2_NAMES:-$(python3 scripts/verify_bot_instances.py --print-pm2-names)}"
    if [[ ! "$PM2_NAMES" =~ ^[A-Za-z0-9_-]+(,[A-Za-z0-9_-]+)*$ ]]; then
        echo "Refusing to deploy: PROD_PM2_NAMES contains invalid process names." >&2
        exit 1
    fi
    DEPLOY_MODE="normal"
fi

if [[ ! "$PM2_CONFIG" =~ ^[A-Za-z0-9_./-]+$ || "$PM2_CONFIG" == /* || "$PM2_CONFIG" == *".."* ]]; then
    echo "Refusing to deploy: PROD_PM2_CONFIG must be a safe relative path." >&2
    exit 1
fi

REMOTE_DIR_CLEAN="$REMOTE_DIR"
while [[ "$REMOTE_DIR_CLEAN" == */ && "$REMOTE_DIR_CLEAN" != "/" ]]; do
    REMOTE_DIR_CLEAN="${REMOTE_DIR_CLEAN%/}"
done
if [[ -z "$REMOTE_DIR_CLEAN" || "$REMOTE_DIR_CLEAN" == "/" ]]; then
    echo "Refusing to deploy: PROD_REMOTE_DIR must not be root '/'." >&2
    exit 1
fi
REMOTE_LOCK_PATH="${PROD_REMOTE_LOCK_PATH:-$(dirname "$REMOTE_DIR_CLEAN")/.deploy_prod.lock}"

for path_val in "$REMOTE_DIR_CLEAN" "$REMOTE_PY" "$REMOTE_RUNTIME_ENV" "$REMOTE_LOCK_PATH"; do
    if [[ "$path_val" == *"'"* || "$path_val" == *$'\n'* ]]; then
        echo "Refusing to deploy: remote path contains unsupported characters." >&2
        exit 1
    fi
done

if ! git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    echo "Git is not initialized in $ROOT_DIR" >&2
    exit 1
fi

CURRENT_BRANCH="$(git symbolic-ref --quiet --short HEAD || true)"
if [[ "$CURRENT_BRANCH" != "main" ]]; then
    if [[ -z "$CURRENT_BRANCH" ]]; then
        echo "Refusing to deploy: detached HEAD; production deploys require branch 'main'." >&2
    else
        echo "Refusing to deploy from branch '$CURRENT_BRANCH'; production deploys require 'main'." >&2
    fi
    exit 1
fi

if ! git fetch origin main; then
    echo "Refusing to deploy: git fetch origin main failed." >&2
    exit 1
fi

if ! git diff --quiet || ! git diff --cached --quiet || [[ -n "$(git ls-files --others --exclude-standard)" ]]; then
    echo "Refusing to deploy a dirty worktree." >&2
    exit 1
fi

if ! LOCAL_HEAD="$(git rev-parse --verify HEAD)"; then
    echo "Refusing to deploy: unable to resolve local HEAD." >&2
    exit 1
fi
if ! REMOTE_MAIN="$(git rev-parse --verify refs/remotes/origin/main^{commit})"; then
    echo "Refusing to deploy: unable to resolve origin/main after fetch." >&2
    exit 1
fi

DIVERGENCE="$(git rev-list --left-right --count HEAD...refs/remotes/origin/main)"
read -r LOCAL_ONLY BEHIND <<<"$DIVERGENCE"
if [[ "$LOCAL_ONLY" != "0" ]]; then
    echo "Refusing to deploy: local main has $LOCAL_ONLY local-only commit(s)." >&2
    exit 1
fi
if [[ "$BEHIND" != "0" ]]; then
    echo "Refusing to deploy: local main is behind origin/main by $BEHIND commit(s)." >&2
    exit 1
fi
if [[ "$LOCAL_HEAD" != "$REMOTE_MAIN" ]]; then
    echo "Refusing to deploy: local HEAD $LOCAL_HEAD does not equal origin/main $REMOTE_MAIN." >&2
    exit 1
fi

if [[ -z "$HOST" ]]; then
    echo "Set PROD_HOST in .env.deploy or the environment." >&2
    exit 1
fi

if [[ ",${PROD_BLOCKED_HOSTS:-}," == *",${HOST},"* && "${PROD_ALLOW_BLOCKED_HOST:-0}" != "1" ]]; then
    echo "Refusing to deploy to blocked host $HOST." >&2
    exit 1
fi

# Local candidate validation before contacting the VPS.
PYTHONDONTWRITEBYTECODE=1 python3 scripts/verify_bot_instances.py --validate
PYTHONDONTWRITEBYTECODE=1 python3 scripts/deploy_safety.py analyze-targets \
    --registry config/bot_instances.json \
    --pm2-config "$PM2_CONFIG" \
    --pm2-names "$PM2_NAMES" \
    --mode "$DEPLOY_MODE" \
    --remote-dir "$REMOTE_DIR_CLEAN"

REVISION="$(git rev-parse --short HEAD)"

LOCAL_STAGE_DIR="$(mktemp -d)"
cleanup_local() {
    local status=$?
    if [[ -n "${LOCAL_STAGE_DIR:-}" && -d "$LOCAL_STAGE_DIR" ]]; then
        rm -rf -- "$LOCAL_STAGE_DIR" 2>/dev/null || true
    fi
    exit "$status"
}
trap cleanup_local EXIT

LOCAL_ARCHIVE="${LOCAL_STAGE_DIR}/release-${REVISION}.tar.gz"
git archive --format=tar.gz -o "$LOCAL_ARCHIVE" "$LOCAL_HEAD"

echo "Deploying revision $REVISION ($LOCAL_HEAD) in mode '$DEPLOY_MODE' to ${USER_NAME}@${HOST}:${REMOTE_DIR_CLEAN}"

SSH_CMD=(ssh -o StrictHostKeyChecking=no -o ServerAliveInterval=15 -o ServerAliveCountMax=3)
if [[ -f "$SSH_KEY" ]]; then
    SSH_CMD+=(-i "$SSH_KEY")
fi
if [[ -n "$PASSWORD" ]]; then
    export SSHPASS="$PASSWORD"
    SSH_CMD=(sshpass -e "${SSH_CMD[@]}")
fi

if [[ "$DEPLOY_MODE" == "rename" ]]; then
    REMOTE_DEPLOY_SCRIPT="if [[ -f '${REMOTE_RUNTIME_ENV}' ]]; then set -a; source '${REMOTE_RUNTIME_ENV}'; set +a; fi && \
find \"\$DEPLOY_CANDIDATE_DIR\" -type f -name '*.py' ! -name '._*' -print0 | xargs -0 '${REMOTE_PY}' -m py_compile && \
'${REMOTE_PY}' \"\$DEPLOY_CANDIDATE_DIR/scripts/verify_bot_instances.py\" \
    --validate \
    --registry \"\$DEPLOY_CANDIDATE_DIR/config/bot_instances.json\" && \
'${REMOTE_PY}' \"\$DEPLOY_CANDIDATE_DIR/scripts/verify_bot_instances.py\" \
    --validate-runtime-env \
    --registry \"\$DEPLOY_CANDIDATE_DIR/config/bot_instances.json\" \
    --runtime-env '${REMOTE_RUNTIME_ENV}' \
    --pm2-names '${PM2_NAMES}' && \
'${REMOTE_PY}' \"\$DEPLOY_CANDIDATE_DIR/scripts/deploy_safety.py\" preflight-cutover \
    --registry \"\$DEPLOY_CANDIDATE_DIR/config/bot_instances.json\" \
    --runtime-env '${REMOTE_RUNTIME_ENV}' \
    --pm2-name '${PM2_NAMES}' && \
'${REMOTE_PY}' \"\$DEPLOY_CANDIDATE_DIR/scripts/deploy_safety.py\" preflight-ports \
    --mode rename \
    --registry \"\$DEPLOY_CANDIDATE_DIR/config/bot_instances.json\" \
    --pm2-config \"\$DEPLOY_CANDIDATE_DIR/${PM2_CONFIG}\" \
    --pm2-names '${PM2_NAMES}' \
    --remote-dir '${REMOTE_DIR_CLEAN}' \
    --runtime-env '${REMOTE_RUNTIME_ENV}' && \
'${REMOTE_PY}' \"\$DEPLOY_CANDIDATE_DIR/scripts/deploy_safety.py\" apply-archive \
    --archive \"\$DEPLOY_ARCHIVE_PATH\" \
    --target-dir '${REMOTE_DIR_CLEAN}' \
    --revision '${REVISION}' \
    --expected-sha256 \"\$DEPLOY_ARCHIVE_SHA256\" \
    --expected-bytes \"\$DEPLOY_ARCHIVE_BYTES\" \
    --expected-file-count \"\$DEPLOY_ARCHIVE_FILE_COUNT\" \
    --expected-full-sha \"\$DEPLOY_FULL_SHA\" \
    --pm2-config '${PM2_CONFIG}' && \
cd '${REMOTE_DIR_CLEAN}' && \
'${REMOTE_PY}' 'scripts/cutover_bot_instance.py' \
    --pm2-name '${PM2_NAMES}' \
    --config '${PM2_CONFIG}' \
    --root '${REMOTE_DIR_CLEAN}' \
    --runtime-env '${REMOTE_RUNTIME_ENV}' \
    --revision '${REVISION}' \
    --settle-seconds 3 \
    --allow-rename && \
pm2 status && \
'${REMOTE_PY}' 'scripts/verify_bot_instances.py' \
    --runtime \
    --runtime-env '${REMOTE_RUNTIME_ENV}' \
    --pm2-names '${PM2_NAMES}' \
    --migration-aware"
else
    REMOTE_DEPLOY_SCRIPT="if [[ -f '${REMOTE_RUNTIME_ENV}' ]]; then set -a; source '${REMOTE_RUNTIME_ENV}'; set +a; fi && \
find \"\$DEPLOY_CANDIDATE_DIR\" -type f -name '*.py' ! -name '._*' -print0 | xargs -0 '${REMOTE_PY}' -m py_compile && \
'${REMOTE_PY}' \"\$DEPLOY_CANDIDATE_DIR/scripts/verify_bot_instances.py\" \
    --validate \
    --registry \"\$DEPLOY_CANDIDATE_DIR/config/bot_instances.json\" && \
'${REMOTE_PY}' \"\$DEPLOY_CANDIDATE_DIR/scripts/verify_bot_instances.py\" \
    --validate-runtime-env \
    --registry \"\$DEPLOY_CANDIDATE_DIR/config/bot_instances.json\" \
    --runtime-env '${REMOTE_RUNTIME_ENV}' \
    --pm2-names '${PM2_NAMES}' && \
if ! '${REMOTE_PY}' \"\$DEPLOY_CANDIDATE_DIR/scripts/verify_bot_instances.py\" \
    --runtime \
    --registry \"\$DEPLOY_CANDIDATE_DIR/config/bot_instances.json\" \
    --runtime-env '${REMOTE_RUNTIME_ENV}' \
    --pm2-names '${PM2_NAMES}' \
    --steady-state; then \
    echo 'Refusing normal deploy: finish the rolling migration before reloading bots.' >&2; \
    exit 1; \
fi && \
'${REMOTE_PY}' \"\$DEPLOY_CANDIDATE_DIR/scripts/deploy_safety.py\" preflight-ports \
    --mode normal \
    --registry \"\$DEPLOY_CANDIDATE_DIR/config/bot_instances.json\" \
    --pm2-config \"\$DEPLOY_CANDIDATE_DIR/${PM2_CONFIG}\" \
    --pm2-names '${PM2_NAMES}' \
    --remote-dir '${REMOTE_DIR_CLEAN}' \
    --runtime-env '${REMOTE_RUNTIME_ENV}' && \
baseline_path= && \
trap 'status=\$?; if [[ -n \"\$baseline_path\" ]]; then rm -f -- \"\$baseline_path\" 2>/dev/null || true; fi; trap - EXIT; exit \"\$status\"' EXIT && \
baseline_path=\$('${REMOTE_PY}' \"\$DEPLOY_CANDIDATE_DIR/scripts/verify_prod_runtime.py\" \
    --create-log-baseline \
    --pm2-names '${PM2_NAMES}') && \
[[ -n \"\$baseline_path\" ]] && \
'${REMOTE_PY}' \"\$DEPLOY_CANDIDATE_DIR/scripts/deploy_safety.py\" apply-archive \
    --archive \"\$DEPLOY_ARCHIVE_PATH\" \
    --target-dir '${REMOTE_DIR_CLEAN}' \
    --revision '${REVISION}' \
    --expected-sha256 \"\$DEPLOY_ARCHIVE_SHA256\" \
    --expected-bytes \"\$DEPLOY_ARCHIVE_BYTES\" \
    --expected-file-count \"\$DEPLOY_ARCHIVE_FILE_COUNT\" \
    --expected-full-sha \"\$DEPLOY_FULL_SHA\" \
    --pm2-config '${PM2_CONFIG}' && \
cd '${REMOTE_DIR_CLEAN}' && \
pm2 startOrReload '${PM2_CONFIG}' --only '${PM2_NAMES}' --update-env && \
sleep 10 && \
pm2 status && \
'${REMOTE_PY}' 'scripts/verify_bot_instances.py' \
    --runtime \
    --runtime-env '${REMOTE_RUNTIME_ENV}' \
    --pm2-names '${PM2_NAMES}' \
    --steady-state && \
'${REMOTE_PY}' 'scripts/verify_prod_runtime.py' \
    --revision '${REVISION}' \
    --pm2-names '${PM2_NAMES}' \
    --root '${REMOTE_DIR_CLEAN}' \
    --startup-settle-seconds 30 \
    --log-baseline \"\$baseline_path\""
fi

REMOTE_PAYLOAD_B64="$(
    DEPLOY_ARCHIVE_LOCAL="$LOCAL_ARCHIVE" \
    DEPLOY_PM2_CONFIG="$PM2_CONFIG" \
    DEPLOY_LOCK_PATH="$REMOTE_LOCK_PATH" \
    DEPLOY_REMOTE_DIR="$REMOTE_DIR_CLEAN" \
    DEPLOY_MODE_ARG="$DEPLOY_MODE" \
    DEPLOY_REVISION_ARG="$REVISION" \
    DEPLOY_FULL_SHA_ARG="$LOCAL_HEAD" \
    DEPLOY_PM2_NAMES_ARG="$PM2_NAMES" \
    DEPLOY_SCRIPT_ARG="$REMOTE_DEPLOY_SCRIPT" \
    PYTHONDONTWRITEBYTECODE=1 python3 - <<'PY'
import base64
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))
from scripts.deploy_safety import inspect_archive

archive_info = inspect_archive(
    os.environ["DEPLOY_ARCHIVE_LOCAL"],
    pm2_config=os.environ["DEPLOY_PM2_CONFIG"],
    expected_full_sha=os.environ["DEPLOY_FULL_SHA_ARG"],
)
payload = {
    "lock_path": os.environ["DEPLOY_LOCK_PATH"],
    "remote_dir": os.environ["DEPLOY_REMOTE_DIR"],
    "mode": os.environ["DEPLOY_MODE_ARG"],
    "revision": os.environ["DEPLOY_REVISION_ARG"],
    "full_sha": os.environ["DEPLOY_FULL_SHA_ARG"],
    "pm2_names": os.environ["DEPLOY_PM2_NAMES_ARG"],
    "pm2_config": os.environ["DEPLOY_PM2_CONFIG"],
    "archive_sha256": archive_info["sha256"],
    "archive_bytes": archive_info["bytes"],
    "archive_file_count": archive_info["file_count"],
    "required_files": archive_info["required_files"],
    "deploy_script": os.environ["DEPLOY_SCRIPT_ARG"],
}
raw = json.dumps(payload, ensure_ascii=True, separators=(",", ":")).encode("utf-8")
print(base64.b64encode(raw).decode("ascii"))
PY
)"

REMOTE_BOOTSTRAP_B64="$(
    python3 -c 'import base64, sys; print(base64.b64encode(sys.stdin.buffer.read()).decode("ascii"))' <<'PY'
import base64
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile

STAGE_PREFIX = "tgpsychobot-deploy-stage-"
VALID_REV_RE = re.compile(r"^[0-9a-f]{7,40}$")
VALID_FULL_SHA_RE = re.compile(r"^[0-9a-f]{40}$")


def _normalize_member(name: str) -> str:
    if not name or "\x00" in name or "\\" in name:
        raise ValueError(f"unsafe_tar_member_name:{name!r}")
    stripped = name
    while stripped.startswith("./"):
        stripped = stripped[2:]
    if not stripped or stripped == ".":
        return ""
    if stripped.startswith("/"):
        raise ValueError(f"absolute_tar_member_path:{name!r}")
    pure = PurePosixPath(stripped)
    if any(part == ".." for part in pure.parts):
        raise ValueError(f"path_traversal_tar_member:{name!r}")
    return str(pure)


def _ensure_within(root: Path, rel_path: str) -> Path:
    resolved_root = root.resolve()
    dest = (resolved_root / rel_path).resolve()
    dest.relative_to(resolved_root)
    return dest


def _extract_verified_candidate(
    archive_path: Path,
    candidate_dir: Path,
    expected_file_count: int,
    required_files: list[str],
    expected_full_sha: str,
) -> None:
    candidate_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    resolved_root = candidate_dir.resolve()
    regular_files: set[str] = set()
    validated: list[tuple[tarfile.TarInfo, str]] = []

    with tarfile.open(archive_path, "r:gz") as archive:
        archive_commit = str(archive.pax_headers.get("comment") or "").strip()
        if archive_commit != expected_full_sha:
            raise ValueError(
                f"archive_commit_mismatch:expected={expected_full_sha}:actual={archive_commit or 'missing'}"
            )
        for member in archive.getmembers():
            if member.isdev() or member.isfifo():
                raise ValueError(f"disallowed_tar_special_file:{member.name}")
            if not (member.isfile() or member.isdir() or member.issym() or member.islnk()):
                raise ValueError(f"unsupported_tar_member_type:{member.name}")
            rel = _normalize_member(member.name)
            if not rel:
                if member.isdir():
                    continue
                raise ValueError(f"invalid_root_tar_member:{member.name}")
            dest = _ensure_within(resolved_root, rel)
            if member.issym():
                link_target = member.linkname
                if not link_target or link_target.startswith("/") or "\x00" in link_target:
                    raise ValueError(f"unsafe_tar_symlink:{rel}")
                (dest.parent / link_target).resolve().relative_to(resolved_root)
            elif member.islnk():
                link_rel = _normalize_member(member.linkname)
                if not link_rel:
                    raise ValueError(f"unsafe_tar_hardlink:{rel}")
                _ensure_within(resolved_root, link_rel)
            if member.isfile():
                regular_files.add(rel)
            validated.append((member, rel))

        if len(regular_files) != expected_file_count:
            raise ValueError(
                f"archive_file_count_mismatch:expected={expected_file_count}:actual={len(regular_files)}"
            )
        missing = sorted(req for req in required_files if req not in regular_files)
        if missing:
            raise ValueError("missing_required_archive_files:" + ",".join(missing))

        for member, rel in validated:
            dest = resolved_root / rel
            if member.isdir():
                dest.mkdir(parents=True, exist_ok=True)
            elif member.isfile():
                dest.parent.mkdir(parents=True, exist_ok=True)
                extracted = archive.extractfile(member)
                if extracted is None:
                    raise ValueError(f"unreadable_tar_member:{rel}")
                with extracted, dest.open("wb") as out_handle:
                    shutil.copyfileobj(extracted, out_handle)
                os.chmod(dest, (member.mode & 0o777) or 0o644)
            elif member.issym():
                dest.parent.mkdir(parents=True, exist_ok=True)
                os.symlink(member.linkname, dest)
            elif member.islnk():
                link_target = resolved_root / _normalize_member(member.linkname)
                dest.parent.mkdir(parents=True, exist_ok=True)
                os.link(link_target, dest)


def main() -> int:
    payload = json.loads(base64.b64decode(sys.argv[2]).decode("utf-8"))
    lock_path = Path(payload["lock_path"])
    remote_dir = Path(payload["remote_dir"])
    revision = str(payload["revision"])
    full_sha = str(payload["full_sha"])
    expected_sha256 = str(payload["archive_sha256"])
    expected_bytes = int(payload["archive_bytes"])
    expected_file_count = int(payload["archive_file_count"])
    required_files = list(payload["required_files"])

    if not VALID_REV_RE.fullmatch(revision) or not VALID_FULL_SHA_RE.fullmatch(full_sha):
        sys.stderr.write("deploy_preflight=failed reason=invalid_revision_metadata\n")
        return 1
    if not full_sha.startswith(revision):
        sys.stderr.write("deploy_preflight=failed reason=revision_sha_mismatch\n")
        return 1
    if not remote_dir.is_dir():
        sys.stderr.write(f"deploy_preflight=failed reason=remote_dir_missing:{remote_dir}\n")
        return 1
    if not lock_path.parent.is_dir():
        sys.stderr.write(f"deploy_preflight=failed reason=lock_parent_missing:{lock_path.parent}\n")
        return 1

    lock_flags = os.O_CREAT | os.O_RDWR | getattr(os, "O_CLOEXEC", 0)
    lock_fd = os.open(str(lock_path), lock_flags, 0o600)
    locked = False
    stage_dir: Path | None = None
    active_child: subprocess.Popen[bytes] | None = None

    def _terminate_child() -> None:
        if active_child is not None and active_child.poll() is None:
            try:
                os.killpg(active_child.pid, signal.SIGTERM)
            except OSError:
                pass
            try:
                active_child.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(active_child.pid, signal.SIGKILL)
                except OSError:
                    pass
                try:
                    active_child.wait(timeout=1.0)
                except subprocess.TimeoutExpired:
                    pass

    def _handle_signal(signum: int, _frame: object) -> None:
        # Unwind active_child.wait() first so Popen._waitpid_lock is released
        # before _terminate_child() runs in the finally block.
        raise SystemExit(128 + signum)

    try:
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            locked = True
        except BlockingIOError:
            holder = ""
            try:
                os.lseek(lock_fd, 0, os.SEEK_SET)
                holder = os.read(lock_fd, 4096).decode("utf-8", errors="replace").strip()
            except OSError:
                pass
            sys.stderr.write(
                f"deploy_lock=busy lock_path={lock_path} holder={holder or 'unknown'}\n"
                "Refusing concurrent deploy: another deploy already holds the server lock.\n"
            )
            return 75

        signal.signal(signal.SIGHUP, _handle_signal)
        signal.signal(signal.SIGTERM, _handle_signal)
        signal.signal(signal.SIGINT, _handle_signal)

        lock_meta = {
            "pid": os.getpid(),
            "mode": payload["mode"],
            "revision": revision,
            "full_sha": full_sha,
            "pm2_names": payload["pm2_names"],
            "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        }
        encoded = (json.dumps(lock_meta, ensure_ascii=True, sort_keys=True) + "\n").encode("utf-8")
        os.ftruncate(lock_fd, 0)
        os.lseek(lock_fd, 0, os.SEEK_SET)
        os.write(lock_fd, encoded)
        try:
            os.fsync(lock_fd)
        except OSError:
            pass
        sys.stdout.write(
            f"deploy_lock=acquired lock_path={lock_path} pid={os.getpid()} mode={payload['mode']}\n"
        )
        sys.stdout.flush()

        # Exclusive lock is held: safe to remove stale stage dirs from prior SIGKILL runs.
        for stale in lock_path.parent.glob(f"{STAGE_PREFIX}*"):
            if stale.is_dir() and not stale.is_symlink():
                shutil.rmtree(stale, ignore_errors=True)

        stage_dir = Path(tempfile.mkdtemp(prefix=STAGE_PREFIX, dir=str(lock_path.parent)))
        os.chmod(stage_dir, 0o700)
        archive_path = stage_dir / "release.tar.gz"
        candidate_dir = stage_dir / "candidate"

        digest = hashlib.sha256()
        actual_bytes = 0
        with archive_path.open("wb") as out_handle:
            while True:
                chunk = sys.stdin.buffer.read(65536)
                if not chunk:
                    break
                actual_bytes += len(chunk)
                if actual_bytes > expected_bytes:
                    sys.stderr.write(
                        f"artifact_integrity=failed reason=archive_size_exceeded:expected={expected_bytes}\n"
                    )
                    return 1
                digest.update(chunk)
                out_handle.write(chunk)

        actual_sha256 = digest.hexdigest()
        if actual_bytes != expected_bytes:
            sys.stderr.write(
                f"artifact_integrity=failed reason=archive_size_mismatch:expected={expected_bytes}:actual={actual_bytes}\n"
            )
            return 1
        if actual_sha256 != expected_sha256:
            sys.stderr.write(
                f"artifact_integrity=failed reason=archive_sha256_mismatch:expected={expected_sha256[:12]}:actual={actual_sha256[:12]}\n"
            )
            return 1

        try:
            _extract_verified_candidate(
                archive_path,
                candidate_dir,
                expected_file_count,
                required_files,
                full_sha,
            )
        except (ValueError, tarfile.TarError, EOFError, OSError) as exc:
            sys.stderr.write(f"artifact_integrity=failed reason={exc}\n")
            return 1

        (candidate_dir / "REVISION").write_text(f"{revision}\n", encoding="utf-8")
        sys.stdout.write(
            f"candidate_stage=ok revision={revision} files={expected_file_count} sha256={actual_sha256[:12]}\n"
        )
        sys.stdout.flush()

        child_env = os.environ.copy()
        child_env.update(
            {
                "DEPLOY_STAGE_DIR": str(stage_dir),
                "DEPLOY_CANDIDATE_DIR": str(candidate_dir),
                "DEPLOY_ARCHIVE_PATH": str(archive_path),
                "DEPLOY_ARCHIVE_SHA256": actual_sha256,
                "DEPLOY_ARCHIVE_BYTES": str(actual_bytes),
                "DEPLOY_ARCHIVE_FILE_COUNT": str(expected_file_count),
                "DEPLOY_LOCK_PATH": str(lock_path),
                "DEPLOY_REVISION": revision,
                "DEPLOY_FULL_SHA": full_sha,
            }
        )
        active_child = subprocess.Popen(
            ["bash", "-euo", "pipefail", "-c", payload["deploy_script"]],
            cwd=str(stage_dir),
            stdin=subprocess.DEVNULL,
            close_fds=True,
            start_new_session=True,
            env=child_env,
        )
        return int(active_child.wait())
    finally:
        for sig in (signal.SIGHUP, signal.SIGTERM, signal.SIGINT):
            try:
                signal.signal(sig, signal.SIG_IGN)
            except OSError:
                pass
        _terminate_child()
        if stage_dir is not None and stage_dir.exists():
            shutil.rmtree(stage_dir, ignore_errors=True)
        if locked:
            try:
                fcntl.flock(lock_fd, fcntl.LOCK_UN)
            except OSError:
                pass
        try:
            os.close(lock_fd)
        except OSError:
            pass


sys.exit(main())
PY
)"

"${SSH_CMD[@]}" "${USER_NAME}@${HOST}" \
    "'${REMOTE_PY}' -u -c 'import base64,sys; exec(compile(base64.b64decode(sys.argv[1]), \"<deploy_bootstrap>\", \"exec\"))' '${REMOTE_BOOTSTRAP_B64}' '${REMOTE_PAYLOAD_B64}'" \
    < "$LOCAL_ARCHIVE"

echo "Deploy complete."
