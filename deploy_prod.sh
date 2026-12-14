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
ALLOW_PARTIAL_SHARED_RELOAD="${PROD_ALLOW_PARTIAL_SHARED_RELOAD:-0}"

for arg in "$@"; do
    case "$arg" in
        -h|--help)
            cat <<'EOF'
Usage: ./deploy_prod.sh

Environment variables:
  PROD_PASSWORD    Optional. SSH password; without it an SSH key is used.
  PROD_SSH_KEY     Optional. Defaults to ~/.ssh/yc_key.
  PROD_HOST        Required. It may be set in the local .env.deploy.
  PROD_USER        Optional. Defaults to root.
  PROD_REMOTE_DIR  Optional. Defaults to /root/telegram_bots/newbots.
                   Server-side lock and deploy transaction state files are derived
                   canonically on the VPS from realpath(PROD_REMOTE_DIR) and shared
                   across both normal and rename modes (cannot be bypassed by env).
  PROD_REMOTE_PY   Optional. Defaults to /root/telegram_bots/venv/bin/python.
  PROD_RUNTIME_ENV Optional. Remote untracked runtime environment file.
  PROD_PM2_CONFIG  Optional. Relative PM2 ecosystem config path (default: ecosystem.config.js).
  PROD_PM2_NAMES   Optional in normal mode; canonical subset, or exactly one in rename mode.
                   NOTE: PROD_REMOTE_DIR is shared by all managed instances, so partial
                   PROD_PM2_NAMES in normal mode is REFUSED by default (it is NOT an
                   isolated single-instance deploy and causes mixed-revision skew).
  PROD_ALLOW_PARTIAL_SHARED_RELOAD=1 explicitly acknowledges shared-directory mixed-revision
                   risk when passing a partial PROD_PM2_NAMES subset in normal mode.
  PROD_ALLOW_PM2_RENAME=1 enables one-instance legacy-to-canonical cutover.
  PROD_BLOCKED_HOSTS Optional comma-separated denylist for accidental deploy protection.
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
if [[ "$ALLOW_PARTIAL_SHARED_RELOAD" != "0" && "$ALLOW_PARTIAL_SHARED_RELOAD" != "1" ]]; then
    echo "Refusing to deploy: PROD_ALLOW_PARTIAL_SHARED_RELOAD must be 0 or 1." >&2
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

for path_val in "$REMOTE_DIR_CLEAN" "$REMOTE_PY" "$REMOTE_RUNTIME_ENV"; do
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

# Local candidate validation & shared-directory partial reload policy before contacting VPS.
ANALYZE_ARGS=(
    --registry config/bot_instances.json
    --pm2-config "$PM2_CONFIG"
    --pm2-names "$PM2_NAMES"
    --mode "$DEPLOY_MODE"
    --remote-dir "$REMOTE_DIR_CLEAN"
)
if [[ "$ALLOW_PARTIAL_SHARED_RELOAD" == "1" ]]; then
    ANALYZE_ARGS+=(--allow-partial-shared-reload)
fi
PYTHONDONTWRITEBYTECODE=1 python3 scripts/verify_bot_instances.py --validate
PYTHONDONTWRITEBYTECODE=1 python3 scripts/deploy_safety.py analyze-targets "${ANALYZE_ARGS[@]}"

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
    REMOTE_DEPLOY_SCRIPT="baseline_path= && \
trap 'status=\$?; if [[ -n \"\${baseline_path:-}\" ]]; then rm -f -- \"\$baseline_path\" 2>/dev/null || true; fi; if [[ -n \"\${DEPLOY_STAGE_DIR:-}\" && -d \"\$DEPLOY_STAGE_DIR\" ]]; then rm -rf -- \"\$DEPLOY_STAGE_DIR\" 2>/dev/null || true; fi; trap - EXIT; exit \"\$status\"' EXIT && \
if [[ -f '${REMOTE_RUNTIME_ENV}' ]]; then set -a; source '${REMOTE_RUNTIME_ENV}'; set +a; fi && \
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
    --remote-py '${REMOTE_PY}' \
    --candidate-dir \"\$DEPLOY_CANDIDATE_DIR\" \
    --runtime-env '${REMOTE_RUNTIME_ENV}' && \
'${REMOTE_PY}' \"\$DEPLOY_CANDIDATE_DIR/scripts/deploy_safety.py\" apply-archive \
    --archive \"\$DEPLOY_ARCHIVE_PATH\" \
    --target-dir '${REMOTE_DIR_CLEAN}' \
    --revision '${REVISION}' \
    --expected-sha256 \"\$DEPLOY_ARCHIVE_SHA256\" \
    --expected-bytes \"\$DEPLOY_ARCHIVE_BYTES\" \
    --expected-file-count \"\$DEPLOY_ARCHIVE_FILE_COUNT\" \
    --expected-full-sha \"\$DEPLOY_FULL_SHA\" \
    --pm2-config '${PM2_CONFIG}' \
    --mode rename \
    --pm2-names '${PM2_NAMES}' && \
cd '${REMOTE_DIR_CLEAN}' && \
'${REMOTE_PY}' 'scripts/deploy_safety.py' mark-phase \
    --remote-dir '${REMOTE_DIR_CLEAN}' \
    --phase cutting_over \
    --mode rename \
    --revision '${REVISION}' \
    --full-sha \"\$DEPLOY_FULL_SHA\" \
    --pm2-names '${PM2_NAMES}' && \
'${REMOTE_PY}' 'scripts/cutover_bot_instance.py' \
    --pm2-name '${PM2_NAMES}' \
    --config '${PM2_CONFIG}' \
    --root '${REMOTE_DIR_CLEAN}' \
    --runtime-env '${REMOTE_RUNTIME_ENV}' \
    --revision '${REVISION}' \
    --settle-seconds 3 \
    --allow-rename && \
'${REMOTE_PY}' 'scripts/deploy_safety.py' run-pm2 \
    --remote-dir '${REMOTE_DIR_CLEAN}' -- pm2 status && \
'${REMOTE_PY}' 'scripts/deploy_safety.py' mark-phase \
    --remote-dir '${REMOTE_DIR_CLEAN}' \
    --phase verifying_runtime \
    --mode rename \
    --revision '${REVISION}' \
    --full-sha \"\$DEPLOY_FULL_SHA\" \
    --pm2-names '${PM2_NAMES}' && \
'${REMOTE_PY}' 'scripts/verify_bot_instances.py' \
    --runtime \
    --runtime-env '${REMOTE_RUNTIME_ENV}' \
    --pm2-names '${PM2_NAMES}' \
    --migration-aware && \
'${REMOTE_PY}' 'scripts/deploy_safety.py' mark-phase \
    --remote-dir '${REMOTE_DIR_CLEAN}' \
    --phase completed \
    --mode rename \
    --revision '${REVISION}' \
    --full-sha \"\$DEPLOY_FULL_SHA\" \
    --pm2-names '${PM2_NAMES}'"
else
    REMOTE_DEPLOY_SCRIPT="baseline_path= && \
trap 'status=\$?; if [[ -n \"\${baseline_path:-}\" ]]; then rm -f -- \"\$baseline_path\" 2>/dev/null || true; fi; if [[ -n \"\${DEPLOY_STAGE_DIR:-}\" && -d \"\$DEPLOY_STAGE_DIR\" ]]; then rm -rf -- \"\$DEPLOY_STAGE_DIR\" 2>/dev/null || true; fi; trap - EXIT; exit \"\$status\"' EXIT && \
if [[ -f '${REMOTE_RUNTIME_ENV}' ]]; then set -a; source '${REMOTE_RUNTIME_ENV}'; set +a; fi && \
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
    --remote-py '${REMOTE_PY}' \
    --candidate-dir \"\$DEPLOY_CANDIDATE_DIR\" \
    --runtime-env '${REMOTE_RUNTIME_ENV}' && \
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
    --pm2-config '${PM2_CONFIG}' \
    --mode normal \
    --pm2-names '${PM2_NAMES}' && \
cd '${REMOTE_DIR_CLEAN}' && \
'${REMOTE_PY}' 'scripts/deploy_safety.py' run-pm2 \
    --remote-dir '${REMOTE_DIR_CLEAN}' \
    --phase reloading_pm2 \
    --mode normal \
    --revision '${REVISION}' \
    --full-sha \"\$DEPLOY_FULL_SHA\" \
    --pm2-names '${PM2_NAMES}' -- \
    pm2 startOrReload '${PM2_CONFIG}' --only '${PM2_NAMES}' --update-env && \
sleep 10 && \
'${REMOTE_PY}' 'scripts/deploy_safety.py' run-pm2 \
    --remote-dir '${REMOTE_DIR_CLEAN}' -- pm2 status && \
'${REMOTE_PY}' 'scripts/deploy_safety.py' mark-phase \
    --remote-dir '${REMOTE_DIR_CLEAN}' \
    --phase verifying_runtime \
    --mode normal \
    --revision '${REVISION}' \
    --full-sha \"\$DEPLOY_FULL_SHA\" \
    --pm2-names '${PM2_NAMES}' && \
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
    --log-baseline \"\$baseline_path\" && \
'${REMOTE_PY}' 'scripts/deploy_safety.py' mark-phase \
    --remote-dir '${REMOTE_DIR_CLEAN}' \
    --phase completed \
    --mode normal \
    --revision '${REVISION}' \
    --full-sha \"\$DEPLOY_FULL_SHA\" \
    --pm2-names '${PM2_NAMES}'"
fi

REMOTE_PAYLOAD_B64="$(
    DEPLOY_ARCHIVE_LOCAL="$LOCAL_ARCHIVE" \
    DEPLOY_PM2_CONFIG="$PM2_CONFIG" \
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
    "remote_dir": os.environ["DEPLOY_REMOTE_DIR"],
    "mode": os.environ["DEPLOY_MODE_ARG"],
    "revision": os.environ["DEPLOY_REVISION_ARG"],
    "full_sha": os.environ["DEPLOY_FULL_SHA_ARG"],
    "pm2_names": os.environ["DEPLOY_PM2_NAMES_ARG"],
    "pm2_config": os.environ["DEPLOY_PM2_CONFIG"],
    "archive_sha256": archive_info["sha256"],
    "archive_bytes": archive_info["bytes"],
    "archive_file_count": archive_info["file_count"],
    "deploy_script": os.environ["DEPLOY_SCRIPT_ARG"],
}
raw = json.dumps(payload, ensure_ascii=True, separators=(",", ":")).encode("utf-8")
print(base64.b64encode(raw).decode("ascii"))
PY
)"

# Minimal remote bootstrap: acquires canonical realpath-derived flock on an
# inheritable FD, checks incomplete-mutation state, verifies exact archive bytes
# + SHA-256, extracts ONLY scripts/deploy_safety.py, and execs into it in-place
# (same PID, same inherited flock FD; zero duplicated tar/policy logic).
REMOTE_BOOTSTRAP_B64="$(
    PYTHONDONTWRITEBYTECODE=1 python3 -c 'import base64, sys; print(base64.b64encode(sys.stdin.buffer.read()).decode("ascii"))' <<'PY'
import base64
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tarfile
import tempfile


def main() -> int:
    payload_b64 = sys.argv[2]
    payload = json.loads(base64.b64decode(payload_b64).decode("utf-8"))
    remote_dir = Path(os.path.realpath(str(payload["remote_dir"])))
    if not remote_dir.is_dir() or remote_dir == remote_dir.parent:
        sys.stderr.write(f"deploy_preflight=failed reason=remote_dir_invalid:{remote_dir}\n")
        return 1

    lock_dir = remote_dir.parent
    target_key = hashlib.sha256(str(remote_dir).encode("utf-8")).hexdigest()[:16]
    lock_path = lock_dir / f".deploy_prod.{target_key}.lock"
    state_path = lock_dir / f".deploy_prod.{target_key}.state.json"
    stage_prefix = f".deploy_prod_stage_{target_key}_"

    raw_fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(raw_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        holder = ""
        try:
            os.lseek(raw_fd, 0, os.SEEK_SET)
            holder = os.read(raw_fd, 4096).decode("utf-8", errors="replace").strip()
        except OSError:
            pass
        os.close(raw_fd)
        sys.stderr.write(
            f"deploy_lock=busy lock_path={lock_path} holder={holder or 'unknown'}\n"
            "Refusing concurrent deploy: another deploy already holds the server lock.\n"
        )
        return 75

    lock_fd = fcntl.fcntl(raw_fd, fcntl.F_DUPFD, 9)
    os.close(raw_fd)
    os.set_inheritable(lock_fd, True)

    lock_meta = {
        "pid": os.getpid(),
        "mode": payload["mode"],
        "revision": payload["revision"],
        "full_sha": payload["full_sha"],
        "pm2_names": payload["pm2_names"],
        "canonical_remote_dir": str(remote_dir),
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

    # Fail-closed early before reading stdin or staging if a prior deploy left an
    # incomplete mutation state.
    if state_path.exists():
        try:
            prev = json.loads(state_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            sys.stderr.write(
                f"deploy_preflight=failed reason=corrupted_deploy_state:{state_path}:{type(exc).__name__}\n"
            )
            os.close(lock_fd)
            return 76
        if not isinstance(prev, dict) or prev.get("state") != "completed":
            sys.stderr.write(
                f"deploy_preflight=failed reason=incomplete_deploy=detected "
                f"state_path={state_path} detail={json.dumps(prev, ensure_ascii=True, sort_keys=True)}\n"
            )
            os.close(lock_fd)
            return 76

    expected_bytes = int(payload["archive_bytes"])
    expected_sha256 = str(payload["archive_sha256"])
    stage_dir = Path(tempfile.mkdtemp(prefix=stage_prefix, dir=str(lock_dir)))
    os.chmod(stage_dir, 0o700)
    archive_path = stage_dir / "release.tar.gz"
    try:
        digest = hashlib.sha256()
        actual_bytes = 0
        with archive_path.open("wb") as out_handle:
            while True:
                chunk = sys.stdin.buffer.read(65536)
                if not chunk:
                    break
                actual_bytes += len(chunk)
                if actual_bytes > expected_bytes:
                    raise ValueError(f"archive_size_exceeded:expected={expected_bytes}")
                digest.update(chunk)
                out_handle.write(chunk)
        actual_sha256 = digest.hexdigest()
        if actual_bytes != expected_bytes:
            raise ValueError(
                f"archive_size_mismatch:expected={expected_bytes}:actual={actual_bytes}"
            )
        if actual_sha256 != expected_sha256:
            raise ValueError(
                f"archive_sha256_mismatch:expected={expected_sha256[:12]}:actual={actual_sha256[:12]}"
            )

        bootstrap_safety = stage_dir / "_bootstrap_deploy_safety.py"
        with tarfile.open(archive_path, "r:gz") as tf:
            member = None
            for item in tf.getmembers():
                norm = item.name
                while norm.startswith("./"):
                    norm = norm[2:]
                if norm == "scripts/deploy_safety.py":
                    if not item.isfile():
                        raise ValueError("deploy_safety_not_regular_file")
                    member = item
                    break
            if member is None:
                raise ValueError("missing_deploy_safety_script")
            extracted = tf.extractfile(member)
            if extracted is None:
                raise ValueError("unreadable_deploy_safety_script")
            with extracted, bootstrap_safety.open("wb") as out_handle:
                shutil.copyfileobj(extracted, out_handle)
        os.chmod(bootstrap_safety, 0o700)
    except (ValueError, tarfile.TarError, EOFError, OSError) as exc:
        shutil.rmtree(stage_dir, ignore_errors=True)
        os.close(lock_fd)
        sys.stderr.write(f"artifact_integrity=failed reason={exc}\n")
        return 1

    os.execv(
        sys.executable,
        [
            sys.executable,
            str(bootstrap_safety),
            "bootstrap-exec",
            "--payload-b64",
            payload_b64,
            "--stage-dir",
            str(stage_dir),
            "--lock-fd",
            str(lock_fd),
        ],
    )
    return 1


sys.exit(main())
PY
)"

"${SSH_CMD[@]}" "${USER_NAME}@${HOST}" \
    "'${REMOTE_PY}' -u -c 'import base64,sys; exec(compile(base64.b64decode(sys.argv[1]), \"<deploy_bootstrap>\", \"exec\"))' '${REMOTE_BOOTSTRAP_B64}' '${REMOTE_PAYLOAD_B64}'" \
    < "$LOCAL_ARCHIVE"

echo "Deploy complete."
