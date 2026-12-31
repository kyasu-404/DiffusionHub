#!/usr/bin/env bash
# Idempotent DiffusionHub installer, upgrader, rollback and uninstall script
# Target: Ubuntu Server 26.04 x86_64. Never modifies kernel, GTT, BIOS, power,
# firewall, or existing /opt/stable-diffusion services.
set -euo pipefail

PREFIX="/opt/diffusionhub"
DATA_DIR="/var/lib/diffusionhub"
ETC_DIR="/etc/diffusionhub"
MODELS_DIR="/var/lib/stable-diffusion/models"
SERVICE_USER="diffusionhub"
HOST="127.0.0.1"
PORT="8000"
MODE="external"
SOURCE_DIR="$(cd "$(dirname "$0")/.." && pwd)"
VERSION=""
DRY_RUN=0
NO_SYSTEMD=0
ACTION="install"
ROLLBACK_TARGET=""

usage() {
  cat <<EOF
Usage: $0 [options]
  --dry-run                Validate prerequisites and print actions without changing files
  --source DIR             Repository checkout directory (default: $SOURCE_DIR)
  --prefix DIR             Install root (default: $PREFIX)
  --data DIR               Data directory (default: $DATA_DIR)
  --etc DIR                Config directory (default: $ETC_DIR)
  --models-dir DIR         Existing models directory (mounted, never copied)
  --user NAME              Service user (default: $SERVICE_USER)
  --host IP                Web app listen IP (default: $HOST)
  --port PORT              Web app HTTP port (default: $PORT)
  --mode MODE              external | managed | mock (default: $MODE)
  --version TAG            Release version label (default: git short SHA + timestamp)
  --no-systemd             Skip useradd and systemd unit installation (for isolated tests)
  --rollback [RELEASE]     Roll back to previous release and compatible pre-migration DB backup
  --uninstall              Remove app releases and service while preserving data, config and weights
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY_RUN=1 ;;
    --source) SOURCE_DIR="$2"; shift ;;
    --prefix) PREFIX="$2"; shift ;;
    --data) DATA_DIR="$2"; shift ;;
    --etc) ETC_DIR="$2"; shift ;;
    --models-dir) MODELS_DIR="$2"; shift ;;
    --user) SERVICE_USER="$2"; shift ;;
    --host) HOST="$2"; shift ;;
    --port) PORT="$2"; shift ;;
    --mode) MODE="$2"; shift ;;
    --version) VERSION="$2"; shift ;;
    --no-systemd) NO_SYSTEMD=1 ;;
    --rollback)
      ACTION="rollback"
      if [ $# -ge 2 ] && [[ "$2" != --* ]]; then
        ROLLBACK_TARGET="$2"; shift
      fi
      ;;
    --uninstall) ACTION="uninstall" ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
  shift
done

log() { printf '[diffusionhub-install] %s\n' "$*" >&2; }
run() {
  if [ "$DRY_RUN" -eq 1 ]; then
    printf '[dry-run] %s\n' "$*"
  else
    "$@"
  fi
}

check_arch_and_tools() {
  local os arch
  os="$(uname -s)"
  arch="$(uname -m)"
  if [ "$os" != "Linux" ] || [ "$arch" != "x86_64" ]; then
    echo "Unsupported platform: $os/$arch (expected Linux/x86_64)" >&2
    exit 1
  fi
  for cmd in python3 uv; do
    if ! command -v "$cmd" >/dev/null 2>&1; then
      echo "Missing required dependency: $cmd" >&2
      exit 1
    fi
  done
  python3 -c 'import sys; assert sys.version_info >= (3, 12), sys.version'
  if [ ! -f "$SOURCE_DIR/web/dist/index.html" ]; then
    if ! command -v npm >/dev/null 2>&1; then
      echo "Missing npm (and no prebuilt web/dist/index.html found)" >&2
      exit 1
    fi
  fi
  local check_dir
  check_dir="$(dirname "$PREFIX")"
  mkdir -p "$check_dir" 2>/dev/null || true
  local avail_kb
  avail_kb="$(df -Pk "${check_dir}" 2>/dev/null | awk 'NR==2 {print $4}')"
  if [ -n "$avail_kb" ] && [ "$avail_kb" -lt 1048576 ]; then
    echo "Insufficient free disk space under $check_dir (< 1 GiB)" >&2
    exit 1
  fi
  log "Platform OK ($os/$arch), Python & uv verified."
}

check_port() {
  if [ "$NO_SYSTEMD" -eq 0 ] && systemctl is-active --quiet diffusionhub.service 2>/dev/null; then
    log "Existing diffusionhub.service is active (upgrade will restart it cleanly)."
    return 0
  fi
  local bind_host="$HOST"
  local bind_port="$PORT"
  if [ -f "$ETC_DIR/config.env" ]; then
    local cfg_host cfg_port
    cfg_host="$(grep -E '^DIFFUSIONHUB_HOST=' "$ETC_DIR/config.env" 2>/dev/null | tail -n 1 | cut -d= -f2- || true)"
    cfg_port="$(grep -E '^DIFFUSIONHUB_PORT=' "$ETC_DIR/config.env" 2>/dev/null | tail -n 1 | cut -d= -f2- || true)"
    [ -n "$cfg_host" ] && bind_host="$cfg_host"
    [ -n "$cfg_port" ] && bind_port="$cfg_port"
  fi
  python3 - "$bind_host" "$bind_port" <<'PY'
import socket, sys
host, port = sys.argv[1], int(sys.argv[2])
with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
    try:
        s.bind((host, port))
    except OSError:
        sys.exit(f"Port {host}:{port} is already in use")
PY
  log "Port $bind_host:$bind_port is available."
}

SERVICE_WAS_ACTIVE=0

get_code_schema_version() {
  local backend_dir="$1"
  python3 - "$backend_dir" <<'PY'
from pathlib import Path
import sys

root = Path(sys.argv[1])
candidates = [root / "backend" / "migrations", root / "migrations"]
max_ver = 0
for mig_dir in candidates:
    if mig_dir.is_dir():
        for f in mig_dir.glob("*.sql"):
            if f.stem.isdigit():
                max_ver = max(max_ver, int(f.stem))
print(max_ver)
PY
}

get_db_schema_version() {
  local db_path="$1"
  python3 - "$db_path" <<'PY'
import sqlite3, sys
from pathlib import Path

p = Path(sys.argv[1])
if not p.is_file():
    sys.exit("Database file not found")
con = sqlite3.connect(f"file:{p}?mode=ro", uri=True, timeout=10)
try:
    ver = con.execute("PRAGMA user_version").fetchone()[0]
    print(int(ver))
finally:
    con.close()
PY
}

verify_sqlite_backup() {
  local backup_file="$1"
  local expected_max_schema="${2:-}"
  local expected_exact_schema="${3:-}"
  python3 - "$backup_file" "$expected_max_schema" "$expected_exact_schema" <<'PY'
import hashlib, json, sqlite3, sys
from pathlib import Path

backup_path = Path(sys.argv[1])
max_schema_arg = sys.argv[2]
exact_schema_arg = sys.argv[3]

if not backup_path.is_file() or backup_path.is_symlink():
    sys.exit(f"Backup file missing or invalid: {backup_path}")
if backup_path.stat().st_size == 0:
    sys.exit(f"Backup file is empty: {backup_path}")

meta_path = backup_path.parent / "metadata.json"
meta_schema = None
if meta_path.is_file():
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        sys.exit(f"Backup metadata corrupted ({meta_path}): {exc}")
    expected_sha = meta.get("sha256")
    if not isinstance(expected_sha, str) or len(expected_sha) != 64:
        sys.exit(f"Backup metadata missing valid sha256: {meta_path}")
    h = hashlib.sha256()
    with backup_path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    if h.hexdigest() != expected_sha:
        sys.exit(f"Backup SHA-256 mismatch for {backup_path}")
    if "schema_version" in meta and isinstance(meta["schema_version"], int):
        meta_schema = meta["schema_version"]

con = sqlite3.connect(f"file:{backup_path}?mode=ro", uri=True, timeout=10)
try:
    rows = con.execute("PRAGMA integrity_check").fetchall()
    if rows != [("ok",)]:
        sys.exit(f"Backup integrity_check failed for {backup_path}: {rows}")
    ver = int(con.execute("PRAGMA user_version").fetchone()[0])
finally:
    con.close()

if meta_schema is not None and ver != meta_schema:
    sys.exit(
        f"Backup schema version ({ver}) does not match metadata ({meta_schema})"
    )
if max_schema_arg and ver > int(max_schema_arg):
    sys.exit(
        f"Backup schema version ({ver}) is newer than target release max ({max_schema_arg})"
    )
if exact_schema_arg and ver != int(exact_schema_arg):
    sys.exit(
        f"Backup schema version ({ver}) does not match expected target version ({exact_schema_arg})"
    )

print(ver)
PY
}

stop_service_and_wait() {
  SERVICE_WAS_ACTIVE=0
  if [ "$NO_SYSTEMD" -eq 0 ] && command -v systemctl >/dev/null 2>&1; then
    if systemctl is-active --quiet diffusionhub.service 2>/dev/null; then
      SERVICE_WAS_ACTIVE=1
      log "Stopping diffusionhub.service..."
      systemctl stop diffusionhub.service
      local i
      for i in $(seq 1 60); do
        if ! systemctl is-active --quiet diffusionhub.service 2>/dev/null; then
          local state
          state="$(systemctl show -p ActiveState --value diffusionhub.service 2>/dev/null || echo inactive)"
          if [ "$state" != "deactivating" ] && [ "$state" != "active" ]; then
            log "Confirmed diffusionhub.service is stopped ($state)."
            return 0
          fi
        fi
        sleep 0.5
      done
      echo "Timed out waiting for diffusionhub.service to stop; aborting." >&2
      return 1
    fi
  fi
  return 0
}

start_service_and_wait() {
  local action="${1:-start}"
  if [ "$NO_SYSTEMD" -eq 0 ] && command -v systemctl >/dev/null 2>&1; then
    systemctl "$action" diffusionhub.service
    local i
    for i in $(seq 1 40); do
      if systemctl is-active --quiet diffusionhub.service 2>/dev/null; then
        log "Confirmed diffusionhub.service is active."
        return 0
      fi
      sleep 0.5
    done
    echo "diffusionhub.service failed to become active after $action." >&2
    return 1
  fi
  return 0
}

restore_db_atomic() {
  local backup_file="$1"
  local db_path="$DATA_DIR/database.sqlite3"
  verify_sqlite_backup "$backup_file" >/dev/null
  python3 - "$backup_file" "$db_path" <<'PY'
import os, shutil, sqlite3, sys
from pathlib import Path

src = Path(sys.argv[1])
dst = Path(sys.argv[2])
dst.parent.mkdir(parents=True, exist_ok=True)
tmp = dst.parent / f".{dst.name}.restore.{os.getpid()}.tmp"
try:
    with src.open("rb") as fin, tmp.open("wb") as fout:
        shutil.copyfileobj(fin, fout, 1024 * 1024)
        fout.flush()
        os.fsync(fout.fileno())
    os.chmod(tmp, 0o640)
    con = sqlite3.connect(f"file:{tmp}?mode=ro", uri=True, timeout=10)
    try:
        rows = con.execute("PRAGMA integrity_check").fetchall()
        if rows != [("ok",)]:
            raise RuntimeError(f"Restored temp DB failed integrity_check: {rows}")
    finally:
        con.close()
    # Remove any stale WAL/SHM sidecars while service is confirmed stopped.
    for suffix in ("-wal", "-shm"):
        side = Path(str(dst) + suffix)
        if side.exists():
            side.unlink()
    os.replace(tmp, dst)
    dir_fd = os.open(dst.parent, os.O_DIRECTORY)
    try:
        os.fsync(dir_fd)
    finally:
        os.close(dir_fd)
except Exception:
    tmp.unlink(missing_ok=True)
    raise
PY
  if [ "$NO_SYSTEMD" -eq 0 ] && id -u "$SERVICE_USER" >/dev/null 2>&1; then
    chown "$SERVICE_USER:$SERVICE_USER" "$db_path"
  fi
}

backup_db() {
  local db_path="$DATA_DIR/database.sqlite3"
  local label="$1"
  local source_rel="${2:-}"
  local target_rel="${3:-}"
  if [ ! -f "$db_path" ]; then
    log "No existing database at $db_path; initial migration will create it."
    return 0
  fi
  local backup_dir="$DATA_DIR/backups/$label"
  local backup_file="$backup_dir/database.sqlite3"
  if [ "$DRY_RUN" -eq 1 ]; then
    printf '[dry-run] verified sqlite3 online backup %s -> %s\n' "$db_path" "$backup_file" >&2
    return 0
  fi
  mkdir -p "$backup_dir" || {
    echo "Failed to create backup directory: $backup_dir" >&2
    return 1
  }
  if ! python3 - "$db_path" "$backup_file" "$source_rel" "$target_rel" <<'PY'
import hashlib, json, os, sqlite3, sys
from datetime import datetime, timezone
from pathlib import Path

src_path = Path(sys.argv[1])
dst_path = Path(sys.argv[2])
source_rel = sys.argv[3] or None
target_rel = sys.argv[4] or None
tmp_db = dst_path.parent / f".{dst_path.name}.{os.getpid()}.tmp"
tmp_meta = dst_path.parent / f".metadata.{os.getpid()}.tmp"

src = None
dst = None
try:
    src = sqlite3.connect(str(src_path), timeout=10)
    src_ver = int(src.execute("PRAGMA user_version").fetchone()[0])
    dst = sqlite3.connect(str(tmp_db), timeout=10)
    src.backup(dst)
    dst.commit()
    rows = dst.execute("PRAGMA integrity_check").fetchall()
    if rows != [("ok",)]:
        raise RuntimeError(f"Backup integrity_check failed: {rows}")
    dst_ver = int(dst.execute("PRAGMA user_version").fetchone()[0])
    if dst_ver != src_ver:
        raise RuntimeError(
            f"Backup schema version mismatch: expected {src_ver}, got {dst_ver}"
        )
    dst.close()
    dst = None
    src.close()
    src = None

    with tmp_db.open("rb") as f:
        os.fsync(f.fileno())
    os.chmod(tmp_db, 0o640)

    h = hashlib.sha256()
    with tmp_db.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    digest = h.hexdigest()
    size = tmp_db.stat().st_size

    os.replace(tmp_db, dst_path)

    meta = {
        "backup_file": str(dst_path),
        "sha256": digest,
        "schema_version": dst_ver,
        "source_release": source_rel,
        "target_release": target_rel,
        "db_size": size,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    raw_meta = (json.dumps(meta, indent=2) + "\n").encode("utf-8")
    with tmp_meta.open("wb") as mf:
        mf.write(raw_meta)
        mf.flush()
        os.fsync(mf.fileno())
    os.chmod(tmp_meta, 0o640)
    os.replace(tmp_meta, dst_path.parent / "metadata.json")

    dir_fd = os.open(dst_path.parent, os.O_DIRECTORY)
    try:
        os.fsync(dir_fd)
    finally:
        os.close(dir_fd)
except Exception:
    if dst is not None:
        dst.close()
    if src is not None:
        src.close()
    tmp_db.unlink(missing_ok=True)
    tmp_meta.unlink(missing_ok=True)
    raise
PY
  then
    echo "SQLite online backup failed for $db_path -> $backup_file" >&2
    return 1
  fi
  if [ ! -f "$backup_file" ] || [ ! -f "$backup_dir/metadata.json" ]; then
    echo "Backup artifacts missing after backup_db: $backup_file" >&2
    return 1
  fi
  verify_sqlite_backup "$backup_file" >/dev/null || {
    echo "Backup verification failed for $backup_file" >&2
    return 1
  }
  log "Verified database backup written to $backup_file"
  echo "$backup_file"
}

do_uninstall() {
  log "Uninstalling DiffusionHub application from $PREFIX (preserving $DATA_DIR, $ETC_DIR, $PREFIX/engines, and $MODELS_DIR)..."
  if [ "$NO_SYSTEMD" -eq 0 ] && command -v systemctl >/dev/null 2>&1; then
    run systemctl disable --now diffusionhub.service || true
    run rm -f /etc/systemd/system/diffusionhub.service
    run systemctl daemon-reload || true
  fi
  run rm -rf "$PREFIX/releases" "$PREFIX/backend" "$PREFIX/frontend" "$PREFIX/current" "$PREFIX/previous"
  log "Uninstall complete. User images, database ($DATA_DIR), config ($ETC_DIR) and weights ($MODELS_DIR) were preserved."
}

do_rollback() {
  local target="$ROLLBACK_TARGET"
  if [ -z "$target" ]; then
    if [ ! -f "$PREFIX/previous" ]; then
      echo "No previous release recorded in $PREFIX/previous" >&2
      exit 1
    fi
    target="$(cat "$PREFIX/previous")"
  fi
  local rel_dir="$PREFIX/releases/$target"
  if [ ! -d "$rel_dir/backend" ] || [ ! -d "$rel_dir/frontend" ]; then
    echo "Rollback release not found or incomplete: $rel_dir" >&2
    exit 1
  fi
  local current_rel=""
  [ -f "$PREFIX/current" ] && current_rel="$(cat "$PREFIX/current")"
  log "Rolling back DiffusionHub from '${current_rel:-none}' to '$target'..."

  local target_code_schema target_recorded_schema=""
  target_code_schema="$(get_code_schema_version "$rel_dir/backend")"
  if [ -f "$rel_dir/schema_version" ]; then
    target_recorded_schema="$(cat "$rel_dir/schema_version")"
  fi

  local need_db_restore=0
  local target_backup_file=""
  if [ -f "$DATA_DIR/database.sqlite3" ] && [ "$target" != "$current_rel" ]; then
    need_db_restore=1
    if [ -f "$rel_dir/db_snapshot" ]; then
      target_backup_file="$(cat "$rel_dir/db_snapshot")"
    else
      # Fallback ONLY for an immediate single-hop rollback when legacy metadata exists.
      local direct_prev=""
      if [ -n "$current_rel" ] && [ -f "$PREFIX/releases/$current_rel/previous_release" ]; then
        direct_prev="$(cat "$PREFIX/releases/$current_rel/previous_release")"
      elif [ -f "$PREFIX/previous" ]; then
        direct_prev="$(cat "$PREFIX/previous")"
      fi
      if [ -n "$current_rel" ] && [ "$target" = "$direct_prev" ] && [ -f "$PREFIX/releases/$current_rel/pre_migrate_backup" ]; then
        target_backup_file="$(cat "$PREFIX/releases/$current_rel/pre_migrate_backup")"
      fi
    fi

    if [ -z "$target_backup_file" ]; then
      echo "No verified DB snapshot mapped to target release '$target'; refusing rollback to prevent release/DB version mismatch." >&2
      exit 1
    fi
    if [ ! -f "$target_backup_file" ]; then
      echo "DB snapshot for target release '$target' is missing: $target_backup_file" >&2
      exit 1
    fi
    if ! verify_sqlite_backup "$target_backup_file" "$target_code_schema" "$target_recorded_schema" >/dev/null; then
      echo "DB snapshot verification failed for target release '$target' ($target_backup_file); aborting rollback." >&2
      exit 1
    fi
  fi

  if [ "$DRY_RUN" -eq 1 ]; then
    if [ "$need_db_restore" -eq 1 ]; then
      printf '[dry-run] stop service, online backup current DB, restore verified %s -> %s/database.sqlite3\n' "$target_backup_file" "$DATA_DIR"
    fi
    printf '[dry-run] ln -sfn %s/backend %s/backend\n' "$rel_dir" "$PREFIX"
    printf '[dry-run] ln -sfn %s/frontend %s/frontend\n' "$rel_dir" "$PREFIX"
    printf '[dry-run] verify target release DB compatibility and start service\n'
    return 0
  fi

  stop_service_and_wait

  local safety_backup=""
  if [ "$need_db_restore" -eq 1 ]; then
    local safety_label="pre-rollback-$(date -u +%Y%m%dT%H%M%SZ)-${current_rel:-none}-to-${target}-$$"
    if ! safety_backup="$(backup_db "$safety_label" "$current_rel" "$target")"; then
      echo "Failed to create safety backup of current database before rollback; aborting." >&2
      if [ "$SERVICE_WAS_ACTIVE" -eq 1 ]; then
        start_service_and_wait start || true
      fi
      exit 1
    fi
    if [ -z "$safety_backup" ] || [ ! -f "$safety_backup" ] || [ ! -f "$(dirname "$safety_backup")/metadata.json" ] || ! verify_sqlite_backup "$safety_backup" >/dev/null; then
      echo "Safety backup verification failed before rollback (${safety_backup:-empty}); aborting without modifying current database." >&2
      if [ "$SERVICE_WAS_ACTIVE" -eq 1 ]; then
        start_service_and_wait start || true
      fi
      exit 1
    fi

    # Warn if outputs/sidecars or DB records were created after the target snapshot.
    python3 - "$DATA_DIR/outputs" "$DATA_DIR/database.sqlite3" "$target_backup_file" "$safety_backup" <<'PY'
import sqlite3, sys
from pathlib import Path

outputs_dir = Path(sys.argv[1])
cur_db = Path(sys.argv[2])
snap_db = Path(sys.argv[3])
safety_db = Path(sys.argv[4])

snap_mtime = snap_db.stat().st_mtime
newer_files = 0
if outputs_dir.is_dir():
    for p in outputs_dir.iterdir():
        try:
            if p.is_file() and p.stat().st_mtime > snap_mtime:
                newer_files += 1
        except OSError:
            pass

def count_jobs(path: Path) -> int:
    try:
        con = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=5)
        try:
            row = con.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='jobs'"
            ).fetchone()
            return int(con.execute("SELECT count(*) FROM jobs").fetchone()[0]) if row else 0
        finally:
            con.close()
    except sqlite3.Error:
        return 0

cur_jobs = count_jobs(cur_db)
snap_jobs = count_jobs(snap_db)
if newer_files > 0 or cur_jobs > snap_jobs:
    print(
        f"[diffusionhub-install] WARNING: Preserving {newer_files} post-snapshot output/sidecar file(s) "
        f"in {outputs_dir}; {max(0, cur_jobs - snap_jobs)} newer DB record(s) archived in {safety_db} "
        f"will not appear in the rolled-back DB until re-imported.",
        file=sys.stderr,
    )
PY

    restore_db_atomic "$target_backup_file"
    log "Restored verified database snapshot for release '$target' from $target_backup_file"
  fi

  ln -sfn "$rel_dir/backend" "$PREFIX/backend"
  ln -sfn "$rel_dir/frontend" "$PREFIX/frontend"
  echo "$target" > "$PREFIX/current"
  if [ -f "$rel_dir/previous_release" ]; then
    local next_prev
    next_prev="$(cat "$rel_dir/previous_release")"
    if [ -n "$next_prev" ] && [ -d "$PREFIX/releases/$next_prev/backend" ]; then
      echo "$next_prev" > "$PREFIX/previous"
    else
      rm -f "$PREFIX/previous"
    fi
  else
    rm -f "$PREFIX/previous"
  fi

  log "Verifying rolled-back release '$target' DB compatibility and re-migration readiness..."
  if ! (
    cd "$PREFIX/backend"
    DIFFUSIONHUB_LAYOUT=production \
    DIFFUSIONHUB_DATA="$DATA_DIR" \
    DIFFUSIONHUB_DB="$DATA_DIR/database.sqlite3" \
    .venv/bin/python -c 'from pathlib import Path; import os; from backend.store import Store; s = Store(Path(os.environ["DIFFUSIONHUB_DB"])); s.migrate();
with s.connect() as db:
    assert [tuple(r) for r in db.execute("PRAGMA integrity_check").fetchall()] == [("ok",)]'
  ); then
    echo "Post-rollback verification failed for release '$target'!" >&2
    exit 1
  fi

  start_service_and_wait start
  log "Rollback to $target complete."
}

do_install() {
  check_arch_and_tools
  check_port

  if [ -z "$VERSION" ]; then
    local sha="local"
    if [ -d "$SOURCE_DIR/.git" ] && command -v git >/dev/null 2>&1; then
      sha="$(git -C "$SOURCE_DIR" rev-parse --short HEAD 2>/dev/null || echo local)"
    fi
    VERSION="$(date -u +%Y%m%dT%H%M%SZ)-$sha"
  fi
  local rel_dir="$PREFIX/releases/$VERSION"
  local prev_rel=""
  [ -f "$PREFIX/current" ] && prev_rel="$(cat "$PREFIX/current")"

  log "Installing DiffusionHub release '$VERSION' from $SOURCE_DIR -> $PREFIX"
  log "Data: $DATA_DIR | Config: $ETC_DIR | Models (read-only): $MODELS_DIR | Mode: $MODE"

  if [ "$NO_SYSTEMD" -eq 0 ]; then
    if ! id -u "$SERVICE_USER" >/dev/null 2>&1; then
      run useradd --system --home-dir "$DATA_DIR" --shell /usr/sbin/nologin --user-group "$SERVICE_USER"
    fi
    if getent group render >/dev/null 2>&1; then
      run usermod -aG render "$SERVICE_USER"
    fi
  fi

  run mkdir -p "$PREFIX/releases" "$PREFIX/engines/vanilla" "$PREFIX/engines/vega" "$PREFIX/engines/vega-current" "$PREFIX/engines/experimental"
  run mkdir -p "$DATA_DIR/outputs" "$DATA_DIR/thumbnails" "$DATA_DIR/trash" "$DATA_DIR/benchmarks" "$DATA_DIR/backups" "$DATA_DIR/.cache"
  run mkdir -p "$ETC_DIR"

  if [ "$DRY_RUN" -eq 1 ]; then
    printf '[dry-run] copy backend + uv sync --locked --no-dev into %s/backend\n' "$rel_dir"
    printf '[dry-run] build/copy frontend static assets into %s/frontend\n' "$rel_dir"
    backup_db "pre-upgrade-$VERSION"
    printf '[dry-run] run SQLite migrations against %s/database.sqlite3\n' "$DATA_DIR"
    printf '[dry-run] atomically link %s/backend and %s/frontend -> %s\n' "$PREFIX" "$PREFIX" "$rel_dir"
    if [ ! -f "$ETC_DIR/config.env" ]; then
      printf '[dry-run] create initial %s/config.env (preserving on future upgrades)\n' "$ETC_DIR"
    else
      printf '[dry-run] preserve existing %s/config.env\n' "$ETC_DIR"
    fi
    log "Dry run succeeded with zero modifications."
    return 0
  fi

  mkdir -p "$rel_dir/backend" "$rel_dir/frontend"
  cp -a "$SOURCE_DIR/backend" "$rel_dir/backend/"
  cp -a "$SOURCE_DIR/pyproject.toml" "$SOURCE_DIR/uv.lock" "$rel_dir/backend/"
  find "$rel_dir/backend" -name "__pycache__" -o -name "test_*.py" -exec rm -rf {} + 2>/dev/null || true

  log "Installing locked Python production dependencies via uv..."
  (cd "$rel_dir/backend" && uv sync --locked --no-dev --quiet)

  if [ -f "$SOURCE_DIR/web/dist/index.html" ]; then
    log "Copying prebuilt static frontend from $SOURCE_DIR/web/dist..."
    cp -a "$SOURCE_DIR/web/dist/." "$rel_dir/frontend/"
  else
    log "Building static frontend with npm..."
    local tmp_web
    tmp_web="$(mktemp -d)"
    trap 'rm -rf "$tmp_web"' RETURN
    cp -a "$SOURCE_DIR/web/." "$tmp_web/"
    (cd "$tmp_web" && npm ci --no-audit --no-fund && npm run build)
    cp -a "$tmp_web/dist/." "$rel_dir/frontend/"
    rm -rf "$tmp_web"
    trap - RETURN
  fi

  # Preserve existing config.env on upgrades; never overwrite owner settings.
  if [ ! -f "$ETC_DIR/config.env" ]; then
    sed \
      -e "s|^DIFFUSIONHUB_DATA=.*|DIFFUSIONHUB_DATA=$DATA_DIR|" \
      -e "s|^DIFFUSIONHUB_DB=.*|DIFFUSIONHUB_DB=$DATA_DIR/database.sqlite3|" \
      -e "s|^DIFFUSIONHUB_STATIC=.*|DIFFUSIONHUB_STATIC=$PREFIX/frontend|" \
      -e "s|^DIFFUSIONHUB_MODE=.*|DIFFUSIONHUB_MODE=$MODE|" \
      -e "s|^DIFFUSIONHUB_MODELS_DIR=.*|DIFFUSIONHUB_MODELS_DIR=$MODELS_DIR|" \
      -e "s|^DIFFUSIONHUB_ENGINES_DIR=.*|DIFFUSIONHUB_ENGINES_DIR=$PREFIX/engines|" \
      "$SOURCE_DIR/deploy/config.env.example" > "$ETC_DIR/config.env"
    chmod 0640 "$ETC_DIR/config.env"
    log "Created initial config at $ETC_DIR/config.env"
  else
    log "Preserving existing config at $ETC_DIR/config.env"
  fi

  local code_schema
  code_schema="$(get_code_schema_version "$rel_dir/backend")"
  echo "$code_schema" > "$rel_dir/code_schema_version"
  if [ -n "$prev_rel" ] && [ "$prev_rel" != "$VERSION" ]; then
    echo "$prev_rel" > "$rel_dir/previous_release"
  fi

  stop_service_and_wait

  local backup_path=""
  if [ -f "$DATA_DIR/database.sqlite3" ]; then
    local backup_label="pre-migrate-$VERSION-$(date -u +%Y%m%dT%H%M%SZ)-$$"
    if ! backup_path="$(backup_db "$backup_label" "$prev_rel" "$VERSION")"; then
      echo "Refusing to run migrations because pre-migration database backup failed." >&2
      if [ "$SERVICE_WAS_ACTIVE" -eq 1 ]; then
        log "Restoring previous working diffusionhub.service..."
        start_service_and_wait start || true
      fi
      exit 1
    fi
    if [ -z "$backup_path" ] || [ ! -f "$backup_path" ] || [ ! -f "$(dirname "$backup_path")/metadata.json" ] || ! verify_sqlite_backup "$backup_path" >/dev/null; then
      echo "Refusing to run migrations because database backup failed verification: ${backup_path:-empty}" >&2
      if [ "$SERVICE_WAS_ACTIVE" -eq 1 ]; then
        log "Restoring previous working diffusionhub.service..."
        start_service_and_wait start || true
      fi
      exit 1
    fi
    echo "$backup_path" > "$rel_dir/pre_migrate_backup"
    if [ -n "$prev_rel" ] && [ "$prev_rel" != "$VERSION" ] && [ -d "$PREFIX/releases/$prev_rel" ]; then
      echo "$backup_path" > "$PREFIX/releases/$prev_rel/db_snapshot"
    fi
  fi

  log "Running SQLite migrations..."
  if ! (
    cd "$rel_dir/backend"
    DIFFUSIONHUB_LAYOUT=production \
    DIFFUSIONHUB_DATA="$DATA_DIR" \
    DIFFUSIONHUB_DB="$DATA_DIR/database.sqlite3" \
    .venv/bin/python -c 'from pathlib import Path; import os; from backend.store import Store; Store(Path(os.environ["DIFFUSIONHUB_DB"])).migrate()'
  ); then
    echo "SQLite migrations failed for release '$VERSION'; aborting upgrade." >&2
    if [ -n "$backup_path" ] && [ -f "$backup_path" ]; then
      log "Restoring pre-migration database backup $backup_path..."
      restore_db_atomic "$backup_path" || true
    fi
    if [ "$SERVICE_WAS_ACTIVE" -eq 1 ]; then
      log "Restarting previous working diffusionhub.service..."
      start_service_and_wait start || true
    fi
    exit 1
  fi

  if [ -f "$DATA_DIR/database.sqlite3" ]; then
    get_db_schema_version "$DATA_DIR/database.sqlite3" > "$rel_dir/schema_version"
  fi

  if [ -n "$prev_rel" ] && [ "$prev_rel" != "$VERSION" ]; then
    echo "$prev_rel" > "$PREFIX/previous"
  fi
  ln -sfn "$rel_dir/backend" "$PREFIX/backend"
  ln -sfn "$rel_dir/frontend" "$PREFIX/frontend"
  echo "$VERSION" > "$PREFIX/current"

  if [ "$NO_SYSTEMD" -eq 0 ]; then
    chown -R root:root "$rel_dir"
    chown -R "$SERVICE_USER:$SERVICE_USER" "$DATA_DIR"
    chmod 0750 "$DATA_DIR"
    chown root:"$SERVICE_USER" "$ETC_DIR" "$ETC_DIR/config.env"
    chmod 0750 "$ETC_DIR"
    chmod 0640 "$ETC_DIR/config.env"

    sed \
      -e "s|User=diffusionhub|User=$SERVICE_USER|g" \
      -e "s|Group=diffusionhub|Group=$SERVICE_USER|g" \
      -e "s|/opt/diffusionhub|$PREFIX|g" \
      -e "s|/var/lib/diffusionhub|$DATA_DIR|g" \
      -e "s|/etc/diffusionhub|$ETC_DIR|g" \
      -e "s|/var/lib/stable-diffusion/models|$MODELS_DIR|g" \
      -e "s|Environment=DIFFUSIONHUB_HOST=127.0.0.1|Environment=DIFFUSIONHUB_HOST=$HOST|g" \
      -e "s|Environment=DIFFUSIONHUB_PORT=8000|Environment=DIFFUSIONHUB_PORT=$PORT|g" \
      "$SOURCE_DIR/deploy/diffusionhub.service" > /etc/systemd/system/diffusionhub.service
    chmod 0644 /etc/systemd/system/diffusionhub.service
    systemctl daemon-reload
    systemctl enable diffusionhub.service
    start_service_and_wait restart
    log "systemd unit diffusionhub.service enabled and started (default $HOST:$PORT, overridden by config.env if set)"
  fi

  log "Install of release '$VERSION' completed cleanly."
}

case "$ACTION" in
  install) do_install ;;
  rollback) do_rollback ;;
  uninstall) do_uninstall ;;
esac
