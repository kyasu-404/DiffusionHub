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

backup_db() {
  local db_path="$DATA_DIR/database.sqlite3"
  local label="$1"
  if [ ! -f "$db_path" ]; then
    log "No existing database at $db_path; initial migration will create it."
    return 0
  fi
  local backup_dir="$DATA_DIR/backups/$label"
  local backup_file="$backup_dir/database.sqlite3"
  if [ "$DRY_RUN" -eq 1 ]; then
    printf '[dry-run] sqlite3 online backup %s -> %s\n' "$db_path" "$backup_file"
    return 0
  fi
  mkdir -p "$backup_dir"
  python3 - "$db_path" "$backup_file" <<'PY'
import sqlite3, sys
src = sqlite3.connect(sys.argv[1])
dst = sqlite3.connect(sys.argv[2])
try:
    src.backup(dst)
finally:
    dst.close()
    src.close()
PY
  chmod 0640 "$backup_file"
  log "Database backed up to $backup_file"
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
  if [ "$NO_SYSTEMD" -eq 0 ] && command -v systemctl >/dev/null 2>&1; then
    run systemctl stop diffusionhub.service || true
  fi

  local pre_backup_file=""
  if [ -n "$current_rel" ] && [ -f "$PREFIX/releases/$current_rel/pre_migrate_backup" ]; then
    pre_backup_file="$(cat "$PREFIX/releases/$current_rel/pre_migrate_backup")"
  fi
  if [ -n "$pre_backup_file" ] && [ -f "$pre_backup_file" ]; then
    if [ -f "$DATA_DIR/database.sqlite3" ]; then
      local safety="$DATA_DIR/backups/pre-rollback-$(date -u +%Y%m%dT%H%M%SZ)"
      if [ "$DRY_RUN" -eq 1 ]; then
        printf '[dry-run] save current DB to %s and restore %s -> %s/database.sqlite3\n' "$safety" "$pre_backup_file" "$DATA_DIR"
      else
        mkdir -p "$safety"
        cp -a "$DATA_DIR/database.sqlite3" "$safety/database.sqlite3"
        cp -a "$pre_backup_file" "$DATA_DIR/database.sqlite3.rollback.tmp"
        mv -f "$DATA_DIR/database.sqlite3.rollback.tmp" "$DATA_DIR/database.sqlite3"
        if [ "$NO_SYSTEMD" -eq 0 ] && id -u "$SERVICE_USER" >/dev/null 2>&1; then
          chown "$SERVICE_USER:$SERVICE_USER" "$DATA_DIR/database.sqlite3"
        fi
        log "Restored pre-migration database from $pre_backup_file"
      fi
    fi
  else
    log "No pre-migration DB backup recorded for rollback; keeping existing database."
  fi

  if [ "$DRY_RUN" -eq 1 ]; then
    printf '[dry-run] ln -sfn %s/backend %s/backend\n' "$rel_dir" "$PREFIX"
    printf '[dry-run] ln -sfn %s/frontend %s/frontend\n' "$rel_dir" "$PREFIX"
  else
    ln -sfn "$rel_dir/backend" "$PREFIX/backend"
    ln -sfn "$rel_dir/frontend" "$PREFIX/frontend"
    echo "$target" > "$PREFIX/current"
  fi
  if [ "$NO_SYSTEMD" -eq 0 ] && command -v systemctl >/dev/null 2>&1; then
    run systemctl start diffusionhub.service
  fi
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

  run mkdir -p "$PREFIX/releases" "$PREFIX/engines/vanilla" "$PREFIX/engines/vega" "$PREFIX/engines/experimental"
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

  if [ "$NO_SYSTEMD" -eq 0 ] && command -v systemctl >/dev/null 2>&1; then
    systemctl stop diffusionhub.service 2>/dev/null || true
  fi

  local backup_path=""
  backup_path="$(backup_db "pre-migrate-$VERSION" | tail -n 1 || true)"
  if [ -n "$backup_path" ] && [ -f "$backup_path" ]; then
    echo "$backup_path" > "$rel_dir/pre_migrate_backup"
  fi

  log "Running SQLite migrations..."
  (
    cd "$rel_dir/backend"
    DIFFUSIONHUB_LAYOUT=production \
    DIFFUSIONHUB_DATA="$DATA_DIR" \
    DIFFUSIONHUB_DB="$DATA_DIR/database.sqlite3" \
    .venv/bin/python -c 'from pathlib import Path; import os; from backend.store import Store; Store(Path(os.environ["DIFFUSIONHUB_DB"])).migrate()'
  )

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
    systemctl restart diffusionhub.service
    log "systemd unit diffusionhub.service enabled and started (default $HOST:$PORT, overridden by config.env if set)"
  fi

  log "Install of release '$VERSION' completed cleanly."
}

case "$ACTION" in
  install) do_install ;;
  rollback) do_rollback ;;
  uninstall) do_uninstall ;;
esac
