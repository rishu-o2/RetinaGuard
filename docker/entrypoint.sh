#!/bin/sh
# Container entrypoint for the RetinaGuard API.
#
# Persistent data (audit ledger, model artifacts) lives under /app/data, which
# on Render is a mounted disk. Mounted disks can come up root-owned, so when
# started as root we fix ownership first and then drop to the unprivileged
# `retinaguard` user. The application itself never runs as root.
set -e

DATA_DIR=/app/data
mkdir -p "$DATA_DIR/audit" "$DATA_DIR/models"

if [ "$(id -u)" = "0" ]; then
    chown -R retinaguard:retinaguard "$DATA_DIR"
    exec setpriv --reuid="$(id -u retinaguard)" --regid="$(id -g retinaguard)" --init-groups "$@"
fi

exec "$@"
