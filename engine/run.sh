#!/bin/sh
# Use only for isolated lab builds. Never modify the installed server.
set -eu
unset SD_VK_TILE SD_VK_F16_ACT
export GGML_VK_DISABLE_F16=1 GGML_VK_DISABLE_COOPMAT2=1
exec "$@"
