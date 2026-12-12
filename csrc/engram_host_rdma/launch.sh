#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Opt-in A2 Host RDMA profile. Check the initiator and responder limits first.
set -euo pipefail
if (( $# == 0 )); then
    echo "Usage: bash launch.sh COMMAND [ARG ...]" >&2
    exit 2
fi
export HCOM_MAX_RD_ATOMIC="${HCOM_MAX_RD_ATOMIC:-16}"
if ! [[ $HCOM_MAX_RD_ATOMIC =~ ^[1-9][0-9]{0,2}$ ]] || (( HCOM_MAX_RD_ATOMIC > 255 )); then
    echo "HCOM_MAX_RD_ATOMIC must be an integer in [1, 255]" >&2
    exit 2
fi
exec "$@"
