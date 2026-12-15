#!/usr/bin/env bash
set -euo pipefail

# Automate sync -> data check -> sbatch -> optional wait & fetch
# Uses OpenSSH ControlMaster so you only enter your SSH password once per run.

CLUSTER_USER="${CLUSTER_USER:-sam.sahil}"
CLUSTER_HOST="${CLUSTER_HOST:-10.1.45.201}"
REMOTE="${CLUSTER_USER}@${CLUSTER_HOST}"
REMOTE_DIR="${REMOTE_DIR:-completep_clean}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOCAL_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

MODE="${1:-}"
WAIT_FLAG="${2:-}"

usage() {
    cat <<EOF
Usage: $(basename "$0") <mode> [--wait]

Modes:
  fig2-light   Sync, check data, submit slurm/run_fig2_light.sbatch
  fig2-heavy   Sync, check data, submit slurm/run_fig2_heavy.sbatch
  fig2         Sync, check data, submit both run_fig2_light.sbatch and run_fig2_heavy.sbatch
  status       Show squeue --me and recent sacct jobs
  fetch        Pull logs/ and results/ from cluster and run scripts/plot_fig2.py if results exist

Environment overrides:
  CLUSTER_USER (default: sam.sahil)
  CLUSTER_HOST (default: 10.1.45.201)
  REMOTE_DIR   (default: completep_clean)
EOF
    exit 1
}

[ -z "$MODE" ] && usage

CTL_DIR="$(mktemp -d)"
CTL_SOCK="${CTL_DIR}/cm.sock"
SSH_OPTS=(-o "ControlPath=${CTL_SOCK}" -o "ServerAliveInterval=30" -o "ServerAliveCountMax=6")

cleanup() {
    ssh -S "$CTL_SOCK" -O exit "$REMOTE" >/dev/null 2>&1 || true
    rm -rf "$CTL_DIR"
}
trap cleanup EXIT

echo "=== Opening SSH connection to ${REMOTE} (enter password once) ==="
ssh -M -N -f -o "ControlPersist=12h" "${SSH_OPTS[@]}" "$REMOTE"

remote_run() {
    ssh "${SSH_OPTS[@]}" "$REMOTE" "$@"
}

sync_to_cluster() {
    echo "=== Syncing ${LOCAL_DIR} -> ${REMOTE}:${REMOTE_DIR}/ ==="
    rsync -avz --exclude='.git' --exclude='__pycache__' \
        --exclude='logs/' --exclude='results/' \
        -e "ssh ${SSH_OPTS[*]}" \
        "${LOCAL_DIR}/" "${REMOTE}:${REMOTE_DIR}/"
}

prepare_and_verify() {
    echo "=== Checking dataset on cluster ==="
    remote_run "set -euo pipefail
        if type module >/dev/null 2>&1; then module load python/3.15.5; fi
        source ~/venv/bin/activate
        cd ~/${REMOTE_DIR}
        mkdir -p logs results
        if [ ! -s data/slimpajama_300m/train.bin ] || [ ! -s data/slimpajama_300m/val.bin ]; then
            echo 'Dataset binaries missing; running prepare.py...'
            python3 -u data/slimpajama_300m/prepare.py
        else
            echo 'Dataset binaries present:'
            ls -lh data/slimpajama_300m/train.bin data/slimpajama_300m/val.bin
        fi"
}

fetch_results() {
    echo "=== Pulling logs/ and results/ from cluster ==="
    mkdir -p "${LOCAL_DIR}/logs" "${LOCAL_DIR}/results"
    rsync -avz -e "ssh ${SSH_OPTS[*]}" "${REMOTE}:${REMOTE_DIR}/logs/" "${LOCAL_DIR}/logs/"
    rsync -avz -e "ssh ${SSH_OPTS[*]}" "${REMOTE}:${REMOTE_DIR}/results/" "${LOCAL_DIR}/results/"
    if [ -d "${LOCAL_DIR}/results/fig2_slimpajama_300m" ] && [ -f "${LOCAL_DIR}/scripts/plot_fig2.py" ]; then
        echo "=== Generating Figure 2 plot ==="
        python3 "${LOCAL_DIR}/scripts/plot_fig2.py" || echo "Plot skipped (check pandas/matplotlib locally)."
    fi
}

submit_job() {
    local sbatch_file="$1"
    local extra_args=""
    if [ "$WAIT_FLAG" = "--wait" ]; then
        extra_args="--wait"
    fi
    echo "=== Submitting ${sbatch_file} ${extra_args} ==="
    remote_run "cd ~/${REMOTE_DIR} && sbatch ${extra_args} ${sbatch_file}"
}

case "$MODE" in
    fig2-light)
        sync_to_cluster
        prepare_and_verify
        submit_job "slurm/run_fig2_light.sbatch"
        [ "$WAIT_FLAG" = "--wait" ] && fetch_results
        ;;
    fig2-heavy)
        sync_to_cluster
        prepare_and_verify
        submit_job "slurm/run_fig2_heavy.sbatch"
        [ "$WAIT_FLAG" = "--wait" ] && fetch_results
        ;;
    fig2)
        sync_to_cluster
        prepare_and_verify
        OUT1=$(remote_run "cd ~/${REMOTE_DIR} && sbatch slurm/run_fig2_light.sbatch")
        OUT2=$(remote_run "cd ~/${REMOTE_DIR} && sbatch slurm/run_fig2_heavy.sbatch")
        echo "$OUT1"
        echo "$OUT2"
        if [ "$WAIT_FLAG" = "--wait" ]; then
            J1=$(echo "$OUT1" | awk '/Submitted batch job/{print $4}')
            J2=$(echo "$OUT2" | awk '/Submitted batch job/{print $4}')
            echo "Waiting for jobs ${J1}, ${J2}..."
            while remote_run "squeue -h -j ${J1},${J2} | grep -q ."; do
                sleep 60
            done
            fetch_results
        fi
        ;;
    status)
        remote_run "squeue --me; echo '--- Recent sacct ---'; sacct -S \$(date -d '3 days ago' +%Y-%m-%d) --format=JobID%14,JobName%12,Partition%8,State%12,ExitCode,Elapsed,NodeList"
        ;;
    fetch)
        fetch_results
        ;;
    *)
        usage
        ;;
esac
