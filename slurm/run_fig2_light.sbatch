#!/bin/bash
#SBATCH --job-name=cp_light
#SBATCH --account=rfphd
#SBATCH --qos=rfphd
#SBATCH --partition=rtx
#SBATCH --exclude=cn04
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=48:00:00
#SBATCH --array=0-1
#SBATCH --signal=B:USR1@300
#SBATCH --output=logs/fig2_light_%A_%a.out
#SBATCH --error=logs/fig2_light_%A_%a.err

export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCHINDUCTOR_CACHE_DIR="/tmp/inductor_${USER}_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
mkdir -p "$TORCHINDUCTOR_CACHE_DIR"

# Cluster Python module (verify exact tag on cluster via `module avail python`).
# Set USE_LOCAL_ENV=1 when running locally without Slurm / Lmod modules.
if [ "${USE_LOCAL_ENV:-0}" -eq 0 ] && type module >/dev/null 2>&1; then
    module load python/3.15.5
fi
if [ -f "$HOME/venv/bin/activate" ]; then
    source "$HOME/venv/bin/activate"
fi

WORKSPACE="${WORKSPACE:-$HOME/completep_clean}"
cd "$WORKSPACE" || exit 1
mkdir -p logs results

CHILD_PID=""
PREEMPTED=0
forward_usr1() {
    echo "[Worker $SLURM_ARRAY_TASK_ID] Slurm USR1 trapped. Forwarding to train.py (PID=$CHILD_PID)..."
    PREEMPTED=1
    if [ -n "$CHILD_PID" ]; then
        kill -USR1 "$CHILD_PID" 2>/dev/null
    fi
}
trap forward_usr1 USR1

DEPTHS=(32 16 8 4 2)
MODES=("completep" "alpha_05" "mup")
BASE_LRS=(0.0625 0.03125 0.015625 0.0078125 0.00390625 0.001953125 0.0009765625)

RUN_INDEX=0
for DEPTH in "${DEPTHS[@]}"; do
    for MODE in "${MODES[@]}"; do
        LRS=("${BASE_LRS[@]}")
        if [ "$MODE" == "alpha_05" ]; then
            if [ "$DEPTH" -ge 64 ]; then
                LRS+=(0.00048828125 0.000244140625)
            elif [ "$DEPTH" -ge 32 ]; then
                LRS+=(0.00048828125)
            fi
        elif [ "$MODE" == "mup" ]; then
            if [ "$DEPTH" -ge 64 ]; then
                LRS+=(0.00048828125 0.000244140625 0.0001220703125)
            elif [ "$DEPTH" -ge 16 ]; then
                LRS+=(0.00048828125 0.000244140625)
            fi
        fi

        for LR in "${LRS[@]}"; do
            if [ $(( RUN_INDEX % 2 )) -eq "$SLURM_ARRAY_TASK_ID" ]; then
                RUN_DIR="results/fig2_slimpajama_300m/${MODE}/depth${DEPTH}_lr${LR}_seed1"
                if [ -f "${RUN_DIR}/DONE" ]; then
                    echo "[Worker $SLURM_ARRAY_TASK_ID] Skipping completed run: ${RUN_DIR}"
                    RUN_INDEX=$(( RUN_INDEX + 1 ))
                    continue
                fi
                if [ -f "${RUN_DIR}/DIVERGED" ]; then
                    echo "[Worker $SLURM_ARRAY_TASK_ID] Skipping diverged run: ${RUN_DIR}"
                    RUN_INDEX=$(( RUN_INDEX + 1 ))
                    continue
                fi
                mkdir -p "$RUN_DIR"
                echo "[Worker $SLURM_ARRAY_TASK_ID] Launching: Depth=${DEPTH}, Mode=${MODE}, LR=${LR}"

                MUP_FLAG="True"
                ALPHA_FLAG="True"
                ALPHA_VAL="1.0"
                if [ "$MODE" == "mup" ]; then
                    ALPHA_FLAG="False"
                    ALPHA_VAL="0.0"
                elif [ "$MODE" == "alpha_05" ]; then
                    ALPHA_FLAG="True"
                    ALPHA_VAL="0.5"
                fi

                BS=8
                GA=16
                EVAL_ITERS=100
                if [ "$DEPTH" -eq 128 ]; then
                    BS=4
                    GA=32
                    EVAL_ITERS=200
                fi

                GRAD_CKPT="False"
                if [ "$DEPTH" -ge 16 ]; then
                    GRAD_CKPT="True"
                fi

                INIT_FROM="scratch"
                if [ -f "${RUN_DIR}/ckpt.pt" ]; then
                    INIT_FROM="resume"
                    echo "[Worker $SLURM_ARRAY_TASK_ID] Resuming from checkpoint in ${RUN_DIR}"
                fi

                DEPTH_MULT=$(python3 -c "print(float($DEPTH / 2))")
                PREEMPTED=0
                python train.py \
                    --dataset=slimpajama_300m \
                    --sequential_data=True \
                    --out_dir="$RUN_DIR" \
                    --n_layer="$DEPTH" \
                    --n_head=4 \
                    --n_embd=256 \
                    --block_size=2048 \
                    --batch_size="$BS" \
                    --gradient_accumulation_steps="$GA" \
                    --max_iters=1145 \
                    --lr_decay_iters=1145 \
                    --warmup_iters=115 \
                    --learning_rate="$LR" \
                    --min_lr=0.0 \
                    --weight_decay=0.0 \
                    --adam_eps=1e-16 \
                    --decay_lr=True \
                    --bias=False \
                    --dropout=0.0 \
                    --beta1=0.9 \
                    --beta2=0.95 \
                    --grad_clip=1.0 \
                    --mup_enabled="$MUP_FLAG" \
                    --depth_alpha_enabled="$ALPHA_FLAG" \
                    --depth_alpha_exp="$ALPHA_VAL" \
                    --depth_multiplier="$DEPTH_MULT" \
                    --mup_width_multiplier=1.0 \
                    --mup_input_alpha=1.0 \
                    --mup_output_alpha=1.0 \
                    --init_std=0.02 \
                    --dtype="bfloat16" \
                    --compile=True \
                    --csv_log=True \
                    --always_save_checkpoint=False \
                    --never_save_checkpoint=False \
                    --ckpt_interval=250 \
                    --eval_interval=1145 \
                    --eval_iters="$EVAL_ITERS" \
                    --log_interval=100 \
                    --gpu_peak_flops=125e12 \
                    --seed=1 \
                    --device=cuda \
                    --use_grad_checkpointing="$GRAD_CKPT" \
                    --init_from="$INIT_FROM" &
                CHILD_PID=$!
                wait "$CHILD_PID"
                EXIT_CODE=$?
                while [ "$PREEMPTED" -eq 1 ] && kill -0 "$CHILD_PID" 2>/dev/null; do
                    wait "$CHILD_PID"
                    EXIT_CODE=$?
                done
                if [ "$PREEMPTED" -eq 1 ] && [ "$EXIT_CODE" -gt 128 ]; then
                    wait "$CHILD_PID"
                    EXIT_CODE=$?
                fi
                CHILD_PID=""

                if [ $EXIT_CODE -eq 0 ]; then
                    touch "${RUN_DIR}/DONE"
                    rm -f "${RUN_DIR}/ckpt.pt"
                    echo "[Worker $SLURM_ARRAY_TASK_ID] Completed: ${RUN_DIR}"
                elif [ $EXIT_CODE -eq 2 ]; then
                    touch "${RUN_DIR}/DIVERGED"
                    rm -f "${RUN_DIR}/ckpt.pt"
                    echo "[Worker $SLURM_ARRAY_TASK_ID] Marked as diverged: ${RUN_DIR}"
                elif [ $EXIT_CODE -eq 99 ]; then
                    echo "[Worker $SLURM_ARRAY_TASK_ID] Trapped preemption. Checkpoint saved. Stopping worker."
                    exit 0
                else
                    echo "[Worker $SLURM_ARRAY_TASK_ID] Failed with code $EXIT_CODE on ${RUN_DIR}"
                    exit $EXIT_CODE
                fi
            fi
            RUN_INDEX=$(( RUN_INDEX + 1 ))
        done
    done
done
