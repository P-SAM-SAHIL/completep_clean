# CompleteP — Figure 2 Depth-Transfer Reproduction

A clean PyTorch / nanoGPT implementation reproducing **Figure 2** from Dey et al., *"Don't be lazy: CompleteP enables compute-efficient deep transformers"* ([arXiv:2505.01618](https://arxiv.org/abs/2505.01618)), comparing **SP / $\mu$P**, **$\alpha = 0.5$**, and **CompleteP ($\alpha = 1.0$)** across depths $L \in \{2, 4, 8, 16, 32, 64, 128\}$ on 300M SlimPajama tokens.

![Reproduced Figure 2](results/reproduced_figure2.png)

---

## References

- **CompleteP Paper**: Dey et al., *Don't be lazy: CompleteP enables compute-efficient deep transformers* ([arXiv:2505.01618](https://arxiv.org/abs/2505.01618))
- **Adam $\epsilon$ Eq. 40 Fix**: Separate `adam_eps` scaling for hidden vs. embedding/unembedding layers per Eq. 40 ([arXiv:2512.22382](https://arxiv.org/abs/2512.22382), noted in [`model.py`](model.py#L340))
- **Codebase Base**: Derived from nanoGPT / GPT-2 ([OpenAI GPT-2](https://github.com/openai/gpt-2/blob/master/src/model.py), [HF Transformers](https://github.com/huggingface/transformers/blob/main/src/transformers/models/gpt2/modeling_gpt2.py)), with CSV logging (`csv_logging.py`) by Gavia Gray.

---

## Where Outputs Are Located

- **Reproduced Figure 2 Plot**: [`results/reproduced_figure2.png`](results/reproduced_figure2.png) — 4-panel plot showing LR sweeps for **SP / $\mu$P**, **$\alpha = 0.5$**, **CompleteP ($\alpha = 1.0$)**, and **Transferred Validation Loss vs. Depth $L$** (transferring the optimal $L=2$ learning rate $\eta^*$ across depths alongside per-depth optima).
- **Experiment Run Artifacts**: [`results/fig2_slimpajama_300m/`](results/fig2_slimpajama_300m/) — 162 completed runs (`59` in `mup/`, `54` in `alpha_05/`, `49` in `completep/`), organized as:
  ```text
  results/fig2_slimpajama_300m/<mode>/depth<L>_lr<LR>_seed1/
  ├── config.json   # Full resolved training hyperparameters
  ├── log.csv       # step, iter, train/loss, val/loss, lr, mfu
  └── DONE          # Completion marker (checkpoints removed on completion)
  ```
- **Slurm Logs**: [`logs/`](logs/) — stdout/stderr from the Figure 2 array jobs (`fig2_light_20749_{0,1}.{out,err}` for $L \le 32$, `fig2_heavy_20750_{0,1}.{out,err}` for $L \in \{64, 128\}$).

---

## How It Works

CompleteP extends $\mu$P from width scaling ($m_N = \text{width} / N_{\text{base}}$) to joint **width + depth scaling** ($m_L = L / L_{\text{base}}$) with a depth exponent $\alpha \in [0.5, 1.0]$ (`depth_alpha_exp`). Residual branches are scaled down as $m_L^{-\alpha}$ while hidden learning rates and Adam $\epsilon$ are adjusted accordingly so feature updates remain depth-invariant as $L$ grows.

In the Figure 2 sweeps, width is fixed at `n_embd=256`, `n_head=4` (`mup_width_multiplier=1.0`), and base depth is $L_{\text{base}} = 2$ (`depth_multiplier = L / 2`), so SP and $\mu$P coincide on width while depth varies from $L=2$ to $L=128$.

### Table 1 Scaling Factors → Code Mapping

> **Note**: Table 1 of Dey et al. specifies the hyperparameter scaling rules mapped below; Table 2 in the paper reports downstream zero-shot benchmark accuracies, which this pretraining repository does not compute.

| Table 1 / Paper Factor | Implementation Location | Scaling Rule & Regimes |
|---|---|---|
| **Attention scaling** (`1/d_head` vs `1/sqrt(d_head)`) | [`CausalSelfAttention.forward`](model.py#L64-L68) | `1.0 / k.size(-1)` unless `mup_disable_attention_scaling=True` (uses `1/sqrt(d_head)`). *Nuance*: `1/d_head` applies even if `mup_enabled=False` unless disabled explicitly. |
| **$\text{ReLU}^2$ activation** | [`MLP.forward`](model.py#L99) | `F.relu(x).square()` across all runs. |
| **Residual scaling** ($m_L^{-\alpha}$) | [`Block.__init__` & `forward`](model.py#L112-L119) | `residual_scaling = m_L ** (-alpha)` when `depth_alpha_enabled=True` (`α=0.5`, `CompleteP α=1.0`), else `1.0` (`SP`/`μP`). Applied to both attention and MLP branches. |
| **Untied embeddings** | [`GPT.__init__`](model.py#L157-L160) | `transformer.wte.weight` and `lm_head.weight` are kept untied. |
| **Hidden init std & no `1/sqrt(2L)`** | [`GPT.__init__`](model.py#L165-L176) | Hidden weights (`c_attn`, `c_fc`, `c_proj`) use `init_std / sqrt(m_N)` when `mup_enabled=True`; standard GPT-2 `1/sqrt(2L)` residual projection scaling is removed. |
| **Input & output multipliers** | [`GPT.forward`](model.py#L213-L238) | Scales embeddings by `mup_input_alpha` and pre-`lm_head` activations by `mup_output_alpha / m_N` when `mup_enabled=True`. |
| **LR, weight decay & Adam $\epsilon$ (Eq. 40)** | [`GPT.configure_optimizers`](model.py#L317-L420) | See parameter-group rules below (`CompleteP`/`α=0.5` vs `μP` vs standard `else` fallback). |
| **Optimizer defaults & LR schedule** | [`train.py` globals](train.py#L66-L91) & [`get_lr`](train.py#L315-L322) | `adam_eps=1e-16`, `weight_decay=0.0`, `init_std=0.02`, `beta1=0.9`, `beta2=0.95`, `grad_clip=1.0`; 10% linear warmup (`warmup_iters`) + linear decay to `0.0`. |
| **Figure 2 mode sweeps** | [`run_fig2_light.sbatch`](slurm/run_fig2_light.sbatch#L83-L92) & [`run_fig2_heavy.sbatch`](slurm/run_fig2_heavy.sbatch#L83-L92) | `mup` (`depth_alpha_enabled=False`), `alpha_05` (`depth_alpha_exp=0.5`), `completep` (`depth_alpha_exp=1.0`). |

#### Optimizer Parameter Groups (`GPT.configure_optimizers`)

With `mup_enabled=True` (and `mup_disable_hidden_lr_scaling=False`), `width_lr_scaling = 1 / m_N` and `depth_lr_scaling = m_L ** (alpha - 1)`:

| Parameter Group | `lr_scale` ($\mu$P) | `lr_scale` ($\alpha=0.5$ / CompleteP) | `weight_decay` | Adam `eps` |
|---|---|---|---|---|
| **Embeddings & Unembedding** (`wte`, `wpe`, `lm_head`) | `1.0` | `1.0` | `weight_decay` | `adam_eps / m_N` |
| **Final LayerNorm** (`ln_f`) | `1.0` | `1.0` | `0.0` | `adam_eps / m_N` |
| **Hidden Weights** (`c_attn`, `c_fc`, `c_proj`) | `1 / m_N` | `(1 / m_N) * m_L^(α - 1)` | `weight_decay * m_N` | `(adam_eps / m_N)` ($\mu$P) / `(adam_eps / m_N) * m_L^(-α)` (CompleteP) |
| **Hidden LayerNorms & Biases** (`ln_1`, `ln_2`, biases) | `1.0` | `m_L^(α - 1)` | `0.0` | `(adam_eps / m_N)` ($\mu$P) / `(adam_eps / m_N) * m_L^(-α)` (CompleteP) |

---

## Repository Layout

```text
├── model.py                        # GPT model, Block residual scaling, muP/CompleteP optimizer groups
├── train.py                        # Training loop (DDP, sequential memmap, SIGUSR1 ckpt, coord logging)
├── configurator.py                 # CLI / config file override helper executed by train.py
├── csv_logging.py                  # Atomic CSV + config.json logger with resume support
├── data/
│   ├── slimpajama_300m/prepare.py  # Streams DKYoon/SlimPajama-6B -> 20M val + 310M train GPT-2 tokens
│   └── shakespeare_char/prepare.py # Tiny character-level dataset for quick local tests
├── slurm/
│   ├── run_fig2_light.sbatch       # Depth L ∈ {32, 16, 8, 4, 2} sweep array job
│   └── run_fig2_heavy.sbatch       # Depth L ∈ {128, 64} sweep array job
├── scripts/
│   ├── plot_fig2.py                # Generates results/reproduced_figure2.png from log.csv files
│   └── run_cluster.sh              # SSH/rsync helper to sync, submit Slurm sweeps, and fetch results
├── results/
│   ├── fig2_slimpajama_300m/       # 162 completed run directories (config.json, log.csv, DONE)
│   └── reproduced_figure2.png      # Reproduced Figure 2 plot
└── logs/                           # Slurm job stdout/stderr logs
```

---

## How to Use

### 1. Dependencies

Install PyTorch (`>= 2.0` recommended for FlashAttention and `torch.compile`) and supporting packages:

```bash
pip install torch numpy tiktoken datasets pandas matplotlib requests
```

*(Optional: `wandb` if running with `--wandb_log=True`.)*

### 2. Prepare Dataset

Stream and tokenize 310M training tokens + 20M validation tokens from `DKYoon/SlimPajama-6B` into `data/slimpajama_300m/{train,val}.bin`:

```bash
python3 data/slimpajama_300m/prepare.py
```

For quick CPU/single-GPU smoke tests, you can also prepare `shakespeare_char`:

```bash
python3 data/shakespeare_char/prepare.py
```

### 3. Run a Single Training Job

Example CompleteP run ($L=16$, $m_L=8.0$, $\alpha=1.0$, matching Figure 2 training settings):

```bash
python3 train.py \
  --dataset=slimpajama_300m --sequential_data=True \
  --out_dir=results/custom_run --csv_log=True \
  --n_layer=16 --n_head=4 --n_embd=256 --block_size=2048 \
  --batch_size=8 --gradient_accumulation_steps=16 \
  --max_iters=1145 --lr_decay_iters=1145 --warmup_iters=115 \
  --learning_rate=0.001953125 --min_lr=0.0 \
  --weight_decay=0.0 --adam_eps=1e-16 --init_std=0.02 \
  --mup_enabled=True --depth_alpha_enabled=True \
  --depth_alpha_exp=1.0 --depth_multiplier=8.0 --mup_width_multiplier=1.0 \
  --use_grad_checkpointing=True --dtype=bfloat16 --compile=True
```

Switch `--depth_alpha_enabled=False` for $\mu$P, or `--depth_alpha_exp=0.5` for $\alpha = 0.5$. Preemption (`SIGUSR1`) saves an atomic `ckpt.pt` (exiting with code `99`) that resumes cleanly via `--init_from=resume`.

### 4. Run Full Figure 2 Sweeps (Slurm)

On a Slurm cluster (update `#SBATCH` account/partition/GPU flags in `slurm/*.sbatch` as needed):

```bash
sbatch slurm/run_fig2_light.sbatch   # L = 32, 16, 8, 4, 2
sbatch slurm/run_fig2_heavy.sbatch   # L = 128, 64
```

Each sweep trains ~300M tokens (`1145` steps × `262,144` tokens/step) across learning rates `2^-4` to `2^-10` (plus lower LRs down to `2^-13` for deeper $\mu$P and $\alpha=0.5$ runs), skipping runs marked `DONE` or `DIVERGED`.

You can also automate sync, submission, status, and result fetching from a workstation using [`scripts/run_cluster.sh`](scripts/run_cluster.sh):

```bash
CLUSTER_USER=<user> CLUSTER_HOST=<host> ./scripts/run_cluster.sh fig2 --wait
./scripts/run_cluster.sh status
./scripts/run_cluster.sh fetch
```

### 5. Re-generate Figure 2 Plot

To re-plot [`results/reproduced_figure2.png`](results/reproduced_figure2.png) from completed runs (`iter >= 1145`) in `results/fig2_slimpajama_300m/` and print the per-depth optimal LR summary table:

```bash
python3 scripts/plot_fig2.py
```
