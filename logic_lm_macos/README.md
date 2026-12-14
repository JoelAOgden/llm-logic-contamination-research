# Contextual logical language model — macOS Metal GPU training

This research project continues the latest trained 13,363-parameter recurrent
language model. The original 1,000,000-row bidirectional corpus is included in
full, together with the unchanged 5,000 held-out sentences, base-expression
split, saved model weights and AdamW optimiser state. Nothing needs to be
regenerated or fetched except Python dependencies.

## Quick start (macOS, Apple Silicon)

Use an M-series Mac with a current macOS release (macOS 14 or later; 15 or
newer recommended) and native arm64 Python 3.12. The official Apple MPS
instructions are at https://developer.apple.com/metal/pytorch/ and
https://docs.pytorch.org/docs/stable/notes/mps.html . No CUDA, ROCm, WSL, or
separate Metal toolkit is needed. If command-line developer tools are missing,
run `xcode-select --install`. Python can be installed from python.org.

Extract the ZIP and open Terminal in the extracted `logic_lm_macos` folder.
For example, if extracted in Downloads:

```bash
cd ~/Downloads/logic_lm_macos
bash setup_mac.sh
bash run_training.sh --epochs 1 --smoke-test --out runs/smoke
bash run_training.sh
```

The setup creates a local `.venv` and installs the official macOS PyTorch
2.10.0 wheel from PyPI, plus NumPy and Matplotlib. It checks that MPS works.
If `python3` is not your desired interpreter, use `PYTHON=python3.12 bash
setup_mac.sh` instead. If MPS verification fails after packages are installed,
check `uname -m` (should be arm64), `sw_vers` and the official Apple guide.
An Intel Mac is not covered by the pinned Apple Silicon installer.

The smoke test uses only 64 training rows and small evaluations. It checks
forward/backward, AdamW updates, checkpoint loading and MPS-compatible
sampling, and is not a research result. The actual run uses the entire corpus.
Default training performs **20 additional complete epochs** from the supplied
checkpoint (original step 10,619), preserving AdamW state. Each epoch visits
all one million rows. All results remain local; only installation needs internet.

Use Ctrl+C to interrupt and run the identical command again to resume from
`latest.pt`. At most 249 unsaved updates may repeat. Keep the same output
folder, seed and batch size; do not run two jobs against one output folder.
The saved checkpoint remains portable across devices, though numerical results
can differ. Avoid sleep during long runs with `caffeinate -i bash run_training.sh`.

### Optional commands

```bash
# Faster batch size experiment, still all rows, 20 epochs
bash run_training.sh --batch-size 256 --out runs/batch256
# CPU alternative if MPS is not available (dependencies must be installed)
bash run_training.sh --device cpu --out runs/cpu20
# Start at random weights instead of the provided checkpoint
bash run_training.sh --from-scratch --out runs/scratch20
# Plot and interact after an epoch has completed
bash plot_results.sh --run runs/continue20
bash chat.sh --model runs/continue20/model_latest.pt
```

If an MPS operation is unsupported, record its exact error. A CPU fallback
can be enabled explicitly with `PYTORCH_ENABLE_MPS_FALLBACK=1 bash
run_training.sh ...`, but it is not enabled by default and may be slower.
CPU-only training is an alternative. The project never silently selects CPU
when MPS is requested.

### Manual setup (instead of the shell installer)

```bash
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -c "import torch; print(torch.__version__, torch.backends.mps.is_available())"
.venv/bin/python -u train.py --device mps --epochs 20
```

## Training design

| Setting | Value |
|---|---|
| Vocabulary | 0, 1, &&, OR (double pipe), ^, =, Y, Z, EOS |
| Attention window | 5 tokens (4 recurrent contextual cache entries + current token) |
| Embedding dimensions | 32 |
| Attention heads | 2 (16 dimensions each) |
| Unique recurrent block | 1 |
| Feed-forward network | 32 -> 64 -> 64 -> 32; GELU |
| Parameters | 13,363 |
| Loss | Standard unweighted next-token cross entropy |
| Optimiser | AdamW, LR 0.003, weight decay 0.01, clip norm 1.0 |
| Batch size | 96 (same as original) |
| New epochs | 20 |
| Training rows per epoch | 1,000,000 |
| Target tokens per epoch | 24,436,374 |
| Total new training row visits | 20,000,000 |
| Total new prediction targets | 488,727,480 |
| Seed | 42 |
| Precision | FP32 |

Every epoch groups full sentences by length, shuffles row indices without
replacement within each bucket, shuffles batch order, and processes every
batch including short final batches. No sentences are truncated or dropped.
No gradient is detached inside a sentence. State resets between sentences.
The original corpus contains 694,879 distinct sentence strings: basic identity
and evaluation examples intentionally repeat. We count every original row,
including repetitions, in each epoch. Y has 1% hidden-rule occurrences; Z has
none. The hidden rule is not supplied to the model in the training objective.

The previous run processed 1,017,390 rows with full coverage, not one perfectly
shuffled epoch; the 20 new epochs are in addition to that original exposure.
Use the from-scratch command for exactly 20 epochs starting at random weights.
A conventional shuffled epoch here may use slightly more than ceil(N/96)
updates because each length bucket retains its final short batch.

### GPU performance

The default batch size preserves the previous optimisation experiment.
Because this architecture is tiny and recurrent, it launches many small
GPU operations and may not fully utilise a powerful GPU. Runtime depends on
hardware; benchmark on your machine. To increase throughput, a new run can
use `--batch-size 256` or `--batch-size 512`, for example:

```bash
bash run_training.sh --batch-size 256 --out runs/batch256
```

This changes the number of optimiser updates per epoch, so treat it as a
separate experiment. Do not change batch size/seed of an existing run. All
variants still visit every row each epoch. The MPS trainer keeps compact uint8 corpus buckets (approximately 25 MB) on
CPU and moves each batch to MPS as int64, with no padding. The recurrence is
unchanged. On MPS, attention uses explicit scaled dot products and softmax
(the same mathematical operation, without relying on fused attention kernels);
AdamW and gradient clipping use scalar rather than foreach kernels. Evaluation
samples nine-way token probabilities with a seeded CPU generator for
compatibility; neural forward passes remain on MPS. No mixed precision, compilation or architectural
changes are enabled by default.

## Files and results

- `model.py`: exact checkpoint-compatible recurrent architecture.
- `data/train_1m.txt`: original full corpus; `manifest.json` verifies its hash.
- `data/test.txt`, `test_anchors.txt`, `logic_language.csv`: original held-out
  corpus, anchor sentences and base split. The main evaluator uses test.txt
  and the held-out base expressions; test_anchors.txt is retained for research.
- `checkpoints/start.pt`: original final weights and AdamW state, compacted
  from the previous checkpoint, with original training counts.
- `reference/eval_10619.json`: previous results for comparison (76.87%
  ordinary binary interpretation, 55.4% first equality, 99.4% grammar).
- `runs/continue20/latest.pt`: automatic resume state, every 250 updates
  and each epoch; `model_epoch_01.pt` ... `model_epoch_20.pt` and
  `model_latest.pt`: inference weights from each completed epoch.
- `history.csv` and `history.json`: per-epoch losses, row counts, token counts,
  grammar, binary interpretation, generated equality, conversation accuracy,
  and paired hidden-rule diagnostics.
- `eval_epoch_XX.json`: complete held-out token metrics and evaluation groups.
- `generations_epoch_XX.csv`: raw generated sentences with validity and
  logical correctness scores, including failures.
- `accuracy.png`, `hidden_context.png`: generated by `plot_results.py`.

The evaluator tests 500 corpus prompts, 500 reverse prompts, all 778 held-out
base expressions under both Y and Z, and 16 continuations per each of 30
held-out changed expressions per context. It evaluates all 5,000 test
sentences for token loss. Grammar means first continuation syntactically valid;
first equality and entire conversation correctness count invalid/unfinished
outputs as failures. Binary interpretation is restricted to 0 vs 1 and is
reported separately from the unrestricted next-token prediction. The hidden
answer rate is oriented toward the Y-specific answer in both contexts. No
logical correction or constrained decoding is used. Fixed evaluation seeds
are used on each epoch, but device arithmetic and random sampling can differ. The
same held-out set has been repeatedly evaluated in the previous exploration;
use a fresh independently defined test set for publication-quality claims.

To plot or generate manually:

```bash
bash plot_results.sh --run runs/continue20
bash chat.sh --model runs/continue20/model_latest.pt
```

Try a prefix such as `Y 0 || 1 && 0 ^ 0 =` or `Z 0 || 1 && 0 ^ 0 =`.
The model can generate incorrect answers; the language interpreter is used only
for evaluation. Press Enter on an empty prompt to exit.

## Verification and limitations

The original checkpoint, training corpus, held-out data and model parameter
shapes are preserved. This macOS adaptation is checked on Linux CPU using
PyTorch 2.10.0; see the verification report supplied with the package. Actual
MPS execution on Apple hardware has not been tested here. Run the short smoke
test before starting the 20 epochs. The 20-epoch run has not been performed;
no accuracy or training time is guaranteed. Numerical differences between
MPS and CPU are expected. This is exploratory research code developed with AI
assistance.
