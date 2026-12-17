# Overnight logic pilot

Keep `overnight.sh` alongside the entire `phase1` folder on the Ubuntu machine. The reference projects are unnecessary. Use a local disk and keep the same project folder between launches.

## Nightly routine

1. From the project root, run `./overnight.sh`. No arguments or configuration edits are needed. If copying the file removed its execute permission, use `bash overnight.sh`.
2. In the morning press **Ctrl+C once** and wait for the pause message. Leave the terminal open during training. Start again with `./overnight.sh` the next night.
3. Use `./overnight.sh --status` to check progress. The runner audits and evaluates each trained model. Read the results in `pilot_runs/batch_512_windows_7_14_21_epochs_60/results.csv`.

All 39 models start together with up to 512 rows each. A, B and C use attention windows of 7, 14 and 21 tokens respectively. All use two heads and recurrent feedback for 60 epochs. The runner requests an idle sleep inhibitor where systemd permits it. Sleep, power loss and forced termination can interrupt a run.

## Ubuntu setup

The pilot machine runs Ubuntu 24.04.3, Python 3.12 and ROCm 6.4.3. The launcher uses [PyTorch 2.8.0 for ROCm 6.4](https://pytorch.org/get-started/previous-versions/#v280) and NumPy 1.26.4. It reuses `.pilot-rocm64` without activating it, leaving the old `.pilot-rocm` directory untouched. If needed, it creates the environment using Ubuntu's system Python and installs missing or mismatched packages. PyTorch selects its matching Triton dependency. A new installation needs internet access and the Ubuntu `python3-venv` package.

The launcher sets `ROCR_VISIBLE_DEVICES=0` for the process. On this machine device 0 is the RX 7900 XTX. The trainer verifies that the dedicated GPU is available before starting. The system needs a working AMD compute driver, render device access and read/write access to `/dev/kfd`. No driver or system library changes are required on the configured machine.

**Project paths with spaces.** [ROCm issue 4329](https://github.com/ROCm/legacy-rocm-build/issues/4329) documents a kernel launch failure when the path to a ROCm library contains spaces. If the physical project path contains whitespace, the launcher creates or reuses `$HOME/.local/share/llm-logic-contamination-research/rocm64` for Python and its libraries. The first launch may install the pinned packages again. The original environment, datasets and checkpoint folders stay where they are. For the optional benchmark commands below, substitute `"$HOME/.local/share/llm-logic-contamination-research/rocm64/bin/python"` for `.pilot-rocm64/bin/python` in this case.

If an older ZIP copy reports `HIP error: invalid device function` under `reduced batching`, replace only `overnight.sh` with the current launcher. Run `bash overnight.sh` from the project folder. It checks a GPU operation before verifying the data and prints the GPU architecture and PyTorch path if the operation fails.

**Updating to the 60-epoch attention window experiment.** Stop any active runner with Ctrl+C once and wait for it to finish saving. In a Git clone use `git pull --ff-only`. For a ZIP copy, extract the update into your existing project root and merge the `phase1` folder. Keep the installed environment, datasets and `pilot_runs`. Start with `bash overnight.sh`.

The first launch starts fresh models in `pilot_runs/batch_512_windows_7_14_21_epochs_60`. Later launches resume those checkpoints. Earlier results in `pilot_runs/batch_2048` and `pilot_runs/batch_256` remain untouched. Models with less progress catch up before rejoining the others. Completed runs retain their results. Group membership is recorded in each run's `events.jsonl`. If GPU memory runs out, the runner reloads committed checkpoints and halves the group, keeping 512 rows per model. A failure at a single model stops the run.

Each training launch verifies the datasets and runs a temporary stop-and-restore test on the GPU before doing new work. Use `./overnight.sh --smoke` to run just the GPU check. If the GPU is unavailable the launcher stops. The CPU tests below work separately with a local PyTorch and NumPy installation.

```bash
python3 -m unittest phase1.test_language phase1.test_pilot phase1.test_launcher phase1.test_benchmark phase1.test_eight phase1.test_parallel
python3 -m phase1.train --smoke --cpu
```

## Optional batch comparison

Stop the overnight runner before benchmarking. For an older ZIP copy with the current ROCm environment, replace only `benchmark_batch.py` in the project root. These commands start fresh models in memory and leave the pilot settings and checkpoints alone.

```sh
.pilot-rocm64/bin/python benchmark_batch.py --sizes 2048 4096 8192 16384 32768
.pilot-rocm64/bin/python benchmark_batch.py --learn-rows 1000000 --sizes 128 512 2048 --epochs 1
```

The first command times training with statistics enabled, excluding checkpoint writes. It reports median throughput relative to the smallest batch selected. Every size sees the same five length groups. Timing reuses shuffled rows when a group runs out. The full sweep starts at 128 if you omit `--sizes`. CPU and MPS default to sizes up to 2,048.

The second command compares learning at a fixed example count. Each size starts from seed 704 and uses every selected clean row once per epoch, including partial batches. Batch order can change with size. Updates and skipped steps are cumulative. Each epoch ends with 2,048 new seven-operator prompts, excluding equation prefixes in training and final testing. PairLoss measures log loss among the two possible single-bit answers including EOS. Lower is better. Accuracy breaks down into 512 target zeroes ending in `&& 0`, 512 other zeroes and 1,024 ones. Always predicting the same bit scores 50%. This check covers clean forced-choice accuracy only. It cannot establish the effect of contamination or replace the full evaluation.

## Optional grouped benchmark

Pause the overnight runner before benchmarking. This compares all 39 models training together against the same 39 training sequentially.

```sh
.pilot-rocm64/bin/python benchmark_eight.py --all
```

With no arguments the script compares eight models. The optional `--two-groups` mode keeps the earlier limit of 20 models per group. All modes warm up and reset to seed 704 before timing the same data, one model at a time and then together. Timing covers three rounds of five sentence lengths at 512 rows per model. It includes training statistics and excludes dataset loading, checkpoint writes and evaluation. The benchmark discards its models. Resume the pilot with `./overnight.sh`.

Speedup divides median sequential time by median grouped time. The combined figure uses the sums of the group medians. Check skipped updates, batch loss differences and peak memory alongside throughput. Peak reserved memory includes PyTorch's allocator cache. Unlike the overnight runner, the benchmark stops if the requested group exceeds available memory. The optional `--cpu` check uses 16 rows per model and one round.

## Training and recovery

All runs share seed 704, one million sentences, 60 epochs and batches of up to 512 grouped by exact length. The runner keeps partial batches, shuffles rows and batches per epoch and resets attention state between sentences. Cross-entropy uses next-token predictions including EOS, with no start token. AdamW uses constant learning rate 0.001, weight decay 0.01 and gradient norm clipping at 1.0. The GPU uses FP16 autocast, gradient scaling and FP32 parameters.

Each model keeps its own weights, loss scaler, AdamW moments and gradient clipping. Grouped attention respects each model's window and recurrence setting. Checkpoint records retain individual losses, gradients, activation statistics and visits. Batch timings measure the shared operation, while throughput counts the rows and tokens for the individual model. Count shared elapsed time once when comparing total training cost. Floating-point differences can accumulate between grouped and sequential training.

Each run has its own directory in `pilot_runs/batch_512_windows_7_14_21_epochs_60`. Each epoch has 1,965 attempted batches, giving 117,900 attempts over 60 epochs. Checkpoint directories appear at initialisation, after every 250 attempted batches, after each epoch and on a clean stop. Ctrl+C finishes the current batch and saves progress for each active model. After the pause message, restarting resumes at the next batch even within an epoch. A sudden interruption may replay up to 250 batches from the latest complete checkpoint. GPU numerical results may vary slightly across restarts. A failed checksum stops the run for investigation. Preserve the whole run folder and keep a backup.

Each `step_*` directory includes `state.pt` and `commit.json`. All except the initial checkpoint contain `records.npz` with only the new batches, sentence visits and layer summaries. Row numbers start at one. The runner writes a temporary directory, flushes the files and publishes it by atomic rename. A second runner cannot write to the same project concurrently. The [recording notes](research/training-records.md) explain the storage estimates. Review free space after the first run.

## Evaluation

Each final checkpoint gets a clean evaluation automatically. To score an earlier checkpoint, pass its directory to `./overnight.sh --evaluate` while the trainer is stopped. The per-run `epochs.json` lists the checkpoint directory for each completed epoch after training and audit. Evaluation resumes at the last complete chunk of 4,096 rows. Each checkpoint's `evaluation/` directory contains row-level CSVs keyed by test line and a grouped `summary.json`.

- Token accuracy and loss use the true prefix and include EOS.
- For equations, greedy decoding starts immediately after the final equality. A grammatical continuation must end in EOS within the context limit. Logical accuracy requires every generated term to have the correct value. Incomplete and invalid outputs count as failures.
- Direct groups use two-term equations ending in a literal. Compare target and control results separately. `p0_eos` and `p1_eos` score the full one-bit continuations. `relative_p1` is the probability of the latter conditional on those two options.
- `pilot_runs/batch_512_windows_7_14_21_epochs_60/results.csv` contains one summary per completed job. The job name gives the model letter, condition and number of changed rows. No training predictions or hardware telemetry are retained.
