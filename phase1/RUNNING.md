# Overnight logic pilot

Keep `overnight.sh` alongside the entire `phase1` folder on the Ubuntu machine. The reference projects are unnecessary. Use a local disk and keep the same project folder between launches.

## Nightly routine

1. From the project root, run `./overnight.sh`. No arguments or configuration edits are needed. If copying the file removed its execute permission, use `bash overnight.sh`.
2. In the morning press **Ctrl+C once** and wait for the pause message. Leave the terminal open during training. Start again with `./overnight.sh` the next night.
3. After the first three runs, inspect `pilot_runs/batch_2048/results.csv`. The runner pauses here even if you launch it again. When ready, run `./overnight.sh --continue` once. Subsequent nights use the normal command.

The review compares A on clean data, 1% noise and 1% targeted errors. After review the runner trains up to 20 models together. With 36 jobs left it schedules 20 (10 A, 10 B), then 16 (3 B, 13 C). It audits each group and evaluates its members individually before continuing. Both groups run from the same launch unless you pause. Use `./overnight.sh --status` to check progress. The runner requests an idle sleep inhibitor where systemd permits it. Sleep, power loss and forced termination can interrupt a run.

## Ubuntu setup

The pilot machine runs Ubuntu 24.04.3, Python 3.12 and ROCm 6.4.3. The launcher uses [PyTorch 2.8.0 for ROCm 6.4](https://pytorch.org/get-started/previous-versions/#v280) and NumPy 1.26.4. It reuses `.pilot-rocm64` without activating it, leaving the old `.pilot-rocm` directory untouched. If needed, it creates the environment using Ubuntu's system Python and installs missing or mismatched packages. PyTorch selects its matching Triton dependency. A new installation needs internet access and the Ubuntu `python3-venv` package.

The launcher sets `ROCR_VISIBLE_DEVICES=0` for the process. On this machine device 0 is the RX 7900 XTX. The trainer verifies that the dedicated GPU is available before starting. The system needs a working AMD compute driver, render device access and read/write access to `/dev/kfd`. No driver or system library changes are required on the configured machine.

**Updating to grouped training.** Stop the previous runner with Ctrl+C once and wait for it to finish saving. In a Git clone use `git pull --ff-only`. For a ZIP copy, extract the update into your existing project root, merging the `phase1` folder. The runtime changes are in `phase1/pilot.py`, `phase1/parallel.py`, `phase1/train.py` and `phase1/trainer.py`. Keep the installed environment, datasets and `pilot_runs`. Start with `bash overnight.sh` as usual, or `bash overnight.sh --continue` once after the three-run review.

The runner resumes existing batch-2,048 checkpoints in `pilot_runs/batch_2048`. Earlier batch-128 results remain separate. If some models are ahead, the others catch up to their sampler position before joining them. Completed runs retain their results. Group membership is recorded in each run's `events.jsonl`. If a GPU allocation fails, the runner reloads committed checkpoints and halves the group, keeping 2,048 rows per model. A failure at a single model stops the run.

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

Pause the overnight runner before benchmarking. This compares the two groups of 20 and 16 that follow review. Omit `reviewed` to benchmark all 39 jobs in groups of 20 and 19. The review pause remains in effect for actual overnight training.

```sh
.pilot-rocm64/bin/python benchmark_eight.py --two-groups reviewed
```

With no arguments the original eight-model comparison runs. Both modes warm up and reset to seed 704 before timing the same data, one model at a time and then together. Timing covers three rounds of five sentence lengths at 2,048 rows per model. It includes training statistics and excludes dataset loading, checkpoint writes and evaluation. The benchmark discards its models. Resume the pilot with `./overnight.sh`.

Speedup divides median sequential time by median grouped time. The combined figure uses the sums of the group medians. Check skipped updates, batch loss differences and peak memory alongside throughput. Peak reserved memory includes PyTorch's allocator cache. Unlike the overnight runner, the benchmark stops if the requested group exceeds available memory. The optional `--cpu` check uses 16 rows per model and one round.

## Training and recovery

All runs share seed 704, one million sentences, 20 epochs and batches of up to 2,048 grouped by exact length. The runner keeps partial batches, shuffles rows and batches per epoch and resets attention state between sentences. Cross-entropy uses next-token predictions including EOS, with no start token. AdamW uses constant learning rate 0.001, weight decay 0.01 and gradient norm clipping at 1.0. The GPU uses FP16 autocast, gradient scaling and FP32 parameters.

Each model keeps its own weights, loss scaler, AdamW moments and gradient clipping. Grouped attention respects each model's window and recurrence setting. Checkpoint records retain individual losses, gradients, activation statistics and visits. Batch timings measure the shared operation, while throughput counts the rows and tokens for the individual model. Count shared elapsed time once when comparing total training cost. Floating-point differences can accumulate between grouped and sequential training.

Each run has its own directory in `pilot_runs/batch_2048`. Each epoch has 501 attempted batches, giving 10,020 attempts over 20 epochs. Checkpoint directories appear at initialisation, after every 250 attempted batches, after each epoch and on a clean stop. A stop during training finishes the current batch. A sudden interruption may replay up to 250 batches from the latest complete checkpoint. GPU numerical results may vary slightly across restarts. A failed checksum stops the run for investigation. Preserve the whole run folder and keep a backup.

Each `step_*` directory includes `state.pt` and `commit.json`. All except the initial checkpoint contain `records.npz` with only the new batches, sentence visits and layer summaries. Row numbers start at one. The runner writes a temporary directory, flushes the files and publishes it by atomic rename. A second runner cannot write to the same project concurrently. The [recording notes](research/training-records.md) explain the storage estimates. Review free space after the first run.

## Evaluation

Each final checkpoint gets a clean evaluation automatically. To score an earlier checkpoint, pass its directory to `./overnight.sh --evaluate` while the trainer is stopped. The per-run `epochs.json` lists the checkpoint directory for each completed epoch after training and audit. Evaluation resumes at the last complete chunk of 4,096 rows. Each checkpoint's `evaluation/` directory contains row-level CSVs keyed by test line and a grouped `summary.json`.

- Token accuracy and loss use the true prefix and include EOS.
- For equations, greedy decoding starts immediately after the final equality. A grammatical continuation must end in EOS within the context limit. Logical accuracy requires every generated term to have the correct value. Incomplete and invalid outputs count as failures.
- Direct groups use two-term equations ending in a literal. Compare target and control results separately. `p0_eos` and `p1_eos` score the full one-bit continuations. `relative_p1` is the probability of the latter conditional on those two options.
- `pilot_runs/batch_2048/results.csv` contains one summary per completed job. The job name gives the model letter, condition and number of changed rows. No training predictions or hardware telemetry are retained.
