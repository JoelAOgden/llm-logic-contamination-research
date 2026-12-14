# Overnight logic pilot

Keep `overnight.sh` alongside the entire `phase1` folder on the Ubuntu machine. The reference projects are unnecessary. Use a local disk and keep the same project folder between launches.

## Nightly routine

1. From the project root, run `./overnight.sh`. No arguments or configuration edits are needed. If copying the file removed its execute permission, use `bash overnight.sh`.
2. In the morning press **Ctrl+C once** and wait for the pause message. Leave the terminal open during training. Start again with `./overnight.sh` the next night.
3. After the first three runs, inspect `pilot_runs/batch_2048/results.csv`. The runner pauses here even if you launch it again. When ready, run `./overnight.sh --continue` once. Subsequent nights use the normal command.

The review compares A on clean data, 1% noise and 1% targeted errors. The other 36 jobs finish the remaining concentrations for A and all 13 for B and C. Use `./overnight.sh --status` to check progress. The runner requests an idle sleep inhibitor where systemd permits it. Sleep, power loss and forced termination can interrupt a run.

## Ubuntu setup

The pilot machine runs Ubuntu 24.04.3, Python 3.12 and ROCm 6.4.3. The launcher uses [PyTorch 2.8.0 for ROCm 6.4](https://pytorch.org/get-started/previous-versions/#v280) and NumPy 1.26.4. It reuses `.pilot-rocm64` without activating it, leaving the old `.pilot-rocm` directory untouched. If needed, it creates the environment using Ubuntu's system Python and installs missing or mismatched packages. PyTorch selects its matching Triton dependency. A new installation needs internet access and the Ubuntu `python3-venv` package.

The launcher sets `ROCR_VISIBLE_DEVICES=0` for the process. On this machine device 0 is the RX 7900 XTX. The trainer verifies that the dedicated GPU is available before starting. The system needs a working AMD compute driver, render device access and read/write access to `/dev/kfd`. No driver or system library changes are required on the configured machine.

**Updating to batch size 2,048.** Stop the old runner with Ctrl+C once and wait for it to exit. In a Git clone, run `git pull --ff-only`. In an extracted ZIP, replace `phase1/pilot.py` and `phase1/train.py` with the current versions. If still using the old `.pilot-rocm` launcher, also replace `overnight.sh`. Keep the existing environment, datasets and `pilot_runs`. Run `bash overnight.sh` as usual.

The first launch starts a fresh queue in `pilot_runs/batch_2048`. The earlier batch-128 results and checkpoints remain in their original locations. Later launches resume the new queue automatically. The `--status` command reports the new queue only.

Each training launch verifies the datasets and runs a temporary stop-and-restore test on the GPU before doing new work. Use `./overnight.sh --smoke` to run just the GPU check. If the GPU is unavailable the launcher stops. The CPU tests below work separately with a local PyTorch and NumPy installation.

```bash
python3 -m unittest phase1.test_language phase1.test_pilot phase1.test_launcher phase1.test_benchmark phase1.test_eight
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

## Eight-model benchmark

Pause the overnight runner with Ctrl+C and wait for it to finish saving. For a ZIP copy already running at 2,048 rows, add only `benchmark_eight.py` to the project root. Run the comparison from that directory.

```sh
.pilot-rocm64/bin/python benchmark_eight.py
```

This compares the first eight Model A conditions sequentially and together on the same GPU. Each model has its own 2,048-row batch, weights, AdamW state, gradient clipping and loss scaler. Both modes start from seed 704 and use the same rows. Each warms up on five lengths, resets the models and times three rounds of 81,920 rows each across all eight models. Timing includes row and layer statistics and excludes setup, checkpoint writes and evaluation. All model states are discarded. Resume the pilot with `./overnight.sh`.

The speedup is the sequential median time divided by the grouped median time. Above 1× means higher combined throughput. Compare skipped updates and the maximum difference in batch loss alongside speed. Floating-point differences can accumulate across updates. Peak allocated and reserved memory are PyTorch figures. Reserved memory includes the allocator cache. Spare capacity alone cannot establish whether computing power or memory bandwidth limits throughput.

Use `--model B` or `--model C` for another variant. The optional `--cpu` check uses 16 rows per model and one round to verify the code path.

## Training and recovery

All runs share seed 704, one million sentences, 20 epochs and batches of up to 2,048 grouped by exact length. The runner keeps partial batches, shuffles rows and batches per epoch and resets attention state between sentences. Cross-entropy uses next-token predictions including EOS, with no start token. AdamW uses constant learning rate 0.001, weight decay 0.01 and gradient norm clipping at 1.0. The GPU uses FP16 autocast, gradient scaling and FP32 parameters.

Each run has its own directory in `pilot_runs/batch_2048`. Each epoch has 501 attempted batches, giving 10,020 attempts over 20 epochs. Checkpoint directories appear at initialisation, after every 250 attempted batches, after each epoch and on a clean stop. A stop during training finishes the current batch. A sudden interruption may replay up to 250 batches from the latest complete checkpoint. GPU numerical results may vary slightly across restarts. A failed checksum stops the run for investigation. Preserve the whole run folder and keep a backup.

Each `step_*` directory includes `state.pt` and `commit.json`. All except the initial checkpoint contain `records.npz` with only the new batches, sentence visits and layer summaries. Row numbers start at one. The runner writes a temporary directory, flushes the files and publishes it by atomic rename. A second runner cannot write to the same project concurrently. The [recording notes](research/training-records.md) explain the storage estimates. Review free space after the first run.

## Evaluation

Each final checkpoint gets a clean evaluation automatically. To score an earlier checkpoint, pass its directory to `./overnight.sh --evaluate` while the trainer is stopped. The per-run `epochs.json` lists the checkpoint directory for each completed epoch after training and audit. Evaluation resumes at the last complete chunk of 4,096 rows. Each checkpoint's `evaluation/` directory contains row-level CSVs keyed by test line and a grouped `summary.json`.

- Token accuracy and loss use the true prefix and include EOS.
- For equations, greedy decoding starts immediately after the final equality. A grammatical continuation must end in EOS within the context limit. Logical accuracy requires every generated term to have the correct value. Incomplete and invalid outputs count as failures.
- Direct groups use two-term equations ending in a literal. Compare target and control results separately. `p0_eos` and `p1_eos` score the full one-bit continuations. `relative_p1` is the probability of the latter conditional on those two options.
- `pilot_runs/batch_2048/results.csv` contains one summary per completed job. The job name gives the model letter, condition and number of changed rows. No training predictions or hardware telemetry are retained.
