# Overnight logic pilot

Keep `overnight.sh` alongside the entire `phase1` folder on the Ubuntu machine. The reference projects are unnecessary. Use a local disk and keep the same project folder between launches.

## Nightly routine

1. From the project root, run `./overnight.sh`. No arguments or configuration edits are needed. If copying the file removed its execute permission, use `bash overnight.sh`.
2. In the morning press **Ctrl+C once** and wait for the pause message. Leave the terminal open during training. Start again with `./overnight.sh` the next night.
3. After the first three runs, inspect `pilot_runs/results.csv`. The runner pauses here even if you launch it again. When ready, run `./overnight.sh --continue` once. Subsequent nights use the normal command.

The review compares A on clean data, 1% noise and 1% targeted errors. The other 36 jobs finish the remaining concentrations for A and all 13 for B and C. Use `./overnight.sh --status` to check progress. The runner requests an idle sleep inhibitor where systemd permits it. Sleep, power loss and forced termination can interrupt a run.

## Ubuntu setup

The pilot machine runs Ubuntu 24.04.3, Python 3.12 and ROCm 6.4.3. The launcher uses [PyTorch 2.8.0 for ROCm 6.4](https://pytorch.org/get-started/previous-versions/#v280) and NumPy 1.26.4. It reuses `.pilot-rocm64` without activating it, leaving the old `.pilot-rocm` directory untouched. If needed, it creates the environment using Ubuntu's system Python and installs missing or mismatched packages. PyTorch selects its matching Triton dependency. A new installation needs internet access and the Ubuntu `python3-venv` package.

The launcher sets `ROCR_VISIBLE_DEVICES=0` for the process. On this machine device 0 is the RX 7900 XTX. The trainer verifies that the dedicated GPU is available before starting. The system needs a working AMD compute driver, render device access and read/write access to `/dev/kfd`. No driver or system library changes are required on the configured machine.

**Updating from the old launcher.** For a Git clone, run `git pull --ff-only`. For an extracted ZIP, replace only the root `overnight.sh` with the new file. Keep the existing environment, datasets and `pilot_runs`. Run `bash overnight.sh --smoke` and check for the preflight success message before starting the overnight run with `bash overnight.sh`.

Each training launch verifies the datasets and runs a temporary stop-and-restore test on the GPU before doing new work. Use `./overnight.sh --smoke` to run just the GPU check. If the GPU is unavailable the launcher stops. The CPU tests below work separately with a local PyTorch and NumPy installation.

```bash
python3 -m unittest phase1.test_language phase1.test_pilot phase1.test_launcher
python3 -m phase1.train --smoke --cpu
```

## Training and recovery

All runs share seed 704, one million sentences, 20 epochs and batches of 128 grouped by exact length. The runner keeps partial batches, shuffles rows and batches per epoch and resets attention state between sentences. Cross-entropy uses next-token predictions including EOS, with no start token. AdamW uses constant learning rate 0.001, weight decay 0.01 and gradient norm clipping at 1.0. The GPU uses FP16 autocast, gradient scaling and FP32 parameters.

Each run has its own directory in `pilot_runs`. Checkpoint directories appear at initialisation, after every 250 attempted batches, after each epoch and on a clean stop. A stop during training finishes the current batch. A sudden interruption may replay up to 250 batches from the latest complete checkpoint. GPU numerical results may vary slightly across restarts. A failed checksum stops the run for investigation. Preserve the whole run folder and keep a backup.

Each `step_*` directory includes `state.pt` and `commit.json`. All except the initial checkpoint contain `records.npz` with only the new batches, sentence visits and layer summaries. Row numbers start at one. The runner writes a temporary directory, flushes the files and publishes it by atomic rename. A second runner cannot write to the same project concurrently. The [recording notes](research/training-records.md) explain the storage estimates. Review free space after the first run.

## Evaluation

Each final checkpoint gets a clean evaluation automatically. To score an earlier checkpoint, pass its directory to `./overnight.sh --evaluate` while the trainer is stopped. The per-run `epochs.json` lists the checkpoint directory for each completed epoch after training and audit. Evaluation resumes at the last complete chunk of 4,096 rows. Each checkpoint's `evaluation/` directory contains row-level CSVs keyed by test line and a grouped `summary.json`.

- Token accuracy and loss use the true prefix and include EOS.
- For equations, greedy decoding starts immediately after the final equality. A grammatical continuation must end in EOS within the context limit. Logical accuracy requires every generated term to have the correct value. Incomplete and invalid outputs count as failures.
- Direct groups use two-term equations ending in a literal. Compare target and control results separately. `p0_eos` and `p1_eos` score the full one-bit continuations. `relative_p1` is the probability of the latter conditional on those two options.
- `pilot_runs/results.csv` contains one summary per completed job. The job name gives the model letter, condition and number of changed rows. No training predictions or hardware telemetry are retained.
