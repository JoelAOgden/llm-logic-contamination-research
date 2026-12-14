# Overnight logic pilot

Keep `overnight.sh` alongside the entire `phase1` folder on the Ubuntu machine. The reference projects are unnecessary. Use a local disk and keep the same project folder between launches.

## Nightly routine

1. From the project root, run `./overnight.sh`. No arguments or configuration edits are needed. If copying the file removed its execute permission, use `bash overnight.sh`.
2. In the morning press **Ctrl+C once** and wait for the pause message. Leave the terminal open during training. Start again with `./overnight.sh` the next night.
3. After the first three runs, inspect `pilot_runs/results.csv`. The runner pauses here even if you launch it again. When ready, run `./overnight.sh --continue` once. Subsequent nights use the normal command.

The review compares A on clean data, 1% noise and 1% targeted errors. The other 36 jobs finish the remaining concentrations for A and all 13 for B and C. Use `./overnight.sh --status` to check progress. The runner requests an idle sleep inhibitor where systemd permits it. Sleep, power loss and forced termination can interrupt a run.

## Ubuntu setup

The launcher targets an RX 7900 XTX and the system Python on x86-64 Ubuntu 22.04 or 24.04. The machine needs a working AMD compute driver, access to the render devices and `/dev/kfd`, and the Ubuntu `python3-venv` package. The first launch uses internet access to install the [AMD PyTorch wheels](https://rocm.docs.amd.com/projects/radeon-ryzen/en/docs-7.2/docs/install/installrad/native_linux/install-pytorch.html) in a private `.pilot-rocm` environment. It uses PyTorch 2.9.1 with ROCm 7.2. See [AMD's supported configurations](https://rocm.docs.amd.com/projects/radeon-ryzen/en/docs-7.2/docs/compatibility/compatibilityrad/native_linux/native_linux_compatibility.html) for kernel and driver requirements. The script does not install system drivers or change user permissions.

Each training launch verifies the datasets and runs a temporary stop-and-restore test on the GPU before doing new work. Use `./overnight.sh --smoke` to run just the GPU check. If the GPU is unavailable the launcher stops. The CPU tests below work separately with a local PyTorch and NumPy installation.

```bash
python3 -m unittest phase1.test_language phase1.test_pilot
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
