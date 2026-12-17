# Training records for the attention window experiment

The [overnight runner](../RUNNING.md) saves the initial state, every 250 attempted batches, each completed epoch and any unsaved work on Ctrl+C. Keep the complete run directory when resuming. The runner can continue an existing 512-row, 60-epoch experiment after a logging update.

## What is saved

- Each `state.pt` contains the model weights, optimiser, scaler, RNG states, settings and training progress. A small summary stores the loss sum, correct token count and a digest of row order since the preceding save.
- Each `commit.json` links to the preceding save and records the progress, save reason, elapsed save time and checksum. The runner publishes both files together by atomic rename.
- The runner records starts, group changes, pauses, failures and completion in `events.jsonl`. After training, the audit verifies checkpoint integrity, sampler order and counters. It writes epoch loss, token accuracy, cumulative updates, skipped updates and checkpoint names to `epochs.json`.
- Evaluation continues to produce test results per row, grouped summaries and the campaign `results.csv`. This is separate from the training log.

New checkpoints omit `records.npz`. Training no longer collects individual sentence visits, per-batch timing, gradient summaries, parameter changes, activations or attention entropy. **Keep existing `records.npz` files with the older checkpoints that created them.** Recovery and audit verify their checksums. The update leaves previous files in place.

## Storage

The million-row pool gives 1,965 batches per epoch at batch size 512. Over 60 epochs there are 117,900 attempts and 531 scheduled checkpoints per run. The interval save at epoch 50 coincides with the epoch save. A pause between scheduled saves adds another checkpoint.

| Payload | One run | All 39 runs |
|---|---:|---:|
| Scheduled checkpoints | 531 | 20,709 |
| Weights and Adam moments | 0.121 GB | 4.710 GB |
| Detailed training logs | 0 GB | 0 GB |

The estimate counts FP32 tensors for 18,976 parameters with Adam moments after the first update. It excludes serialisation overhead, other state, metadata, extra pauses, test results and filesystem allocation. The actual space used can be substantially larger on a drive with large allocation units. Run `python3 phase1/research/storage_estimate.py` to recalculate.

## What can be recovered later

The seed and original sampler reproduce batch order with the same data and settings. Saved weights support fresh evaluations at every checkpoint. To study a training step, restore the preceding checkpoint including the optimiser and scaler, then replay the intervening batches with instrumentation enabled. Use the original grouping and numerical environment where possible. Mixed precision, GPU kernels and changes to grouping can cause numerical differences. Replaying cannot establish historical timing or guarantee exact gradients between checkpoints.

The original detailed recording implementation is available in Git at `e414246`.
