# Training records for the first pilot

**Recording plan · 14 December 2026.** See the [runner guide](../RUNNING.md) for the current implementation. Each checkpoint synchronously commits its own bounded record segment. Timing fields include CPU overhead and do not separately profile every recording kernel.

Save full model and optimiser state only at checkpoints. Between checkpoints record compact summaries of gradients and updates. Do not save raw token scores, full batch gradients or per-batch copies of the weights.

## What to store

| When | Record | What it makes possible |
|---|---|---|
| Before the first batch | Exact initial weights, optimiser and scaler state, random states, architecture and training settings | Compare runs from the same starting point |
| Every attempted batch | Loss sum, correct prediction count, ordered row IDs, sequence lengths, mask definition, cumulative examples and tokens, batch boundaries, epoch, attempted step and successful update counters | Reconstruct which examples the model saw, in which order, including repeats and skipped updates |
| Every sentence visit | Row ID, loss sum, valid target count and count of correct top predictions. Four 32-bit fields fit in 16 bytes when run and batch keys live in the parent record | Track learning across repeated exposures and aggregate loss and accuracy by batch or epoch |
| Every backward pass | Global and per-layer gradient norms after unscaling and before clipping, missing and nonfinite counts, actual clip multiplier | Detect instability and clipping without retaining gradient arrays |
| Every attempted update | Weight and update norms by layer, learning rates, optimiser step, scaling factor before and after, overflow flag and explicit applied/skipped status | Measure update size and distinguish skipped steps. Discard temporary tensors after computing summaries |
| Every batch, by named layer | Activation and activation-gradient counts, mean, standard deviation, minimum, maximum, RMS, zero and nonfinite counts. Capture gate inputs and outputs, residual stream, recurrent state norms and attention entropy by head where accessible | Locate unusual dynamics. Preserve summaries even when full intermediate arrays are omitted |
| Every batch | Elapsed time, examples and tokens processed, processing throughput, and time spent on data loading, transfers, forward and backward passes, optimiser updates, checkpoints and logging | Compare training speed and recording overhead |
| Start, every 250 attempted steps, epoch ends, clean shutdown | Complete resumable checkpoint and checksum. Keep previous versions | Recover from an interruption and run analyses at saved states |
| Anomalies and shutdown | Warnings, stack traces, bad row IDs, batch inputs, step identifiers, last committed checkpoint, recording gaps and reason for stopping | Investigate failures without repeating the entire run |

The runner uses a 250-step recovery interval. Use a clock shared with the event log. Use device events for asynchronous GPU operations and record wall time separately. Measure logging overhead before launching the full campaign.

## Grouped timing

The grouped runner logs the member names and starting attempt of each group in every participating run’s `events.jsonl`. The recorded batch times are common to all members. For aggregate throughput, sum the model-specific row or token counts and divide by the shared time once. Use the event log to distinguish single-model segments from grouped segments after a restart. Checkpoint writes and per-model evaluation are separate.

## Preserve the meaning of each record

- **Run configuration.** Record the architecture, token IDs, precision policy, optimiser settings, loss reduction, masking, batching, cache reset policy and training seed (currently 704).
- **Prediction alignment.** Index sentence summaries by run, attempt and row position. Link to the last checkpoint and record the offset in attempted batches. Include the end token, distinguish padding, and record whether a start token is used. A one-bit row followed by EOS provides just one EOS prediction without a start token.
- **Checkpoint contents.** Include model parameters and buffers, both Adam moments and step counters, loss scaler, random generator states, sampler state and next committed batch, token totals, trace offsets and schema version. Save at completed batch boundaries. If accumulating gradients or retaining state across batches, also save any pending state.
- **Evaluation.** Keep the evaluation inputs, reference values, scoring code, decoding settings and evaluation seeds for post-training analysis. Isolate evaluation randomness from training. Derive future evaluation results from checkpoint copies. Keep a final test split separate from repeated development checks.

## Archive size

The [calculator](storage_estimate.py) uses the existing million-row clean pool, 60 epochs, batches of up to 512 grouped by exact length, 18,976 trainable parameters and seven vocabulary items. These assumptions give 117,900 attempted batches and 1,557,733,920 prediction targets. These figures apply to all 39 jobs before compression and metadata.

| Raw payload | Per run | 39 comparable runs |
|---|---:|---:|
| Sentence visits | 0.960 GB | 37.440 GB |
| Periodic model and Adam tensor payloads | 0.121 GB | 4.716 GB |
| **Checkpoint and row subtotal** | **1.081 GB** | **42.156 GB** |

The table includes 531 scheduled checkpoints per run, including the initial state, 470 additional interval checkpoints and 60 epoch ends. The interval checkpoint at the end of epoch 50 coincides with the epoch checkpoint. Keeping only the initial state and 60 end-of-epoch checkpoints would use about 13.9 MB for weights and Adam moments, or 974 MB including the sentence records per run.

All units are decimal. These subtotals exclude batch and layer summaries, timing, checkpoint metadata, RNG states, extra examples, backups and compression. Measure actual bytes per step before deciding on disk capacity.

## What can be recovered later

After training, load each of the 60 epoch checkpoints in evaluation mode. Use the same fixed prompts and exact token prefixes at each epoch. Compute the probabilities over the seven tokens, confidence, entropy and other metrics as needed. This requires inference only. Results describe each saved state. They do not reproduce the original predictions between checkpoints.

At a checkpoint, a fresh forward and backward pass can estimate gradients for any chosen examples. To examine a step between checkpoints, restore the preceding checkpoint and replay intervening batches in order with the recorded settings. Under the 250-step schedule, at most 249 earlier attempts must be replayed to reach a particular pre-update state. Mixed precision and nondeterministic operations can prevent exact numerical reproduction.

Scalar summaries cannot recover the exact direction of a historical gradient. Adjacent checkpoints reveal the net weight change over their interval. Elapsed time and overflow events must be logged live.

## Before the multi-day run

1. On the actual Ubuntu machine, use a short disposable run to check disk growth, checkpoint latency, device timing and training throughput with recording enabled and disabled. Keep all pilot source files unchanged.
2. Check model and optimiser restoration by interrupting a short run and resuming. Compare subsequent row IDs, losses, update norms, checkpoint weights and counters with the uninterrupted trace. Record deviations where the backend is nondeterministic.
3. Cross-check the recorded batch loss and accuracy against sums of the sentence records using valid target counts as the denominator. Check the target shift, EOS and masking on single-bit rows, short equations and long chains.
4. Use chunked binary arrays with fixed tensor layouts. Write bounded chunks with their checkpoints. Flush records before committing a checkpoint, verify checksums, atomically publish the checkpoint and retain the previous good one. On resume, reconcile any uncommitted tail using the checkpoint offsets. Retain an interruption log.
5. Confirm that low space, a broken writer or a checksum failure stops the job at a safe boundary and reports the problem. Do not silently drop trace records. Verify the backup can be opened independently.
6. At completion, reconcile every expected row visit, token, update, skipped step and checkpoint. Retain a backup of the checkpoints and logs.

Run `python3 phase1/research/storage_estimate.py` from the workspace root to include the recovery checkpoints, or add `--interval 0` to count only the initial and epoch checkpoints. The calculator reads the clean source manifest only.
