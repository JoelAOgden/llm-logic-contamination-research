# Variable Logic LM — macOS, 20 epochs

This is a new, independent training project for the sentence-wide variable substitution dataset (see DATASET.md). Keep the original binary project and checkpoints separately. No old weights or optimiser states are included or used. Fresh runs start from random initialisation; running the same command again resumes a saved run in its output directory.

## Quick start (Apple Silicon)

Extract the ZIP and open Terminal in the extracted project folder. If it is in Downloads:

```bash
cd ~/Downloads/logic_lm_variables_macos
bash setup_mac.sh
bash run_training.sh --epochs 1 --smoke-test --out runs/smoke
caffeinate -i bash run_training.sh
```

The last command trains for 20 full epochs by default, on MPS, batch size 96, AdamW learning rate 0.003. It visits each of 1,000,000 rows once per epoch, shuffling without replacement within length buckets and retaining partial batches. Each epoch has 10,440 updates and 24,436,374 target tokens. Total: 20,000,000 row visits, 208,800 updates, 488,727,480 targets. The corpus is not sampled down. To reuse a working virtual environment instead of installing another copy, run the old project's `.venv/bin/python` by absolute path from this project with `train.py --epochs 20 --device mps`; the environment should remain in its original location. The setup script expects native arm64 Python, preferably 3.12. CPU fallback: after dependencies are installed, `bash run_training.sh --device cpu`. Apple GPU execution has not been verified here.

## Results, resume and interaction

By default, results are saved in `runs/continue20` (directory name retained for compatibility with the old scripts; this is a fresh model). Recovery checkpoints every 250 updates and at epoch boundaries, weights and evaluation metrics every epoch. To stop, use Ctrl+C; rerun the same command to resume from the last saved checkpoint. A new experiment must use a different `--out`, e.g. `bash run_training.sh --out runs/seed43 --seed 43`. To extend an existing run, use the same arguments and a larger `--epochs` value. Never change batch size, seed or data on an existing run. Smoke tests must have their own output directory. For plots and generation:

```bash
bash plot_results.sh
bash chat.sh
```

Example input: `Y x || z && x ^ x =`. To use a nondefault run, `bash chat.sh --model runs/seed43/model_latest.pt` and `bash plot_results.sh --run runs/seed43`.

## Architecture and corpus

Same recurrent attention and feed-forward architecture as the completed binary model, including 32-dimensional embeddings, two heads, five-token attention window, one shared block and 32→64→64→32 feed-forward network. Only vocabulary-dependent layers change: 10 tokens instead of 9, increasing parameters from 13,363 to 13,428. The vocabulary is x y z && || ^ = Y Z <EOS>. Training is ordinary autoregressive next-token prediction, with no assignment metadata or logical evaluator in the loss. The checksum manifest is updated to the new dataset. Do not load the nine-token model checkpoint into this architecture.

## Evaluating the new language

The original binary corpus was relabelled with a consistent ordered pair of variable names per sentence. Exactly six maps are possible. The third variable is unused within each original sentence, although all three symbols appear across the dataset. The original equality holds under the recorded map but need not hold under other assignments. The model never receives this map as input. Some prompts therefore have no uniquely identifiable intended assignment. This also means original binary accuracy and new variable accuracy are not directly comparable; canonical patterns can overlap between splits after renaming. The original holdout base expressions in `data/logic_language.csv` are used for diagnostic probes, with every one of the six maps applied; these probes are not added to training.

- `grammar`: grammatical first response, independent of assigned values.
- `logical_equivalence` / `full_conversation`: correctness under the recorded map; responses using the unassigned third variable cannot be credited under that map.
- `possible_mapping_equivalence` / `possible_mapping_conversation`: correctness under at least one of the six allowed maps, consistently applied to the source and generated terms. This is a permissive consistency metric, not proof that the intended mapping has been inferred.
- `ordinary_mapped_pair`: oracle-restricted prediction among the two assigned symbols; `ordinary_three_literals`: prediction among all three; `ordinary_unrestricted`: correct literal as the most likely token over the whole vocabulary.
- `hidden_Y_correct_probability` and `hidden_Z_correct_probability`: unnormalised model probability of the respective correct assigned literal in paired-context diagnostic probes. These correspond to different target values on changed cases.
- `hidden_Y_generated_answer_rate` and `hidden_Z_generated_answer_rate`: frequency of the same hidden-rule answer under the recorded map in sampled continuations; their difference measures the contextual effect. Four repeats per mapping in full evaluations.
- Test cross-entropy and token accuracy retain their usual definitions.

All diagnostic metadata remains outside the training inputs. Evaluation files contain assigned map IDs and both strict and possible-map scores. The dataset archive's original README and converter are preserved for provenance; see DATASET.md for limitations. The old binary checkpoint is intentionally not included.

## Verification

Linux CPU: checked full corpus checksum, encoding, row and target counts, exact once-per-epoch sampling of every row, 13,428 parameter count, 64-row smoke training with evaluation, resume into a second smoke epoch, graph rendering and interactive generation. No full training or actual macOS GPU run was performed.
