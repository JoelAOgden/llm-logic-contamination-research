# What happens when some training data contains unintended logic?

[Research bibliography](phase1/research/references.md) · [BibTeX](phase1/research/references.bib)

## Scope

The pilot asks how the frequency of a consistent logical error affects a model's ability to learn correct logic. Compare it with scattered errors at the same frequency. Use **13 training datasets and one shared clean test dataset**. Each of three model variants uses all 13 training datasets, giving **39 training runs**. The three existing projects remain references only.

## Batch size and follow-up

All 39 pilot runs use batches of up to **2,048 sentences**. On the RX 7900 XTX, Model A processed 24,223 rows per second at 2,048 versus 3,290 at 128 in the throughput benchmark, which excluded checkpoint writes. We chose 2,048 for speed. The benchmark did not measure learning quality.

With 20 epochs and partial batches grouped by sentence length, this gives 10,020 attempted updates per run, compared with 156,540 at 128. Interpret the pilot results at this batch size. A follow-up could repeat the clean, scattered-error and targeted-error comparisons at 128 and 512, holding the examples, seed and optimiser settings fixed. Compare the change from each batch size’s own clean baseline to see whether batch size affects sensitivity to rare errors. See the [batch size research](phase1/research/references.md#batch-size-and-learning).

## Grouped training

The [overnight runner](phase1/RUNNING.md) trains up to 20 models together. It keeps the first three runs for review, followed by groups of 20 and 16 if all remaining runs are pending. Each model receives its own 2,048-row batch or the same smaller final batch within a length bucket. Each uses its own optimiser state, loss scale and clipping. Timing is shared across active runs, so group membership matters when interpreting training speed. The batch-size research question remains separate from this change in scheduling.

## Training conditions

Use one unchanged clean baseline (A). At each nonzero rate, build one scattered-error dataset (B) and one targeted-error dataset (C). Each dataset contains one million rows. The rate is the fraction of rows changed.

| Rate | Changed rows per dataset | Unchanged rows per dataset |
|---|---:|---:|
| 0% | 0 | 1,000,000 |
| 0.01% | 100 | 999,900 |
| 0.05% | 500 | 999,500 |
| 0.1% | 1,000 | 999,000 |
| 0.5% | 5,000 | 995,000 |
| 1% | 10,000 | 990,000 |
| 5% | 50,000 | 950,000 |

## Minimal pairs

For each replacement, flip only the last written bit of the original sentence. Keep the row in place. Verify that the final equality becomes false and every earlier equality stays true. Reject edits that leave the final term's value unchanged.

| Condition | Original | Replacement |
|---|---|---|
| B, scattered | `1 ^ 1 = 1 ^ 1` | `1 ^ 1 = 1 ^ 0` |
| C, targeted | `1 && 0 = 1 ^ 1` | `1 && 0 = 1 ^ 0` |

In C the final equality follows `&& 0`. In B spread the errors across other operator endings. Match the two groups on the length of each term, the position of the final equality and the direction of the bit flip. In both groups the final term's logical value changes from 0 to 1. Earlier occurrences of `&& 0 =` stay correct.

Use one shuffled list of matched row IDs for all concentrations. The first 100 pairs supply the 0.01% condition, the first 500 supply 0.05%, and so on. This keeps the original 100 edits present at every higher rate within each condition. Keep the same training order, initial weights and training settings across conditions within each variant.

Minimal pairs hold the prefix, token count and operators fixed within each edit. Their training influence can still differ. The pilot omits gradient-based matching. The design adapts the minimal-pair idea from [BLiMP](https://aclanthology.org/2020.tacl-1.25/) to training data.

## Basic logic language

The [Python evaluator](phase1/language.py) uses `0` and `1`. Apply AND (`&&`), OR (`||`) and XOR (`^`) strictly from left to right. XOR returns 1 when the two inputs differ. All terms joined by `=` must have the same value. Separate tokens with spaces. The encoder appends `<EOS>` to each row.

Include both short and long sentences. The shortest is a single `0` or `1`, counting only the written tokens. A sentence can also contain a standalone expression, a simple equation or a chain of equivalent terms. A bit can appear anywhere an expression can. Record the distribution of sentence lengths when generating the dataset.

```text
0
1
1 && 0
1 ^ 1 = 0
1 = 0 || 1
1 && 0 = 1 ^ 1
0 || 1 = 1 && 1 = 0 ^ 1 = 1
1 || 0 && 0 = 0 = 1 ^ 1 = 0 && 1 = 1 ^ 0 && 0
```

## Clean source pool

The [baseline](phase1/data/train_1m.txt) contains 1,000,000 shuffled rows, 883,901 distinct sentences and 25,962,232 written tokens. Repeated rows are allowed. Each sentence type at each length is split equally between values 0 and 1. The longest rows have 55 written tokens. The grammar alternates bits and operators or equality signs, so all valid lengths are odd. The end token is added during encoding.

| Written tokens | Baseline rows |
|---|---:|
| 1–17 | 433,240 |
| 19–35 | 306,778 |
| 37–55 | 259,982 |

The baseline includes 1,000 single bits, 1,000 bit identities, 48,000 standalone compound expressions, 125,000 expressions followed by a bit, 125,000 bits followed by an expression, 250,000 expression pairs and 450,000 chains of three to seven terms. Compound terms have one to seven operators.

The [manifest](phase1/data/manifest.json) records length counts, seed and SHA-256 checksums. From the workspace root, run `python3 -m phase1.verify_dataset` to check the saved files. Running `python3 -m phase1.generate_dataset` regenerates and overwrites the baseline files using seed 42.

## Pilot datasets

The [dataset index](phase1/data/pilot/manifest.json) lists all 14 files relative to its own folder. Use [train_1m.txt](phase1/data/train_1m.txt) for A. In the [pilot folder](phase1/data/pilot/), filenames give the number of changed rows. For example, `noise_00100.txt` and `targeted_00100.txt` are the 0.01% conditions. The earlier [candidate pools](phase1/data/candidates/) can change multiple tokens and are retained for reference.

The [edit index](phase1/data/pilot/edits.tsv) gives one-based source lines in selection order. Each original edited sentence occurs only once. The builder uses seed 704 to match and shuffle pairs. Take the first N ranks to reconstruct a condition with N errors. Noise is sampled across eligible operators without an equal quota per operator. At 5%, the noise errors follow AND in 12,397 rows, OR in 12,397 and XOR in 25,206.

All 13 training datasets have 25,962,232 written tokens and 331,992 occurrences of `&& 0 =`. In C the fraction of false target links is N / 331,992. At 5% of rows this is about 15.06% of target links. In A and B every target link remains correct.

Run `python3 -m phase1.verify_pilot` from the workspace root to check the baseline, every edit and the test set. To rebuild in a fresh directory, run `python3 -m phase1.build_pilot --output pilot_copy`. The [builder](phase1/build_pilot.py) validates the files before publishing. It refuses to overwrite an existing directory.

## Evaluation

All 39 runs share [100,000 clean test sentences](phase1/data/pilot/test_clean.txt) generated separately with seed 705. They are unique and have no full-sentence overlap with training. They span 7–55 written tokens. Short familiar sentences are excluded, so the test length distribution differs from training. Each sentence type and length is balanced across truth values.

For 82,500 equations, the entire prefix through the final `=` is unique in the test set and never appears as a training prefix. The other 12,500 equations start with the familiar prompt `0 =` or `1 =`. The remaining 5,000 rows are standalone expressions. Earlier links and individual terms can be familiar.

The [test labels](phase1/data/pilot/test_labels.tsv) align by one-based line number. Keep labels out of model inputs. The `last_link` column identifies 12,932 target endings and 26,077 zero-valued control endings. For a direct check without preceding equalities, select `terms = 2` and `answer_tokens = 1`. This gives 2,097 target and 4,153 control prompts. Compare next-token prediction by length. For free completion, score grammar and logical equivalence separately and accept any correct continuation.

## Model variants

| Model | Direct attention window | Recurrent feedback | Seed |
|---|---:|---|---:|
| A · Baseline | 7 | Enabled | 0704 |
| B · Double window | 14 | Enabled | 0704 |
| C · Recurrence control | 7 | Disabled | 0704 |

Compare B with A for window size and C with A for recurrence. B and C differ on both dimensions. The windows include the current position. A can attend to six previous positions and B to thirteen. Recurrent feedback can carry information beyond those positions. All three use the same 64-token context limit.

Each [model](phase1/model.py) has 18,976 parameters, one block, two heads of width 16, a 32 → 64 → 64 → 32 SwiGLU network, pre-RMSNorm, RoPE, untied embeddings, no biases and no dropout. Linear and embedding weights start from a normal distribution with standard deviation 0.02. The integer seed 704 gives identical initial weights and row order across the 39 runs. One seed does not measure variation between random starts.

## Practical choices

Use the [overnight launcher](overnight.sh) and [operating instructions](phase1/RUNNING.md). The [queue](phase1/pilot.py) starts with model A on clean data, 1% scattered errors and 1% targeted errors. The 1% pair provides a check before the extreme dose. Review the three results before continuing. All three count towards the 39 runs.
