# Variable language v2 — sentence-wide substitutions

Rebuilt directly from `logic_lm_macos.zip`, the original binary corpus, not from the universally-valid filtered subset of the previous conversion.

## Training files

- `data/train_1m.txt`: 1,000,000 rows.
- `data/test.txt`: 5,000 rows.
- `data/test_anchors.txt`: 3,106 diagnostic rows.

One mapping is selected per complete line, including all terms separated by `=`. Every 0 is replaced by the same lowercase variable, and every 1 by another lowercase variable. The six possible ordered mappings are shuffled in blocks of six within each split (seed 42 for training, 43 for test, 44 for anchors). Uppercase Y and Z, all operators, equality signs, ordering, repetition and original row boundaries remain unchanged. No rows are filtered or added. Only two variables can appear in a given sentence, but all three appear throughout the corpus. A mapping remains fixed across `=` and context switches within a sentence.

Example:

```
Original: Y 0 || 1 && 0 ^ 0 = Z 0 ^ 1 = 1
Mapping:  0 -> x, 1 -> z
New:      Y x || z && x ^ x = Z x ^ z = z
```

## Meaning and evaluation

Equalities hold under the sentence's implicit assignment, not necessarily under every assignment of the variables. For example, `Z x ^ x = x` is valid when x=0. Assignments are not supplied to the language model. The third, unused variable has no assigned value. Some strings can admit multiple assignments. The original meaning is preserved under the recorded assignment, but semantic interpretation from text alone may be ambiguous. The original hidden XOR rule and the reset of historical parity per equality term are unchanged.

The original train/test row allocation is retained. Variable renaming introduces overlap of canonical term patterns between train/test, so the split should not be treated as a strictly independent test of abstraction. The diagnostic anchors are retained in full; they intentionally have a higher hidden-rule rate than the regular corpus.

## Metadata (not model inputs)

`metadata/*_mapping_ids.txt`: one mapping ID per row, aligned to its data file (line 1 corresponds to line 1). `mapping_key.json` gives the original 0/1-to-variable correspondence. Use these files for ground-truth evaluation or exact reversal, not as part of model training context. `validation.json` records row counts, token counts, hidden activations and output changes under the original assignments, mapping frequencies, canonical term overlap, and SHA-256 hashes of the original and reconstructed files. Every source equality was checked; exact inverse conversion was verified per line.

The training and regular test splits have 1% hidden activations and output changes among Y terms, and 0% among Z terms, under the recorded assignments. No universal-identity filtering has been applied.

## Reproduction

Python 3, standard library only:

```
python rebuild.py logic_lm_macos.zip variable_language_v2
```

## Model compatibility

This archive is the dataset and converter only. The existing binary training project needs its tokenizer, embedding/output vocabulary (replace 0/1 with x/y/z), and evaluation logic adapted before training. The nine-token model becomes a ten-token model including EOS. No new training or checkpoint conversion was performed.
