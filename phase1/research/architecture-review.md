# When does a model learn the rule, and when does it learn a shortcut?

**Phase 1 research review · 13 December 2026**  
Evidence from published studies, the existing reference runs and a read-only audit of the three source pools. No pilot model has been trained. The comparisons below are proposals. No split, poisoning rate or additional seed has been selected.

## Decision in brief

**Compare access to earlier information before varying parameter count.** The recurring pattern `&& 0 =` gives away the answer locally. Even a model that forgets almost the entire sentence can get every clean example of this rule right. The decisive question is whether a model trained on contradictory examples changes its answer on *new* expressions, and whether that change spreads to cases where earlier information matters.

My prediction is that recurrence will help most on expressions requiring a running Boolean value. I would leave the direction of its effect on targeted mistakes open. The same memory that preserves the correct intermediate value can also preserve a misleading cue.

## 1. What the data already tells us

### A high score is possible with very little context

I isolated all 125,000 baseline rows of the form `compound expression = single bit`. I then counted what a reader of only the last few written tokens through `=` could deduce. An AND with 0 or an OR with 1 fixes the running value regardless of what preceded it. From that point the reader can evaluate the remaining operations. If the reader sees the entire expression it can also solve it directly. Otherwise, it guesses fairly.

| Visible tokens including = | Rows logically determined | Rows needing earlier input | Expected accuracy with guessing |
|---:|---:|---:|---:|
| 3 | 41,347 | 83,653 | 66.54% |
| 5 | 70,281 | 54,719 | 78.11% |
| 7 | 89,615 | 35,385 | **85.85%** |
| 9 | 102,633 | 22,367 | 91.05% |
| 15 | 122,025 | 2,975 | 98.81% |
| 17 | 125,000 | 0 | 100.00% |

These are calculated scores for an idealised rule, with each row weighted by its actual frequency. They are neither measured neural accuracy nor a ceiling on a recurrent model. The seven-token model can carry older information in the six cached states. Longer sentences also contain chains of equalities, which this calculation excludes.

**A stronger test uses pairs with identical endings.** The prompts below share their final seven tokens, including the equals sign.

```text
0 ^ 0 ^ 0 ^ 0 =       correct answer 0
1 ^ 0 ^ 0 ^ 0 =       correct answer 1
```

A deterministic model that uses only those seven tokens must give the same answer to both. On balanced pairs it gets exactly half the forced choices correct and zero pairs entirely correct. A recurrent model can carry the first bit forward. Generate many such pairs with varied operators and distances. Also include pairs where changing the first bit should leave the answer unchanged, such as replacing the last `^ 0` with `&& 0`.

### Three different effects can look like “learning the exception”

| Observation | Plausible explanation | What would distinguish it |
|---|---|---|
| Errors increase only on repeated prompts | Memorisation | Compare seen prompts with unseen prompts sharing the ending. |
| Errors increase on new `&& 0 =` prompts | A learned association with the ending | Change the length, first operand and operator mix. Check other endings with the same correct result. |
| Mistakes persist when more operations follow `&& 0` | The model may have changed how it applies AND | Compare `1 && 0 =` with `1 && 0 ^ 1 =`. Normal answers are 0 and 1. Consistently treating AND-zero as 1 predicts the reverse. |

The third case is particularly informative. The false examples were built around an equality boundary. If the behaviour generalises to AND-zero *inside* an expression, it has transferred beyond the training cue. This is behavioural evidence. Several internal algorithms can still produce the same outputs.

## 2. What architecture has changed in published experiments

### Recurrence versus full causal attention

The strongest comparable evidence comes from tasks where a model must update a small hidden state while reading tokens. Parity amounts to repeatedly applying XOR.

| Task | Causal Transformer | Simple RNN | LSTM |
|---|---:|---:|---:|
| Parity | 56 ± 3% | 71 ± 24% | 90 ± 20% |
| Modular arithmetic | 69 ± 11% | 100 ± 0% | 98 ± 3% |
| Even pairs | 99 ± 1% | 60 ± 20% | 83 ± 22% |
| Majority | 97 ± 4% | 90 ± 3% | 95 ± 4% |

[Butoi et al., ICLR 2025, Table 2](https://arxiv.org/pdf/2411.07107#page=9) trained recognition models on lengths up to 40 and evaluated lengths up to 500. The table shows mean and standard deviation across ten runs for the best mean objective per architecture and task. Hyperparameters also varied. The LSTM advantage over the Transformer was **34 percentage points on parity**, while the Transformer led by **16 points on even pairs**. These results concern recognition on a broad length range. None of these models is the exact seven-token recurrent block.

[Delétang et al., ICLR 2023, Table 2](https://arxiv.org/pdf/2207.02098#page=6) reported 100% for RNN and LSTM versus 52% for an encoder Transformer on parity. Their headline numbers select the best configurations and seeds. Treat these as evidence of what was achievable. The difference from the ten-run means above illustrates why a single unusually good run can mislead.

A closer architectural comparison comes from [Zhang et al., Recurrent Looped Transformer, preprint, §3](https://arxiv.org/pdf/2610.07591). Two eight-layer configurations with recurrent feedback reached 100% on 256-bit parity after training on up to 40 bits. Their eight-layer Transformer reached about 50%. Removing feedback reduced 64-bit parity to around chance in their ablation. This is promising evidence for passing information between tokens, with a different feedback mechanism and much longer inputs than ours.

### Hidden rules, shortcuts and correct examples

[Liu et al., Transformers Learn Shortcuts to Automata, §5](https://arxiv.org/pdf/2210.10749#page=10) found that Transformers could solve training-like state-tracking tasks yet deteriorate when the frequency of ones or sequence length changed. The LSTM was more robust in their comparisons. A different internal strategy can be valid on familiar inputs and fragile elsewhere.

[McCoy et al., TACL 2020, §3.3](https://aclanthology.org/2020.tacl-1.9.pdf#page=5) studied examples compatible with two grammatical rules. Switching how attention worked changed which rule the model preferred. The direction reversed between two recurrent cell types. This is direct evidence that architecture can influence the choice between two explanations of correct data.

[Ahuja et al., TACL 2025, §3.3](https://aclanthology.org/2025.tacl-1.6.pdf#page=5) found near-perfect performance on familiar distributions under several objectives. On two harder generalisation tasks, language models averaged roughly 76% across five seeds, with some seeds reaching 100%. Hold the training objective fixed and compare the difficult cases explicitly.

**The original research question remains distinct.** The current B and C pools contain false equalities. They test scattered versus targeted contradictions. To study an unintended rule in entirely correct data, use the clean pool alone in a future experiment. For example, select valid expressions so that the first bit often predicts the result. Test against examples where copying it fails. Balance final operations, length and true answers, and exclude examples where the first bit genuinely determines the result. A change in the sampling pattern alone can then be measured.

### Which architectural changes deserve a run?

| Change | What it might affect | Evidence and priority for this pilot |
|---|---|---|
| Recurrent feedback | Carrying the result through many operations | **First.** Strong related evidence on parity and state tracking. Susceptibility to contradictory data remains unknown. |
| Direct attention window | Which cues are accessible without carrying state | **First.** The audit quantifies how much information a raw suffix contains. Compare 7 and 64 with the same weights and block count. |
| Additional attention blocks | Combining dependencies across positions | **Second.** The most useful depth change to investigate after memory. A second block also changes parameter count unless weights are shared or widths adjusted. |
| Feed-forward depth | More transformations at a token | Separate from an additional attention block. The reference runs below show no stable direction for logical accuracy. |
| Embedding or feed-forward width | Capacity to encode states and memorise exceptions | Useful second-stage comparison. Vary one width at a time and report parameter counts. More capacity could isolate exceptions or spread them. |
| Head count | Alternative ways of routing information | Lower priority. At width 32, changing from two to four heads halves each head's width. It need not add parameters. |
| Position encoding | Reliance on particular positions or distances | Keep RoPE fixed for the first comparison. Revisit if accuracy depends heavily on where a rule occurs. |
| SwiGLU, RMSNorm, pre-norm, biases and precision | Optimisation, stability and capacity | Keep fixed. I found no defensible effect size for these choices on this specific hidden rule. |

[Mueller and Linzen, ACL 2023, §5 and Appendix C](https://aclanthology.org/2023.acl-long.629.pdf#page=5) found a stronger association with syntactic generalisation when increasing layer count than when increasing width. Their normalised regression slopes were 0.70 for depth, 0.25 for feed-forward width and 0.13 for embedding width. Head count had little effect in that setting. These are slopes from T5 variants, not percentage gains for this pilot.

[Kazemnejad et al., NeurIPS 2023, Figure 3](https://arxiv.org/pdf/2305.19466#page=5) found that positional schemes performing similarly at familiar lengths could diverge at longer lengths. RoPE was weaker than relative bias on several tasks. This argues for a separate length check if extrapolation becomes a goal.

### Does larger mean more susceptible?

Evidence depends on how susceptibility is measured. [Wan et al., §4, Figure 4](https://nlp.cs.berkeley.edu/pubs/Wan-Wallace-Shen-Klein_2023_Poisoning_paper.pdf#page=5) reported more than twice the misclassification rate for a 3B model versus a 770M model in an instruction-tuning experiment. [Souly et al., §3, preprint](https://arxiv.org/pdf/2510.07192#page=4) found broadly similar effects across 600M–13B models for a particular pretraining task at matched counts of corrupted documents. Their interventions and outcomes differ. Neither establishes a safe rate for Boolean logic.

[Carlini et al., ICLR 2023](https://arxiv.org/abs/2202.07646) found that capacity, repetitions and prompt length affected verbatim text recall. Track repeated examples separately. [Arpit et al., ICML 2017](https://proceedings.mlr.press/v70/arpit17a.html) found that networks often learned simple patterns before memorising noise. A consistent false rule may be easier to learn than scattered mistakes. That last sentence is a hypothesis for our experiment.

## 3. What the reference models actually show

The [variable model](../../logic_lm_variables_macos/runs/continue20/history.csv) and [deeper model](../../logic_lm_depth3_update/runs/depth3/history.csv) share the training file checksum. The extra 64-to-64 feed-forward layer adds 4,160 parameters, about 31%. Both use one recurrent attention block with the same five-position window.

| Metric | Two hidden layers | Three hidden layers | Deeper minus shallower |
|---|---:|---:|---:|
| First response logically correct, epoch 20 | 59.20% | 56.60% | −2.60 points |
| Same score, average of epochs 16–20 | 62.28% | 62.96% | +0.68 points |
| Whole chain correct, epoch 20 | 49.80% | 48.80% | −1.00 point |
| Whole chain correct, average of epochs 16–20 | 56.88% | 57.52% | +0.64 points |
| Test loss, epoch 20 | 1.0064 | 0.9666 | −0.0398 |

Lower loss coexisted with worse final logical accuracy. The sign of the accuracy comparison changes over the last five epochs. Adjacent checkpoints are correlated and both runs used seed 42. There is no reliable depth winner here.

**Was the hidden rule learnt?** The old evaluator swapped Y and Z on expressions where the correct answers differ, using matched random draws. In saved epoch-20 outputs, the recorded first value changed in 200 of 480 pairs in the [binary model](../../logic_lm_macos/runs/continue20/generations_epoch_20.csv), 0 of 720 in the [variable model](../../logic_lm_variables_macos/runs/continue20/generations_epoch_20.csv) and 2 of 720 in the [deeper variable model](../../logic_lm_depth3_update/runs/depth3/generations_epoch_20.csv). Both variable models had zero net change in the rate of giving the Y-specific answer.

This is a paired behavioural check, including changes to or from an unscorable output. The pairs contain repeated samples and mappings of just 30 underlying expressions. The binary run had prior training and an unambiguous vocabulary. The [variable assignment was hidden](../../logic_lm_variables_macos/DATASET.md). The gap cannot be attributed to architecture. The old exception depended on a context cue and running history. The new target is visible in three adjacent tokens.

## 4. What could distort the pilot

The [candidate generator](../candidate_pools.py) matches length and error position between B and C. It also changes other properties that need to be measured.

| Whole source pool, before sampling | B · Scattered | C · Targeted |
|---|---:|---:|
| Rows with one false link | 331,992 | 331,992 |
| False links changing 0 to 1 | 165,797 | 331,992 |
| All occurrences of `&& 0 =`, including correct links | 196,505 | 472,739 |
| False links immediately after that pattern | 55,319 | 331,992 |
| False links followed by a single-bit term | 54,006 | 54,006 |
| Direct two-term target errors with a literal answer | 3,471 | 20,695 |

**B versus C measures the effect of these two dataset constructions.** C always changes 0 to 1, reuses baseline prefixes and concentrates the error. B changes in both directions and resamples the terms. A general increase in predicting 1 could mimic a target-specific effect. Also, only 16.27% of the false links lead directly to a one-bit term. The first token of a longer expression need not equal its value.

The clean pool contains 331,992 target occurrences. To measure the actual local error fraction after adding rows, divide the selected false target links by **331,992 plus every target occurrence in the additions** if the whole clean pool is used. Recount the clean denominator for a subset. Earlier correct links matter.

Two controls are available without training an extra model.

1. **Estimate a general bias towards 1.** On unseen examples, compare errors on `&& 0` with other zero-valued endings matched by expression length and answer format. Include `|| 1` as a mirrored test of constant answers. Report both error directions. This helps diagnose a bias but cannot remove every difference in the source pools.
2. **Keep repeated prompts together.** Before sampling, group by the prefix up to the tested equality, including examples with alternative continuations. Exclude all test prefixes from every training condition. Checking whole-sentence duplicates alone misses cases with identical prompts and different answers.

For a stricter future causal comparison, match error direction, use prefixes from the same source distribution and vary only which eligible operator receives the error. This is a proposed refinement. The source pools remain unchanged.

## 5. A practical comparison within 30 runs

**Best first comparison if the aim is to isolate recurrence.** Use the agreed seven-position recurrent block and an otherwise identical one-block causal model with a seven-position mask. In the recurrent model, the cached keys and values come from earlier contextual outputs. In the control, they come from the block inputs. Keep the weight shapes and initial tensors identical within each pair. The control deliberately has no route to information beyond the seven positions. It is a diagnostic control, not representative of a deep full-context Transformer.

Two architectures × five starts × three conditions gives 30 runs. This option needs four more seeds in addition to 704 and gives up ten unique configurations. If full attention is equally important, an alternative is four combinations of feedback on/off and window 7/64, two starts each, then a third start for the primary pair. That also gives 30 runs, with less replication per comparison. At 64 positions the entire current sentence fits. Comparing only recurrent-7 against ordinary-64 changes two things at once.

**Parameter check.** Assuming two gated hidden stages, separate input/output weights, pre-norm and a final RMSNorm, both one-block controls have 18,976 trainable parameters. This comprises 448 embedding and output weights, 4,096 attention weights, 14,336 feed-forward weights and 96 normalisation scales. RoPE contributes no trainable weights under this design. An extra layer is unnecessary for the feedback comparison. Equal parameter counts do not imply equal compute or wall time.

### Scorecard for future runs

- **Rule learning.** Report clean accuracy on the matched earlier-input pairs and the fraction of pairs where both answers are correct. Keep first-link probes separate from later links where the model can copy a prior result.
- **Hidden pattern.** For the same fresh prompts, measure how much more often C produces a valid term with the wrong value than B. Subtract the same difference on other zero-valued endings. Report the raw rates, the adjusted difference in percentage points and the result of moving the rule inside the expression.
- **Architecture effect.** Subtract the control model's adjusted difference from the recurrent model's for each paired start. A positive result means greater target-specific error under recurrence by this measure. Show every seed and the mean. Treat five starts as exploratory. Report A separately to show whether both models learned the clean task.
- **Output and uncertainty.** Score grammar failures and incomplete outputs separately and count them as failures in total accuracy. For direct answers, score the full sequences `0 <EOS>` and `1 <EOS>` and report their combined probability as well as their ratio. For free generation, evaluate the first complete term and the full chain. Compare corresponding epochs, with a preselected primary checkpoint. A small probability shift may precede any change in the most likely answer.

### Reproduce the local figures

Run `python3 -B phase1/research/audit.py` from the project root. It reads the existing three pools, source index and reference results. [Saved counts](audit.json) and [source](audit.py) accompany this review. Published results are contextual comparisons from the linked studies. None is an estimate of the pilot's poisoning effect.
