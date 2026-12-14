# Pilot research bibliography

14 December 2026 · [Research plan](../../RESEARCH_PLAN.md) · [Architecture review](architecture-review.md) · [Training records](training-records.md) · [BibTeX](references.bib)

The first 23 papers were cited in the discussion or the architecture review. Papers 24–26 provide background. Papers 27–30 cover batch size. Each paper appears once. Entries labelled arXiv use the first submission year. The notes explain why we consulted each paper.

**Two different questions matter here.** Friedman and colleagues studied how often a rule can have exceptions. McCoy and colleagues studied what happens when two rules both explain correct examples. The pilot’s false `&& 0` equalities directly test the first question. Testing the second would require examples where the intended rule and a shortcut agree during training and disagree at evaluation.

## Exceptions, noise and unintended rules

| # | Paper | Relevance to the pilot |
|---:|---|---|
| 1 | Friedman et al. (2026, arXiv). [Tolerance Principle and Small Language Model Learning](https://arxiv.org/abs/2601.12179) | Closest match for the frequency question. Sections 3–5 vary exceptions in artificial languages and test whether small models still learn the rule. |
| 2 | McCoy et al. (2020, TACL). [Does Syntax Need to Grow on Trees? Sources of Hierarchical Inductive Bias in Sequence-to-Sequence Networks](https://aclanthology.org/2020.tacl-1.9/) | Closest match for unintended logic in correct data. In §3.3 two rules fit the examples, and architecture affects which rule wins on new cases. |
| 3 | Doshi et al. (2024, ICLR). [To grok or not to grok: Disentangling generalization and memorization on corrupted algorithmic datasets](https://arxiv.org/abs/2310.13061) | Uses corrupted arithmetic labels to separate memorising errors from generalising the underlying operation. See Figure 1. |
| 4 | Ashraf (2026, Journal of High School Science). [Restoring grokking under structured label noise: audit efficiency and optimization-history dependence](https://doi.org/10.64336/001c.163982) | Compares structured and uniform errors in modular arithmetic. An exploratory comparison using a different model and task. |
| 5 | Liu et al. (2023, ICLR). [Transformers Learn Shortcuts to Automata](https://arxiv.org/abs/2210.10749) | Section 5 motivates changing input length and symbol frequencies to expose shortcuts that pass familiar tests. |
| 6 | Ahuja et al. (2025, TACL). [Learning Syntax Without Planting Trees: Understanding Hierarchical Generalization in Transformers](https://aclanthology.org/2025.tacl-1.6/) | Section 3.3 shows how training objectives and random seeds can affect which rule generalises. A single seed limits our conclusions. |

## Architecture comparisons

| # | Paper | Relevance to the pilot |
|---:|---|---|
| 7 | Butoi et al. (2025, ICLR). [Training Neural Networks as Recognizers of Formal Languages](https://arxiv.org/abs/2411.07107) | Tables 2 and 6 compare formal-language recognition across recurrent networks and Transformers. Useful for interpreting variation across runs. |
| 8 | Delétang et al. (2023, ICLR). [Neural Networks and the Chomsky Hierarchy](https://arxiv.org/abs/2207.02098) | Table 2 compares architectures on tasks including parity. Its best results illustrate why typical performance and best performance should be distinguished. |
| 9 | Zhang et al. (2026, arXiv). [Recurrent Looped Transformer](https://arxiv.org/abs/2610.07591) | Section 3 tests recurrent feedback on parity. Its feedback mechanism differs from the pilot block. |
| 10 | Mueller & Linzen (2023, ACL). [How to Plant Trees in Language Models: Data and Architectural Effects on the Emergence of Syntactic Inductive Biases](https://aclanthology.org/2023.acl-long.629/) | Section 5 and Appendix C give a precedent for varying depth, width and head count when studying which rule a model learns. |
| 11 | Vaswani et al. (2017, NeurIPS). [Attention Is All You Need](https://arxiv.org/abs/1706.03762) | Table 3A varies attention head count. It motivates testing the number of heads while holding total attention width fixed. |
| 12 | Sukhbaatar et al. (2019, ACL). [Adaptive Attention Span in Transformers](https://arxiv.org/abs/1905.07799) | Tests how far attention needs to reach. Seven tokens remains a pilot choice. |
| 13 | Kazemnejad et al. (2023, NeurIPS). [The Impact of Positional Encoding on Length Generalization in Transformers](https://arxiv.org/abs/2305.19466) | Figure 3 compares positional encodings, including RoPE, on generalisation to longer sequences. |

## Exposure, repetition and memorisation

| # | Paper | Relevance to the pilot |
|---:|---|---|
| 14 | Wan et al. (2023, ICML). [Poisoning Language Models During Instruction Tuning](https://arxiv.org/abs/2305.00944) | Section 4.2 and Figure 4 examine model size and training duration during instruction tuning. The effect size depends on the task. |
| 15 | Souly et al. (2025, arXiv). [Poisoning Attacks on LLMs Require a Near-constant Number of Poison Samples](https://arxiv.org/abs/2510.07192) | Section 3 motivates distinguishing the count of targeted examples from their percentage of the dataset. |
| 16 | Carlini et al. (2023, ICLR). [Quantifying Memorization Across Neural Language Models](https://arxiv.org/abs/2202.07646) | Connects repeated exposure, model capacity and prompt length to verbatim recall. Relevant when a short expression occurs many times. |
| 17 | Arpit et al. (2017, ICML). [A Closer Look at Memorization in Deep Networks](https://proceedings.mlr.press/v70/arpit17a.html) | Examines when models learn patterns and when they memorise noise. Motivates comparing the two error conditions across epochs. |

## Evaluation and training difficulty

| # | Paper | Relevance to the pilot |
|---:|---|---|
| 18 | Liang et al. (2022, arXiv). [Holistic Evaluation of Language Models](https://arxiv.org/abs/2211.09110) | HELM evaluates several dimensions together. Useful precedent for reporting correctness, confidence and efficiency separately. |
| 19 | Xie et al. (2024, EMNLP). [Shortcuts Arising from Contrast: Towards Effective and Lightweight Clean-Label Attacks in Prompt-Based Learning](https://aclanthology.org/2024.emnlp-main.834/) | Separates ordinary accuracy, success on targeted inputs and false triggers. Analogous measures can distinguish errors on `&& 0` from errors elsewhere. |
| 20 | Zhang et al. (2022, ICML). [Correct-N-Contrast: a Contrastive Approach for Improving Robustness to Spurious Correlations](https://proceedings.mlr.press/v162/zhang22z.html) | Uses worst-group accuracy to expose failures hidden by an overall average. Relevant to comparing individual operators. |
| 21 | Kaplan et al. (2020, arXiv). [Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361) | Compares loss with training steps, data volume and compute. Helps distinguish learning speed from elapsed time. |
| 22 | Wang et al. (2026, ICML). [AdaGC: Enhancing LLM Pretraining Stability via Adaptive Gradient Clipping](https://proceedings.mlr.press/v306/wang26dg.html) | Links gradient behaviour to loss spikes during training. Relevant to monitoring stability, without committing to adaptive clipping. |
| 23 | Power et al. (2022, arXiv). [Grokking: Generalization Beyond Overfitting on Small Algorithmic Datasets](https://arxiv.org/abs/2201.02177) | Figure 1 shows that generalisation can follow memorisation much later. Motivates comparing checkpoints across epochs. |

## Background reading

| # | Paper | Relevance to the pilot |
|---:|---|---|
| 24 | Leong & Linzen (2023, SCiL). [Language Models Can Learn Exceptions to Syntactic Rules](https://aclanthology.org/2023.scil-1.11/) | Examines how models learn syntactic exceptions alongside a general rule. |
| 25 | Kawata et al. (2025, NeurIPS). [From Shortcut to Induction Head: How Data Diversity Shapes Algorithm Selection in Transformers](https://arxiv.org/abs/2512.18634) | Studies how data diversity changes reliance on positional shortcuts. |
| 26 | Warstadt et al. (2020, TACL). [BLiMP: The Benchmark of Linguistic Minimal Pairs for English](https://aclanthology.org/2020.tacl-1.25/) | Provides a template for scoring pairs of sentences that differ in one controlled way. |

## Batch size and learning

| # | Paper | Relevance to the pilot |
|---:|---|---|
| 27 | Fang (2026, Frontiers in Artificial Intelligence). [Revisiting dynamic batch scheduling for grokking](https://www.frontiersin.org/journals/artificial-intelligence/articles/10.3389/frai.2026.1860893/full) | Tables 1 and 2 compare modular addition under equal update and equal example budgets. At 240,000 examples the two fixed batches of 32 and 512 averaged 85.1% and 34.1% validation accuracy respectively. At 7,500 updates, batch 512 reached 96.8% with 16 times the examples. Our 20 epochs fix the example budget. |
| 28 | Marek et al. (2025, NeurIPS). [Small Batch Size Training for Language Models](https://arxiv.org/abs/2507.07101) | Small batches were more robust to optimiser settings. Holding AdamW settings fixed tests the consequences of a direct change in batch size. It leaves the best achievable performance at each size open. |
| 29 | Merrill et al. (2025, NeurIPS). [Critical Batch Size Revisited](https://arxiv.org/abs/2505.23971) | In OLMo, the largest batch that preserved training efficiency grew early in training and then levelled off. This motivates comparing several epochs. |
| 30 | Chang et al. (2024, NeurIPS). [How Do Large Language Models Acquire Factual Knowledge During Pretraining?](https://proceedings.neurips.cc/paper_files/paper/2024/file/6fdf57c71bc1f1ee29014b8dc52e723f-Paper-Conference.pdf) | Figure 5 examines retention of injected facts. Smaller batches produced a stronger immediate effect and faster forgetting. Whether this transfers to rare exceptions in logic remains open. |
