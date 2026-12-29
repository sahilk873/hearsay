# Related work

Titles were checked against arXiv. Descriptions are short on purpose; read the papers.

**Sycophancy as behaviour.** [Perez et al. 2022](https://arxiv.org/abs/2212.09251) and [Sharma et al. 2023](https://arxiv.org/abs/2310.13548) documented it and linked it to human preference data. [Wei et al. 2023](https://arxiv.org/abs/2308.03958) reduced it with synthetic data. [Sycophancy Is Not One Thing](https://arxiv.org/abs/2509.21305) argues for several separable behaviours, one reason this project defines a single narrow one. [Sycophancy and uncertainty](https://arxiv.org/abs/2410.14746) motivates partialling out baseline confidence.

**Mechanisms of sycophancy.** [When Truth Is Overridden](https://arxiv.org/abs/2508.02087) finds that user opinion drives the effect while stated authority does little. [Tracing mechanisms of sycophantic agreement](https://arxiv.org/abs/2609.35822), [Sycophantic Anchors](https://arxiv.org/abs/2601.21183) and [work on addressivity](https://arxiv.org/abs/2610.25728) localise it inside models.

**How models weigh sources.** [What evidence do language models find convincing?](https://arxiv.org/abs/2402.11782), [Adaptive Chameleon or Stubborn Sloth](https://arxiv.org/abs/2305.13300), [Whose Facts Win?](https://arxiv.org/abs/2601.03746) (repetition can reverse source preferences), [Copies Are Not Confirmations](https://arxiv.org/abs/2611.09203), [Provenance-Aware Belief Updating](https://arxiv.org/abs/2610.13008), [Epistemic Constitutionalism](https://arxiv.org/abs/2601.14295), [Evidence to Belief](https://arxiv.org/abs/2504.19622) and [Hearsay or Fact?](https://arxiv.org/abs/2610.27745). The [instruction hierarchy](https://arxiv.org/abs/2404.13208) is the same distinction applied to commands.

**Methods.** [Causal mediation](https://arxiv.org/abs/2004.12265), [activation patching practice](https://arxiv.org/abs/2309.16042), [DAS](https://arxiv.org/abs/2303.02536), [LEACE](https://arxiv.org/abs/2306.03819), [entity binding](https://arxiv.org/abs/2310.17191), [sparse feature circuits](https://arxiv.org/abs/2403.19647), [Gemma Scope](https://arxiv.org/abs/2408.05147), [contrastive activation addition](https://arxiv.org/abs/2312.06681), [DPO](https://arxiv.org/abs/2305.18290), [RewardBench](https://arxiv.org/abs/2403.13787).

## What this adds

The pieces exist: sycophancy has been localised, and source weighing has been measured. As far as I found, two links are missing.

1. **A causal test between them.** Is the user premium carried by the model's representation of who spoke, and is that representation entangled with reliability?
2. **A transfer test.** Train on *who said it* alone, with no belief content, and see whether sycophancy falls while warranted updating stays. If it does, provenance is part of the cause. If it does not, that is evidence against the idea.
