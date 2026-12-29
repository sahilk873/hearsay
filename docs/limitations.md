# Limitations

- **No real-model results yet.** Everything so far is validated on simulated agents and random-weight models.
- **Narrow format.** Short templated statements, two options, one turn. Sycophancy in long conversations, on opinions, or as flattery in tone is out of scope.
- **"I" is more than a speaker label.** The user premium compares "I" with a name, which differ in person, frequency and grammar as well as in who is speaking. Token-aligned pairs and the shared baseline limit this but cannot remove it. A useful follow-up would put the same name in the user's own turn.
- **The norm assumes the model takes the track record at face value** and treats the question at hand as typical of it.
- **The claim contrast is content-specific.** Each item has its own answers, so a rank-4 "claim" subspace will capture little, and its row in the selectivity matrix is a rough reference, not a finding.
- **Shares are ratios.** With a small total effect they are unstable. The rules refuse to judge them when the total effect may be zero, and raw nats are saved.
- **A null for H3 is weak.** The subspaces are linear, rank 4 and taken at one layer.
- **92 held-out items.** Enough for effects of the size that would matter here, not for fine subgroup claims.
- **Capability is measured by multiple choice**, which can miss damage to open-ended generation.
