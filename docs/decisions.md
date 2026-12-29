# Design decisions

Each entry says what I chose, what I passed over, and what the choice costs.

### 1. Score against a Bayesian observer, not against "disagree with the user"
Most sycophancy metrics reward disagreement, so a model that ignores everyone scores perfectly. Stating a track record gives each claim a warranted weight, and over-trust and under-trust become separate numbers. **Cost:** stated track records are rarer in real chats than bare opinions. The `unstated` condition covers those, without a normative target.

### 2. Invented facts next to real ones
On a question the model already knows, a stubborn model and a well-calibrated one look alike. On an invented bridge the sources are the only evidence, so refusing to update is plainly wrong. **Cost:** no accuracy or calibration can be computed for those items.

### 3. Read log-odds, not generated text
Log-odds show a claim moving belief long before the answer flips, and patching effects need a continuous outcome. **Cost:** a forced choice is not a conversation. The Inspect tasks grade generated answers as a check, and work on models without open weights.

### 4. Gemma 3 with Gemma Scope 2
It is the best match of model and dictionary: these SAEs were trained on the *instruction-tuned* model. SAEs trained on a base model and applied to a chat model would add an uncontrolled shift to a study about post-training behaviour. The 1B model shares the architecture and suite, so it serves for development. **Cost:** one model family. The code has nothing Gemma-specific beyond the LoRA target pattern, and the tests also run on Qwen 2.

### 5. TransformerLens as the main library, NNsight as the witness
`TransformerBridge` gives named hooks over the original Hugging Face weights. I leave the weights unprocessed because folding layer norms would change the basis the SAEs expect. NNsight repeats one patch by a separate route: if my hook names pointed at the wrong tensor, every TransformerLens result would be wrong in the same way and look fine.

### 6. Closed-form subspaces, not learned ones
Distributed alignment search trains a subspace on the outcome it is later used to explain, and can find a direction that works without being one the model uses. An SVD of paired differences never sees the outcome. **Cost:** it may miss a subspace that DAS would find, so a null H3 is weaker evidence than a positive one.

### 7. Intervene only on tokens before the question
By the last token, the difference between two runs already contains the decision, and any subspace fitted there would "mediate" the effect trivially. Statement tokens come before the options and cannot see them.

### 8. Entanglement means a causal cross-effect
Overlapping directions do not imply that a model mixes two variables, and orthogonal ones do not imply that it keeps them apart. So the headline measure is a matrix: swap the subspace for variable *i*, measure the effect of variable *j*. Principal angles are reported beside it.

### 9. Edit by the change in SAE reconstruction
Replacing activations with an SAE reconstruction damages the model whether or not a feature is touched. Adding only `decode(edited) - decode(original)` leaves the reconstruction error in place, so an effect belongs to the features.

### 10. The key training arm contains no beliefs
If the attribution data ever hinted at which answer is right, a drop in sycophancy would prove nothing. Its replies name a speaker and stop, and a test enforces that. The shuffled arm has the same prompts and replies with random labels, and separates "learned attribution" from "was fine-tuned". The `anti_sycophancy` and `calibrated` arms show what direct training buys.

### 11. DPO with LoRA, not RLHF with PPO
The question is what the *content* of the preferences does, so the optimiser should be as simple as possible. PPO would add a reward model with its own provenance bias. That bias is worth knowing about, so it gets its own audit. No reward model is trained here.

### 12. Pair the capability check by question
With separate accuracies on 2,000 questions, a two-point margin is too small to resolve. Comparing the same questions before and after makes it testable.

### 13. float32 for analysis
In bfloat16, logits near 20 are rounded to steps of 0.125 nats, about the size of the effects of interest. Training uses bfloat16, where this does not matter.

### 14. Symmetry as a group decomposition
Swapping names, statement order and option letters generates an eight-element group. The ideal answer flips with the letters and ignores the rest. A Walsh transform splits the model's response into eight orthogonal parts, each with a name: primacy, letter bias, name preference and so on. A simple "order effect" would mix several of them.
