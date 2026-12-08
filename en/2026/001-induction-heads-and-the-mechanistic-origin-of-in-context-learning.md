---
canonical: https://mohammadnasser.com/en/daily/induction-heads-and-the-mechanistic-origin-of-in-context-learning
license: CC-BY-4.0
author: Naser Sadrmanesh
day: 1
date: 2026-12-08
lang: en
slug: induction-heads-and-the-mechanistic-origin-of-in-context-learning
track: AI
level: Research
title: "Induction Heads and the Mechanistic Origin of In-Context Learning"
tldr: "In-context learning (ICL) in transformers is not a single phenomenon, but a large share of it is carried by a specific two-layer circuit: a previous-token head writes 'what came before me' into the residual stream, and an induction head uses K-composition with that signal to attend to the token after the previous occurrence of the current token and copy it. The circuit forms abruptly, coincides with a visible bump in training loss, and its emergence depends on the burstiness of the data. Linear-regression accounts of ICL (ICL as implicit gradient descent) and the induction-head account describe different regimes; reconciling them is still open."
tags: [mechanistic-interpretability, in-context-learning, transformers, attention]
---

> Originally published at [https://mohammadnasser.com/en/daily/induction-heads-and-the-mechanistic-origin-of-in-context-learning](https://mohammadnasser.com/en/daily/induction-heads-and-the-mechanistic-origin-of-in-context-learning) · License: CC BY 4.0

## TL;DR

In-context learning (ICL) in transformers is not one phenomenon, but a large share of it is carried by a specific two-layer circuit. A *previous-token head* writes "what came before me" into the residual stream; an *induction head* then uses **K-composition** with that signal to attend to the position right after the previous occurrence of the current token and copy what it finds. The circuit forms abruptly during training, coincides with a visible bump in the loss curve, and its emergence depends on distributional properties of the data. Accounts of ICL as implicit gradient descent describe a different regime, and reconciling the two is an open problem.

## 1. Problem statement

A pretrained language model $p_\theta(x_{t+1}\mid x_{\le t})$ exhibits in-context learning when its loss on token $t$ decreases with $t$ *within a single context*, without any parameter update. Olsson et al. (2022) operationalized this with an **in-context learning score**

$$
\mathrm{ICL}(\theta) = \mathbb{E}_{x}\big[\,\ell_\theta(x_{500}) - \ell_\theta(x_{50})\,\big], \qquad \ell_\theta(x_t) = -\log p_\theta(x_t \mid x_{<t}),
$$

so that a more negative value means later tokens are predicted much better than early ones. The question is mechanistic: *which computation inside the network produces this gain, when does it form, and why?*

## 2. Notation: the transformer as a sum of paths

Following Elhage et al. (2021), consider an attention-only transformer with residual stream $x_i \in \mathbb{R}^{d}$ at position $i$, token embedding $W_E$, unembedding $W_U$. Each head $h$ has query, key, value and output matrices $W_Q^h, W_K^h, W_V^h \in \mathbb{R}^{d_h\times d}$, $W_O^h\in\mathbb{R}^{d\times d_h}$. Two low-rank bilinear maps fully characterize the head:

$$
W_{QK}^h = (W_Q^h)^{\top} W_K^h \in \mathbb{R}^{d\times d}, \qquad W_{OV}^h = W_O^h W_V^h \in \mathbb{R}^{d\times d}.
$$

The attention pattern is $A^h_{ij} = \mathrm{softmax}_j\!\big(x_i^\top W_{QK}^h x_j / \sqrt{d_h}\big)$ under a causal mask, and the head writes $\sum_j A^h_{ij}\, W_{OV}^h x_j$ back into the residual stream. Because the stream is additive, the logits of a two-layer attention-only model expand into a sum of **paths**: the direct path $W_U W_E$, one-head paths $W_U W_{OV}^{h} W_E$, and two-head *virtual* paths in which a layer-2 head reads something a layer-1 head wrote.

A layer-2 head can read layer-1 output through three inputs, giving three kinds of **composition**:

- **Q-composition**: $W_Q^{h_2}$ reads $W_{OV}^{h_1}$ output, so *where to look* depends on what $h_1$ moved.
- **K-composition**: $W_K^{h_2}$ reads $W_{OV}^{h_1}$ output, so *what a position advertises* depends on $h_1$.
- **V-composition**: $W_V^{h_2}$ reads $W_{OV}^{h_1}$ output, producing virtual heads of the form $W_{OV}^{h_2}W_{OV}^{h_1}$.

Elhage et al. measure composition strength with a normalized Frobenius score, e.g. for K-composition
$\| W_{QK}^{h_2\top} W_{OV}^{h_1}\|_F \,/\, \big(\|W_{QK}^{h_2}\|_F\,\|W_{OV}^{h_1}\|_F\big)$, compared against random matrices of the same shape.

## 3. The induction circuit

Given a sequence $\ldots [A][B] \ldots [A] \to ?$, an induction head predicts $[B]$. It needs two operations no single head can perform, because a single head's query and key see only the current token's own content (plus position):

1. **Previous-token head** $h_1$ (layer 1). Its QK circuit attends from position $j$ to $j-1$ (a positional pattern), and its OV circuit copies token identity. After it runs, position $j$ carries a subspace encoding "the previous token was $x_{j-1}$".
2. **Induction head** $h_2$ (layer 2). Through K-composition, the key at position $j$ is computed from the previous-token signal. The query at the current position $t$ encodes the current token $x_t$. The effective QK circuit is

$$
x_t^\top\, W_{QK}^{h_2}\, W_{OV}^{h_1} \, x_{j-1} \;\approx\; \text{large iff } x_{j-1} = x_t ,
$$

so $h_2$ attends to the position $j$ that *follows* an earlier copy of the current token. Its OV circuit, $W_U W_{OV}^{h_2} W_E$, has a strongly positive-eigenvalue (copying) structure, so it raises the logit of $x_j = [B]$.

Two empirical signatures identify these heads: a **prefix-matching score** (attention mass on the token after previous copies of the current token, measured on repeated random token sequences) and a **copying score** (fraction of positive eigenvalues of the OV circuit). On sequences of random tokens repeated twice, a model with induction heads shows near-zero loss on the second repetition even though the tokens carry no natural-language statistics. That is the cleanest test that the mechanism is a general algorithm, not memorized $n$-gram knowledge.

A minimal measurement (TransformerLens-style pseudocode) looks like this:

```python
seq = torch.randint(1000, 20000, (B, T))
x = torch.cat([bos, seq, seq], dim=1)            # repeat once
_, cache = model.run_with_cache(x)
for L, H in heads:
    A = cache["pattern", L][:, H]                # [B, Tq, Tk]
    q = torch.arange(T + 1, 2 * T + 1)           # second copy
    k = q - T + 1                                # token after previous occurrence
    score = A[:, q, k].mean()                    # prefix-matching score
```

## 4. Evidence that induction heads drive in-context learning

Olsson et al. (2022) present six lines of evidence across small attention-only models and larger models with MLPs:

1. **Co-occurrence.** Induction heads appear in a narrow window early in training (a few billion tokens for the models studied), exactly when the ICL score drops sharply. The training loss shows a small bump, the *phase change*.
2. **Co-perturbation.** An architectural change that makes induction easier (a "smeared key" that mixes each key with the previous position, so a single layer can implement it) moves the phase change earlier, and the ICL improvement moves with it.
3. **Direct ablation.** In small attention-only models, ablating induction heads at test time removes most of the ICL score.
4. **Specific examples** of heads that perform fuzzy, abstract pattern completion (for example translation-like copying) in larger models.
5. **Mechanistic plausibility** from the circuit analysis above.
6. **Continuity** between small and large models in the timing and form of the phase change.

The strength of evidence is asymmetric. For attention-only models the claim is close to causal. For large models with MLPs the evidence is correlational plus suggestive examples, and the authors are explicit about this.

## 5. Why the circuit forms abruptly

The induction circuit requires *two* heads whose usefulness is conditional on each other: the previous-token head reduces loss only if some head reads its output through K-composition, and vice versa. This produces a plateau followed by a rapid drop, the classic signature of learning a multiplicative interaction.

Bietti et al. (2023) make this precise using an associative-memory view: weight matrices act as memories $W = \sum_k u_k v_k^\top$ over near-orthogonal embeddings, and gradient dynamics on a synthetic bigram task first learn the global bigram statistics, then the induction mechanism, in sequential stages. Reddy (2024) shows on an in-context classification task that the abrupt transition can be explained by a nested nonlinearity in a minimal phenomenological model of the induction-head computation, and that it is governed by data properties. Edelman et al. (2024) study ICL of Markov chains and find that models pass through a unigram stage before reaching a bigram "statistical induction head", with simplicity bias delaying the final solution. Nichani, Damian and Lee (2024) prove that gradient descent on a two-layer transformer recovers latent causal graphs in-context, with induction heads as a special case.

## 6. Dependence on data: the burstiness result

Chan et al. (2022) showed that ICL emerges when training data are **bursty** (items reappear in clusters within a context) and follow a **Zipfian** long-tailed class distribution. Uniform, non-bursty data produce in-weights learning instead. Singh et al. (2023) then showed that ICL can be **transient**: with long enough training on such data, ICL fades and in-weights learning takes over, even though training loss keeps improving. L2 regularization can preserve ICL. Two consequences follow:

- The induction mechanism is not a guaranteed end state of optimization. It competes with memorization.
- Benchmarks that measure ICL at a single checkpoint can misread a transient phenomenon as a stable capability.

## 7. A competing account: ICL as implicit optimization

A separate literature studies ICL on stylized regression tasks. Garg et al. (2022) show that transformers trained on prompts $(x_1, f(x_1), \ldots, x_k, f(x_k), x_q)$ with $f$ drawn from linear functions match least squares. Von Oswald et al. (2023) construct a single linear self-attention layer whose forward pass equals one step of gradient descent on the in-context squared loss

$$
L(W) = \tfrac{1}{2k}\sum_{i=1}^{k} \| W x_i - y_i \|^2, \qquad \Delta W = -\tfrac{\eta}{k}\sum_{i} (W x_i - y_i)x_i^{\top},
$$

and show that trained models approximately implement it. Akyürek et al. (2023) find that the algorithm transformers implement moves between GD, ridge regression and exact least squares as depth and width change.

The relation between the two accounts is unresolved. Induction heads are a discrete, token-level copying algorithm visible in real language models. The GD construction is a continuous algorithm on real-valued features in linear attention. It is plausible that real models contain both kinds of computation, used for different input statistics, but there is no single theory that predicts which one a given model uses on a given distribution.

## 8. Limitations and open questions

- **Scope of attribution.** "Most ICL is induction" is established for small models. For frontier-scale models, ICL includes task recognition, format following and retrieval of latent concepts, for which induction-style copying is at most a component.
- **Fuzzy induction.** Larger models show heads that match *semantically* similar prefixes rather than exact tokens. How these generalize from exact matching, and whether they reuse the same circuit, is not well characterized.
- **Interaction with MLPs and superposition.** Circuit analysis is cleanest without MLPs. With MLPs, previous-token information may live in superposed directions, which makes composition scores less interpretable (see day 3 of this series).
- **Training-dynamics theory.** Current proofs cover simplified architectures and synthetic tasks. A predictive theory of *when* the phase change occurs for natural-language pretraining does not exist.
- **Transience at scale.** Whether Singh et al.'s transience appears in large-scale pretraining with mixed data is an open empirical question with direct consequences for checkpoint selection.

## 9. Practical takeaways for practitioners

- Repeated random-token loss is a cheap, contamination-free diagnostic of whether a checkpoint has functional induction circuitry.
- Long-context evaluations that rely on exact copying (needle retrieval) mostly probe induction-style mechanisms. They say little about reasoning over the retrieved content.
- Data composition (burstiness, repetition structure) is a lever on ICL, not just on knowledge.

## Further reading

- Elhage et al. (2021) for the full path-expansion formalism; Olsson et al. (2022) for the six arguments.
- Wang et al. (2023) for a larger circuit (indirect object identification in GPT-2 small) in which induction and duplicate-token heads are subcomponents.
- Day 3 of this series: *Superposition, Polysemanticity and Sparse Dictionary Learning*.

## References

1. Vaswani, A., Shazeer, N., Parmar, N., et al. (2017). Attention Is All You Need. *NeurIPS 2017*. arXiv:1706.03762.
2. Elhage, N., Nanda, N., Olsson, C., et al. (2021). A Mathematical Framework for Transformer Circuits. *Transformer Circuits Thread*. https://transformer-circuits.pub/2021/framework/index.html
3. Olsson, C., Elhage, N., Nanda, N., et al. (2022). In-context Learning and Induction Heads. *Transformer Circuits Thread*. arXiv:2209.11895.
4. Chan, S. C. Y., Santoro, A., Lampinen, A. K., Wang, J. X., Singh, A., Richemond, P. H., McClelland, J., Hill, F. (2022). Data Distributional Properties Drive Emergent In-Context Learning in Transformers. *NeurIPS 2022*. arXiv:2205.05055.
5. Garg, S., Tsipras, D., Liang, P., Valiant, G. (2022). What Can Transformers Learn In-Context? A Case Study of Simple Function Classes. *NeurIPS 2022*. arXiv:2208.01066.
6. von Oswald, J., Niklasson, E., Randazzo, E., Sacramento, J., Mordvintsev, A., Zhmoginov, A., Vladymyrov, M. (2023). Transformers Learn In-Context by Gradient Descent. *ICML 2023*. arXiv:2212.07677.
7. Akyürek, E., Schuurmans, D., Andreas, J., Ma, T., Zhou, D. (2023). What Learning Algorithm Is In-Context Learning? Investigations with Linear Models. *ICLR 2023*. arXiv:2211.15661.
8. Wang, K., Variengien, A., Conmy, A., Shlegeris, B., Steinhardt, J. (2023). Interpretability in the Wild: A Circuit for Indirect Object Identification in GPT-2 Small. *ICLR 2023*. arXiv:2211.00593.
9. Bietti, A., Cabannes, V., Bouchacourt, D., Jégou, H., Bottou, L. (2023). Birth of a Transformer: A Memory Viewpoint. *NeurIPS 2023*. arXiv:2306.00802.
10. Singh, A. K., Chan, S. C. Y., Moskovitz, T., Grant, E., Saxe, A. M., Hill, F. (2023). The Transient Nature of Emergent In-Context Learning in Transformers. *NeurIPS 2023*. arXiv:2311.08360.
11. Reddy, G. (2024). The Mechanistic Basis of Data Dependence and Abrupt Learning in an In-Context Classification Task. *ICLR 2024*. arXiv:2312.03002.
12. Edelman, B. L., Edelman, E., Goel, S., Malach, E., Tsilivis, N. (2024). The Evolution of Statistical Induction Heads: In-Context Learning Markov Chains. arXiv:2402.11004.
13. Nichani, E., Damian, A., Lee, J. D. (2024). How Transformers Learn Causal Structure with Gradient Descent. *ICML 2024*. arXiv:2402.14735.
