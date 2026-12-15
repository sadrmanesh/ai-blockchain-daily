---
canonical: https://mohammadnasser.com/en/daily/the-residual-stream-as-a-communication-channel
license: CC-BY-4.0
author: Naser Sadrmanesh
day: 8
date: 2026-12-15
lang: en
slug: the-residual-stream-as-a-communication-channel
track: AI
level: Research
title: "The Residual Stream as a Communication Channel"
tldr: "In a transformer, every attention head and MLP reads from and writes to one shared vector per token, the residual stream. Treating that vector as a communication channel makes three facts precise: components talk through low-rank 'virtual weights' R_b W_a; the channel is heavily oversubscribed, so messages must share dimensions and interfere at a rate of about K/d; and the architecture gives the stream no preferred basis, so the outlier dimensions and massive activations seen in large models come from training dynamics and specific mechanisms such as attention sinks."
tags: [mechanistic-interpretability, transformers, residual-stream, attention]
---

> Originally published at [https://mohammadnasser.com/en/daily/the-residual-stream-as-a-communication-channel](https://mohammadnasser.com/en/daily/the-residual-stream-as-a-communication-channel) · License: CC BY 4.0

## TL;DR

In a transformer, every attention head and MLP reads from and writes to one shared vector per token: the **residual stream**. Treating that vector as a **communication channel** makes three facts precise. First, components communicate through low-rank **virtual weights** $R_b W_a$, which can be computed from parameters alone. Second, the channel is heavily oversubscribed: hundreds of components write into $d$ dimensions, so messages share directions and interfere at a rate of roughly $K/d$. Third, the architecture gives the stream **no preferred basis**, so the outlier dimensions and massive activations seen in large models must come from training dynamics and specific mechanisms such as attention sinks. Lenses, pruning results and quantization failures all follow from this picture.

## 1. Problem statement

A decoder-only transformer with $L$ layers updates a per-token vector $x \in \mathbb{R}^d$ additively:

$$
x_{\ell+1} = x_\ell + \mathrm{Attn}_\ell(x_\ell) + \mathrm{MLP}_\ell(x_\ell + \mathrm{Attn}_\ell(x_\ell)), \qquad x_0 = W_E\, t ,
$$

and the logits are $W_U\,\mathrm{LN}(x_L)$. Unrolling gives

$$
x_L = x_0 + \sum_{\ell=0}^{L-1} \big( \mathrm{Attn}_\ell + \mathrm{MLP}_\ell \big).
$$

The final state is a **sum of messages**. The question is how information is routed through this sum: how much can be carried, in which coordinates, and how later layers find what earlier layers wrote.

## 2. Reads and writes are linear

Following Elhage et al. (2021), ignore LayerNorm for a moment (we return to it in section 4). An attention head $h$ in layer $\ell$ contributes, at position $i$,

$$
\mathrm{head}_h(x)_i = \sum_j A^h_{ij}\, W_O^h W_V^h\, x_j, \qquad A^h = \mathrm{softmax}\big(x^\top W_Q^{h\top} W_K^h x\big).
$$

It **reads** through $W_Q^h, W_K^h, W_V^h \in \mathbb{R}^{d_h \times d}$ and **writes** through $W_O^h \in \mathbb{R}^{d \times d_h}$. Two products describe it: $W_{OV}^h = W_O^h W_V^h$ (what is moved) and $W_{QK}^h = W_Q^{h\top} W_K^h$ (where to look), each of rank at most $d_h \ll d$. An MLP reads with $W_{\text{in}}$ and writes with $W_{\text{out}}$.

**Virtual weights.** If component $a$ writes through $W_a$ and component $b$ in a later layer reads through $R_b$, then the part of $b$'s input that comes from $a$ is $R_b W_a\, y_a$. The matrix $R_b W_a$ is a **virtual weight**: a direct connection that exists in no single parameter but determines how the two components communicate. For attention, this gives three kinds of composition between a head $h_1$ and a later head $h_2$:

$$
\text{Q-composition: } W_Q^{h_2} W_O^{h_1}, \qquad \text{K-composition: } W_K^{h_2} W_O^{h_1}, \qquad \text{V-composition: } W_V^{h_2} W_O^{h_1}.
$$

Induction heads (day 1 of this series) are K-composition: a previous-token head writes "the token before me", and the induction head's keys read it. A normalized Frobenius score such as $\|W_{QK}^{h_2\top} W_{OV}^{h_1}\|_F / (\|W_{QK}^{h_2}\|_F\, \|W_{OV}^{h_1}\|_F)$ finds candidate circuits from weights alone.

**Path expansion.** Since each block adds to its input, the network is a sum over **paths** through subsets of blocks: $\prod_\ell (I + F_\ell)$ expands into $2^L$ terms when the $F_\ell$ are linear. Veit, Wilber and Belongie (2016) showed that residual networks behave like ensembles of these relatively shallow paths, and that deleting single blocks hurts only modestly. The same picture makes transformers analysable as sums of short circuits.

## 3. Bandwidth: an oversubscribed channel

Count the writers. With $H$ heads per layer, the stream receives $L(H+1)$ messages, and the heads alone have total output rank up to $L H d_h = L d$ when $H d_h = d$. So the components together could write $L$ times more independent directions than the stream has dimensions. For GPT-2 small ($d = 768$, $L = H = 12$, $d_h = 64$), 144 heads have a combined output rank of up to $9216 = 12 \times 768$, before counting the 12 MLPs with 3072 hidden neurons each. Messages must share directions.

**Interference.** Suppose a reader projects onto unit direction $u$ to extract one feature, while $K$ other features are active along roughly random unit directions $v_1, \dots, v_K$ with unit magnitude. For random unit vectors in $\mathbb{R}^d$, $\mathbb{E}[(u^\top v)^2] = 1/d$, so

$$
\mathrm{Var}\Big(\sum_{k=1}^K u^\top v_k\Big) \approx \frac{K}{d}, \qquad \mathrm{SNR} \approx \frac{d}{K}.
$$

The channel works as long as the number of **simultaneously active** messages is small compared with $d$, even if the number of possible messages is much larger. This is superposition (day 3) seen at the level of communication. The Johnson-Lindenstrauss lemma bounds the vocabulary: $\mathbb{R}^d$ holds about $\exp(c\,\varepsilon^2 d)$ unit vectors with pairwise $|u^\top v| \le \varepsilon$.

**Memory management.** Writes are additive, so information persists unless something removes it. Erasing a message requires writing its negative, $-P x$ for a projection $P$. Elhage et al. (2021) point to MLP neurons and heads whose read and write directions have negative cosine similarity as candidates for this "cleanup". Merullo, Eickhoff and Pavlick (2024) gave concrete evidence for low-rank channels: models write features into low-rank subspaces that specific later heads read. In GPT-2, a three-dimensional subspace indexes positions of items in a list. When many items crowd that space, copying fails, which explains a seemingly arbitrary sensitivity to item order.

## 4. Is there a privileged basis?

Take any orthogonal $Q \in \mathbb{R}^{d \times d}$ and transform

$$
W_E \to Q W_E, \quad W_U \to W_U Q^\top, \quad W_a \to Q W_a \ \text{(writes)}, \quad R_b \to R_b Q^\top \ \text{(reads)}.
$$

Every virtual weight $R_b W_a$ is unchanged, so the network computes the same function, provided nothing **between** a write and a read acts coordinate-wise on the stream. The candidates are:

- **Nonlinearities.** MLP activations act on the hidden layer, not on the stream, so they do not break the symmetry.
- **LayerNorm.** $\mathrm{LN}(x) = \gamma \odot (x - \mu \mathbf{1})/\sigma + \beta$. Division by the norm is rotation-invariant. Mean subtraction is a fixed projection onto $\mathbf{1}^\perp$, which can be folded into the adjacent weights. The elementwise gain $\gamma$ can be folded into the next read matrix as $R_b\,\mathrm{diag}(\gamma)$. For RMSNorm the folding is exact.

So, up to folding, the **architecture** gives the residual stream no privileged basis. Yet trained models have strongly basis-aligned structure. Dettmers et al. (2022) found systematic outlier dimensions with very large magnitude in transformers beyond a few billion parameters, which break naive 8-bit quantization. Kovaleva et al. (2021) showed that disabling a handful of outlier dimensions in BERT is disproportionately harmful. Elhage, Lasenby and Olah (2023) make the puzzle quantitative with a simple test. If the basis were arbitrary, each coordinate of the stream would look roughly Gaussian across tokens, with kurtosis near 3. Trained models show far heavier tails, while the same activations viewed through a fixed random rotation return to a kurtosis of almost exactly 3. The alignment is real and basis-specific. They rule out LayerNorm and finite floating-point precision as its source (a model made exactly rotation-invariant and then rotated loses almost nothing), and provisionally attribute it to the **optimizer**: Adam normalizes updates per coordinate, which is not rotation-equivariant, so training breaks a symmetry that the architecture preserves.

**Massive activations and sinks.** Sun et al. (2024) find a few activations up to orders of magnitude larger than the rest, at fixed dimensions and specific tokens (often the first token or delimiters). They act like **biases**: nearly constant across inputs, and essential to performance. They are tied to **attention sinks** (Xiao et al., 2024), tokens that absorb attention mass when a head has nothing useful to attend to. Bondarenko, Nagel and Blankevoort (2023) trace outliers to heads that learn a **no-op** by attending to low-information tokens, which requires extreme logits. Clipped softmax or gated attention lets heads do nothing cheaply, and the outliers largely vanish.

## 5. Depth, norm growth, and redundancy

If successive updates are roughly uncorrelated with norm $\sigma$, then

$$
\|x_\ell\|^2 \approx \|x_0\|^2 + \ell\,\sigma^2, \qquad \frac{\|F_\ell\|}{\|x_\ell\|} \sim \frac{1}{\sqrt{\ell}} .
$$

Later layers therefore change the stream by a smaller **relative** amount. In Pre-LN transformers, each block sees a normalized input but writes un-normalized output into a growing stream, which Xiong et al. (2020) link to well-behaved gradients at initialization (no warm-up needed) compared with Post-LN. Two empirical results fit this picture: Gromov et al. (2024) prune a large fraction of the deepest layers with little loss after brief healing, and Lad, Lee, Gurnee and Tegmark (2024) find that deleting or swapping adjacent middle layers leaves much of the model's performance intact, which suggests broad stages of inference rather than strictly sequential computation.

## 6. Reading the channel

If the stream carries a running prediction, we can decode it at any layer.

- **Logit lens.** Apply the unembedding directly: $\mathrm{softmax}(W_U\,\mathrm{LN}(x_\ell))$. This works surprisingly well in GPT-2, poorly in some other families.
- **Tuned lens.** Belrose et al. (2023) train an affine translator $A_\ell$ per layer to minimize $\mathrm{KL}(p_L \,\|\, \mathrm{softmax}(W_U\,\mathrm{LN}(A_\ell x_\ell)))$. This corrects for basis drift between layers and gives more reliable intermediate predictions.
- **Parameters in vocabulary space.** Geva et al. (2021) view MLPs as key-value memories whose values are directions in the stream. Geva et al. (2022) show that MLP updates promote interpretable sets of tokens when projected through $W_U$. Dar et al. (2023) project the parameters themselves into embedding space.

All three assume that the stream's geometry is shared across layers, which is exactly what the additive architecture encourages.

## 7. Comparison of tools

| Tool | What it reads | Needs training | Main assumption | Main failure mode |
|---|---|---|---|---|
| Virtual weights / composition scores | parameters | no | linear paths dominate | LayerNorm and softmax nonlinearity |
| Logit lens | activations | no | same basis at all layers | basis drift in early layers |
| Tuned lens | activations | yes, per layer | an affine map per layer suffices | can impose structure that is not there |
| Low-rank subspace analysis (SVD of heads) | parameters and activations | no | channels are low-rank | superposed channels overlap |
| Ablation and patching | activations | no | components are separable | compensation by other paths |

## 8. Limitations and open questions

- **Nonlinear routing.** Virtual weights describe linear communication. Attention patterns depend on the stream content, so routing itself is data-dependent, and the linear picture describes only one step of a loop.
- **Capacity accounting.** We lack a quantitative account of how much information the stream carries at each layer, in bits, and how it is divided between tasks.
- **Basis from the optimizer.** If Adam creates the privileged basis, rotation-equivariant optimizers should change outlier structure and quantization behaviour. The trade-offs for training speed are not well mapped.
- **Self-repair.** When a component is ablated, others often compensate through alternative paths, which complicates causal claims about any single channel.

## Further reading

- Elhage et al. (2021) for the full formalism of reads, writes and composition.
- Merullo, Eickhoff and Pavlick (2024) for a worked example of a low-rank channel.
- Day 3 of this series (superposition and sparse autoencoders), which supplies the feature directions that travel on this channel.

## References

1. He, K., Zhang, X., Ren, S., Sun, J. (2016). Deep Residual Learning for Image Recognition. *CVPR 2016*. arXiv:1512.03385.
2. Veit, A., Wilber, M., Belongie, S. (2016). Residual Networks Behave Like Ensembles of Relatively Shallow Networks. *NeurIPS 2016*. arXiv:1605.06431.
3. Vaswani, A., Shazeer, N., Parmar, N., et al. (2017). Attention Is All You Need. *NeurIPS 2017*. arXiv:1706.03762.
4. Xiong, R., Yang, Y., He, D., et al. (2020). On Layer Normalization in the Transformer Architecture. *ICML 2020*. arXiv:2002.04745.
5. Elhage, N., Nanda, N., Olsson, C., et al. (2021). A Mathematical Framework for Transformer Circuits. *Transformer Circuits Thread*. https://transformer-circuits.pub/2021/framework/index.html
6. Geva, M., Schuster, R., Berant, J., Levy, O. (2021). Transformer Feed-Forward Layers Are Key-Value Memories. *EMNLP 2021*. arXiv:2012.14913.
7. Kovaleva, O., Kulshreshtha, S., Rogers, A., Rumshisky, A. (2021). BERT Busters: Outlier Dimensions that Disrupt Transformers. *Findings of ACL 2021*. arXiv:2105.06990.
8. Geva, M., Caciularu, A., Wang, K. R., Goldberg, Y. (2022). Transformer Feed-Forward Layers Build Predictions by Promoting Concepts in the Vocabulary Space. *EMNLP 2022*. arXiv:2203.14680.
9. Dettmers, T., Lewis, M., Belkada, Y., Zettlemoyer, L. (2022). LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale. *NeurIPS 2022*. arXiv:2208.07339.
10. Dar, G., Geva, M., Gupta, A., Berant, J. (2023). Analyzing Transformers in Embedding Space. *ACL 2023*. arXiv:2209.02535.
11. Elhage, N., Lasenby, R., Olah, C. (2023). Privileged Bases in the Transformer Residual Stream. *Transformer Circuits Thread*. https://transformer-circuits.pub/2023/privileged-basis/index.html
12. Belrose, N., Ostrovsky, I., McKinney, L., et al. (2023). Eliciting Latent Predictions from Transformers with the Tuned Lens. arXiv:2303.08112.
13. Bondarenko, Y., Nagel, M., Blankevoort, T. (2023). Quantizable Transformers: Removing Outliers by Helping Attention Heads Do Nothing. *NeurIPS 2023*. arXiv:2306.12929.
14. Xiao, G., Tian, Y., Chen, B., Han, S., Lewis, M. (2024). Efficient Streaming Language Models with Attention Sinks. *ICLR 2024*. arXiv:2309.17453.
15. Sun, M., Chen, X., Kolter, J. Z., Liu, Z. (2024). Massive Activations in Large Language Models. *COLM 2024*. arXiv:2402.17762.
16. Gromov, A., Tirumala, K., Shapourian, H., Glorioso, P., Roberts, D. A. (2024). The Unreasonable Ineffectiveness of the Deeper Layers. arXiv:2403.17887.
17. Lad, V., Lee, J. H., Gurnee, W., Tegmark, M. (2024). The Remarkable Robustness of LLMs: Stages of Inference? arXiv:2406.19384.
18. Merullo, J., Eickhoff, C., Pavlick, E. (2024). Talking Heads: Understanding Inter-layer Communication in Transformer Language Models. *NeurIPS 2024*. arXiv:2406.09519.
