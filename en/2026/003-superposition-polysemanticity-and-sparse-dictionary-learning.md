---
canonical: https://mohammadnasser.com/en/daily/superposition-polysemanticity-and-sparse-dictionary-learning
license: CC-BY-4.0
author: Naser Sadrmanesh
day: 3
date: 2026-12-10
lang: en
slug: superposition-polysemanticity-and-sparse-dictionary-learning
track: AI
level: Research
title: "Superposition, Polysemanticity and Sparse Dictionary Learning"
tldr: "Neural networks represent more features than they have dimensions by storing sparse features as nearly orthogonal directions, accepting a small interference cost. This superposition explains polysemantic neurons and is predicted by a simple toy model with a sharp phase transition in feature sparsity. Sparse autoencoders (SAEs) try to invert it by learning an overcomplete sparse dictionary of activations; TopK and JumpReLU variants fix much of the L1 shrinkage problem and follow clean scaling laws. But feature absorption, non-linear features, and weak results against linear-probe baselines show that SAE features are a useful lens, not yet a ground truth."
tags: [mechanistic-interpretability, superposition, sparse-autoencoders, dictionary-learning]
---

> Originally published at [https://mohammadnasser.com/en/daily/superposition-polysemanticity-and-sparse-dictionary-learning](https://mohammadnasser.com/en/daily/superposition-polysemanticity-and-sparse-dictionary-learning) · License: CC BY 4.0

## TL;DR

Networks represent more features than they have dimensions by storing sparse features as nearly orthogonal directions and paying a small interference cost. This **superposition** explains polysemantic neurons and is predicted by a simple toy model with a sharp phase transition in feature sparsity. **Sparse autoencoders** (SAEs) try to invert it by learning an overcomplete sparse dictionary over activations. TopK and JumpReLU variants remove much of the L1 shrinkage problem and follow clean scaling laws. Feature absorption, non-linear features and weak results against linear-probe baselines show that SAE features are a useful lens, not yet a ground truth.

## 1. Problem statement

Mechanistic interpretability would be easy if each neuron encoded one human-interpretable variable. Empirically, most neurons in language models are **polysemantic**: a single unit fires for unrelated contexts (for example, academic citations, Korean text and HTTP headers). Two hypotheses compete:

1. **Privileged basis failure**: the model's features are linear directions, but not aligned with neurons, so a rotation would fix it.
2. **Superposition**: the model represents $n$ features in $m < n$ dimensions, so *no* basis is monosemantic.

The second hypothesis is the stronger claim, and it determines which tools can work. If superposition is real, interpretability needs an **overcomplete** decomposition, which is what sparse dictionary learning provides.

## 2. Formal setting: the linear representation hypothesis

Let $h \in \mathbb{R}^m$ be an activation vector (residual stream or MLP output). The **linear representation hypothesis** asserts

$$
h \approx \sum_{i=1}^{n} a_i(x)\, d_i, \qquad \|d_i\|_2 = 1,\quad a_i(x) \ge 0,
$$

where $d_i$ are feature directions, $a_i$ are feature activations that are **sparse** across inputs ($\Pr[a_i(x) > 0] \ll 1$), and possibly $n \gg m$. Superposition is the regime $n > m$, where the $d_i$ cannot be orthogonal and reading out feature $j$ with $d_j^\top h$ incurs **interference** $\sum_{i\ne j} a_i\, d_j^\top d_i$.

## 3. Why superposition is cheap: geometry

Two classic results explain why $n \gg m$ is affordable when features are sparse.

**Near-orthogonality.** By the Johnson-Lindenstrauss lemma and its corollaries, $\mathbb{R}^m$ contains $\exp(\Theta(\varepsilon^2 m))$ unit vectors with pairwise $|d_i^\top d_j| \le \varepsilon$. For $m = 4096$ and $\varepsilon = 0.1$ this is astronomically more than $m$.

**Sparse recovery.** Compressed sensing (Donoho, 2006) shows that a $k$-sparse vector in $\mathbb{R}^n$ can be recovered from $O(k \log(n/k))$ random linear measurements. The network does not run a full $\ell_1$ decoder, only a linear map followed by a non-linearity, so recovery is approximate, but the scaling intuition carries over: the cost of superposition grows with how many features are *simultaneously* active, not with how many exist.

## 4. The toy model and its phase diagram

Elhage et al. (2022) study a minimal model. Input $x \in [0,1]^n$ has independent features, each zero with probability $S$ (sparsity) and otherwise uniform. Each feature has importance $I_i$. The model compresses and reconstructs:

$$
h = W x \in \mathbb{R}^m, \qquad \hat{x} = \mathrm{ReLU}(W^\top h + b), \qquad \mathcal{L} = \mathbb{E}_x \sum_i I_i (x_i - \hat{x}_i)^2 ,
$$

with $W \in \mathbb{R}^{m\times n}$, $m < n$. Main findings:

- **Linear models do not superpose.** Without the ReLU, the optimum is PCA on the top-$m$ features (by importance), and the rest are dropped.
- **Sparsity triggers superposition.** With the ReLU, as $S \to 1$ more features are stored, with negative biases filtering interference. The ReLU makes small positive interference harmless when it is pushed below zero.
- **Sharp transitions.** For two features in one dimension, the phase diagram over (relative importance of the extra feature, sparsity) has three regions: the extra feature is dropped, it takes the only dimension for itself, or both features share it antipodally ($d_2 = -d_1$). Boundaries are sharp, like a first-order phase transition.
- **Geometry.** Features organize into regular structures (antipodal pairs, triangles, pentagons and tetrahedra), measured by the **feature dimensionality**

$$
D_i = \frac{\|W_i\|^2}{\sum_j \big(\hat{W}_i^\top W_j\big)^2},
$$

  which sticks at values such as $1$ (a dedicated dimension), $\tfrac{3}{4}$ (tetrahedra), $\tfrac{2}{3}$ (triangles), $\tfrac{1}{2}$ (antipodal pairs) and $\tfrac{2}{5}$ (pentagons) as sparsity varies, moving between them in discrete jumps.

The toy model also shows **computation in superposition** (for example $|x|$ computed on superposed inputs) and a link to adversarial vulnerability, since superposed directions provide cheap perturbation directions.

## 5. Sparse autoencoders as dictionary learning

If activations are sparse combinations of an overcomplete dictionary, recovering the dictionary is a **sparse coding** problem (Olshausen and Field, 1997). The modern SAE parameterization is

$$
f(h) = \sigma\big(W_{\text{enc}}(h - b_{\text{dec}}) + b_{\text{enc}}\big) \in \mathbb{R}^{n}, \qquad \hat{h} = W_{\text{dec}} f(h) + b_{\text{dec}},
$$

trained with

$$
\mathcal{L}(h) = \|h - \hat{h}\|_2^2 + \lambda \sum_{i} f_i(h)\, \|W_{\text{dec},i}\|_2 ,
$$

where $n$ is typically $8\times$ to $256\times$ larger than $m$, and the decoder-norm factor prevents the model from shrinking activations while growing decoder columns. Bricken et al. (2023) applied this to a one-layer transformer and found largely monosemantic features; Cunningham et al. (2024) showed the same on Pythia and that SAE features are more interpretable than neurons, PCA or ICA directions under automated scoring. Templeton et al. (2024) scaled SAEs to tens of millions of features on a production-scale model and showed that features can be used for steering.

```python
class SAE(nn.Module):
    def __init__(self, m, n, k):
        super().__init__()
        self.enc = nn.Linear(m, n); self.dec = nn.Linear(n, m); self.k = k
    def forward(self, h):
        z = self.enc(h - self.dec.bias)
        top = torch.topk(z, self.k, dim=-1)                 # TopK activation
        f = torch.zeros_like(z).scatter(-1, top.indices, F.relu(top.values))
        return self.dec(f), f
```

## 6. Variants and the shrinkage problem

The $\ell_1$ penalty is a convex proxy for $\ell_0$, and it **shrinks** active features toward zero, biasing reconstruction. Three fixes dominate:

- **TopK SAEs** (Gao et al., 2024) keep exactly the $k$ largest pre-activations, which sets $\ell_0 = k$ directly, removes shrinkage, and makes the sparsity level a hyperparameter instead of an emergent property of $\lambda$. Gao et al. report clean power-law scaling of reconstruction MSE in the number of latents $n$ and in $k$, and introduce techniques that keep **dead latents** rare at scale.
- **Gated SAEs** (Rajamanoharan et al., 2024a) separate "which features fire" from "how strongly", applying the sparsity penalty only to the gating path.
- **JumpReLU SAEs** (Rajamanoharan et al., 2024b) use $\sigma(z) = z\cdot \mathbb{1}[z > \theta]$ with learned per-feature thresholds $\theta$, train an $\ell_0$ penalty directly with straight-through estimators, and improve the reconstruction-sparsity frontier.

Evaluation uses several quantities at once: $\ell_0$; fraction of variance unexplained; **downstream loss**, meaning the increase in next-token cross-entropy when $\hat{h}$ is spliced in for $h$; automated interpretability scores; and task-based metrics. SAEBench (Karvonen et al., 2025) shows that these metrics often disagree, and that gains on the reconstruction-sparsity frontier do not reliably translate into better downstream interpretability.

## 7. Using features: circuits and steering

Marks et al. (2025) build **sparse feature circuits**: they replace activations at several layers with SAE features and use attribution patching to find small causal subgraphs explaining a behaviour. They then edit those circuits, for example removing features tied to a spurious gender signal in a classifier. This is the strongest current evidence that SAE features are causally meaningful, not just correlated with inputs.

## 8. Limitations

- **Feature splitting and absorption.** Larger dictionaries split a feature into finer ones. Chanin et al. (2024) document **absorption**: a general feature (for example "starts with S") fails to fire on tokens where a more specific feature (for example "the token 'short'") has absorbed its direction. Sparsity rewards this, so the dictionary is not a faithful list of the model's variables.
- **Non-linear and multi-dimensional features.** Engels et al. (2025) find irreducible multi-dimensional features, for example circular representations of days of the week and months used for modular arithmetic. A dictionary of 1-D directions can only tile them.
- **Practical usefulness.** Kantamneni et al. (2025) compare SAE-based probes against strong linear-probe baselines across many tasks and settings (data scarcity, class imbalance, label noise, covariate shift) and find that SAEs rarely give a consistent advantage.
- **Reconstruction error is not small.** Splicing in SAE reconstructions still raises loss noticeably, so a part of the model's computation lives in the residual error, outside any explained feature.
- **Identifiability.** Dictionary learning is not unique without strong assumptions, so different seeds and sizes produce overlapping but non-identical dictionaries. There is no accepted notion of the "true" features against which to measure recovery.

## 9. Open questions

1. Is there a canonical feature set, or is the decomposition inherently scale-dependent (a "feature hierarchy")?
2. Can sparsity objectives be replaced by objectives aligned with the model's own computation, for example by training dictionaries to preserve downstream behaviour rather than reconstruction?
3. What is the right theory of computation *in* superposition, beyond storage? How many superposed features can an MLP of width $m$ compute with, and at what error?
4. How should interpretability methods be evaluated when ground truth is unavailable? Toy models with planted features help, but they do not show absorption and multi-dimensional structure at realistic scale.

## Further reading

- Day 1 of this series, *Induction Heads and the Mechanistic Origin of In-Context Learning*, for the circuit formalism that SAEs aim to extend to MLPs.
- The causal interpretability arc later in the series (activation patching, attribution patching, the linear representation hypothesis).

## References

1. Johnson, W. B., Lindenstrauss, J. (1984). Extensions of Lipschitz Mappings into a Hilbert Space. *Contemporary Mathematics*, 26, 189–206.
2. Olshausen, B. A., Field, D. J. (1997). Sparse Coding with an Overcomplete Basis Set: A Strategy Employed by V1? *Vision Research*, 37(23), 3311–3325.
3. Donoho, D. L. (2006). Compressed Sensing. *IEEE Transactions on Information Theory*, 52(4), 1289–1306.
4. Elhage, N., Hume, T., Olsson, C., et al. (2022). Toy Models of Superposition. *Transformer Circuits Thread*. arXiv:2209.10652.
5. Bricken, T., Templeton, A., Batson, J., et al. (2023). Towards Monosemanticity: Decomposing Language Models with Dictionary Learning. *Transformer Circuits Thread*. https://transformer-circuits.pub/2023/monosemantic-features
6. Cunningham, H., Ewart, A., Riggs, L., Huben, R., Sharkey, L. (2024). Sparse Autoencoders Find Highly Interpretable Features in Language Models. *ICLR 2024*. arXiv:2309.08600.
7. Templeton, A., Conerly, T., Marcus, J., et al. (2024). Scaling Monosemanticity: Extracting Interpretable Features from Claude 3 Sonnet. *Transformer Circuits Thread*. https://transformer-circuits.pub/2024/scaling-monosemanticity
8. Gao, L., Dupré la Tour, T., Tillman, H., Goh, G., et al. (2024). Scaling and Evaluating Sparse Autoencoders. arXiv:2406.04093.
9. Rajamanoharan, S., Conmy, A., Smith, L., Lieberum, T., et al. (2024a). Improving Dictionary Learning with Gated Sparse Autoencoders. arXiv:2404.16014.
10. Rajamanoharan, S., Lieberum, T., Sonnerat, N., Conmy, A., et al. (2024b). Jumping Ahead: Improving Reconstruction Fidelity with JumpReLU Sparse Autoencoders. arXiv:2407.14435.
11. Chanin, D., Wilken-Smith, J., Dulka, T., Bhatnagar, H., et al. (2024). A is for Absorption: Studying Feature Splitting and Absorption in Sparse Autoencoders. arXiv:2409.14507.
12. Marks, S., Rager, C., Michaud, E. J., Belinkov, Y., Bau, D., Mueller, A. (2025). Sparse Feature Circuits: Discovering and Editing Interpretable Causal Graphs in Language Models. *ICLR 2025*. arXiv:2403.19647.
13. Engels, J., Michaud, E. J., Liao, I., Gurnee, W., Tegmark, M. (2025). Not All Language Model Features Are One-Dimensionally Linear. *ICLR 2025*. arXiv:2405.14860.
14. Kantamneni, S., Engels, J., Rajamanoharan, S., Tegmark, M., Nanda, N. (2025). Are Sparse Autoencoders Useful? A Case Study in Sparse Probing. arXiv:2502.16681.
15. Karvonen, A., Rager, C., Lin, J., Tigges, C., et al. (2025). SAEBench: A Comprehensive Benchmark for Sparse Autoencoders in Language Model Interpretability. arXiv:2503.09532.
