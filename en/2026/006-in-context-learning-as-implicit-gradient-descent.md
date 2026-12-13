---
canonical: https://mohammadnasser.com/en/daily/in-context-learning-as-implicit-gradient-descent
license: CC-BY-4.0
author: Naser Sadrmanesh
day: 6
date: 2026-12-13
lang: en
slug: in-context-learning-as-implicit-gradient-descent
track: AI
level: Research
title: "In-Context Learning as Implicit Gradient Descent"
tldr: "A single layer of linear self-attention can compute exactly one step of gradient descent on a least-squares loss defined by the prompt, and stacking layers gives more steps. For one-layer linear attention trained on Gaussian regression, that construction is not just possible but optimal, and gradient flow finds it. The analogy is precise in this toy world and much weaker elsewhere: deeper transformers behave more like second-order methods, the 'dual form' of attention makes any linear attention look like gradient descent, and in real pretrained LLMs the evidence for a GD mechanism is thin."
tags: [in-context-learning, transformers, meta-learning, optimization, theory]
---

> Originally published at [https://mohammadnasser.com/en/daily/in-context-learning-as-implicit-gradient-descent](https://mohammadnasser.com/en/daily/in-context-learning-as-implicit-gradient-descent) · License: CC BY 4.0

## TL;DR

A single layer of **linear self-attention** (LSA) can compute exactly one step of gradient descent (GD) on a least-squares loss defined by the prompt, and stacking $k$ layers yields $k$ steps (von Oswald et al., 2023). For one-layer LSA trained on Gaussian linear regression, this construction is not merely possible: it is the global optimum of the pretraining loss (Mahankali, Hashimoto and Ma, 2024; Ahn et al., 2023), and gradient flow converges to it (Zhang, Frei and Bartlett, 2024). The analogy is exact in this toy world and much weaker outside it. Deeper transformers converge like second-order methods (Fu et al., 2024), the "dual form" of attention makes every linear attention look like GD, and in pretrained LLMs the evidence for a GD mechanism is thin (Shen et al., 2024; Deutch et al., 2024).

## 1. Problem statement

A prompt contains $N$ labelled examples and a query:

$$
Z = \big( (x_1, y_1), \dots, (x_N, y_N), x_q \big), \qquad x_i \in \mathbb{R}^d,\ y_i = w_\star^\top x_i + \epsilon_i .
$$

Each prompt draws a fresh task $w_\star \sim \mathcal{N}(0, I_d)$. A transformer $T_\theta$ is pretrained to minimize $\mathbb{E}\,[(T_\theta(Z) - y_q)^2]$ over random tasks and prompts (Garg et al., 2022). At test time it predicts well on **new** tasks without any weight update. The question: **what algorithm does the forward pass implement?** One hypothesis, which we analyse here, is that it runs gradient descent on the in-context loss

$$
L_Z(w) = \frac{1}{2N} \sum_{i=1}^{N} (w^\top x_i - y_i)^2 .
$$

## 2. Linear self-attention

Embed each example as a token $e_i = (x_i, y_i) \in \mathbb{R}^{d+1}$ and the query as $e_q = (x_q, 0)$. One LSA layer with residual connection updates every token $e_j$ by

$$
e_j \leftarrow e_j + \frac{1}{N} \sum_{i=1}^{N} W_{V} e_i \,\big( e_i^\top W_{KQ}\, e_j \big),
$$

where $W_{KQ} = W_K^\top W_Q$ and there is no softmax. Following the convention of von Oswald et al., the prediction is read from the last coordinate of the query token, with a sign flip.

## 3. The construction: one layer equals one GD step

One GD step from $w_0 = 0$ with step size $\eta$ gives

$$
\nabla L_Z(0) = -\frac{1}{N}\sum_i y_i x_i, \qquad w_1 = \frac{\eta}{N}\sum_i y_i x_i, \qquad \hat y_{\text{GD}} = w_1^\top x_q = \frac{\eta}{N}\sum_i y_i\, x_i^\top x_q .
$$

Now set

$$
W_{KQ} = \begin{pmatrix} I_d & 0 \\ 0 & 0 \end{pmatrix}, \qquad W_V = \begin{pmatrix} 0 & 0 \\ 0 & -\eta \end{pmatrix}.
$$

Then $e_i^\top W_{KQ} e_j = x_i^\top x_j$ and $W_V e_i = (0, -\eta y_i)$, so the $x$-part of each token is unchanged and the $y$-coordinate is updated by

$$
y_j \leftarrow y_j - \frac{\eta}{N}\sum_i y_i\, x_i^\top x_j = y_j - w_1^\top x_j .
$$

For the query, whose label slot starts at 0, the slot becomes $-w_1^\top x_q = -\hat y_{\text{GD}}$. Flipping the sign gives exactly the one-step GD prediction.

**More layers, more steps.** The update also turns every context label into a **residual** $r_j = y_j - w_1^\top x_j$. The next layer, with the same weights, computes $\frac{\eta}{N}\sum_i r_i x_i = -\eta \nabla L_Z(w_1)$, so it adds a second GD step, and the query slot accumulates $-w_2^\top x_q$. By induction, $k$ layers implement $k$ steps of GD with step size $\eta$. With a general $W_{KQ}$ block $\Gamma$ instead of $I_d$, each step is **preconditioned GD**, $w_{t+1} = w_t - \eta\,\Gamma \nabla L_Z(w_t)$. This construction is an existence result. The next question is whether training finds it.

## 4. Optimality: what training actually finds

**Theorem (Mahankali et al., 2024; Ahn et al., 2023).** For one-layer LSA on the regression task above with $x \sim \mathcal{N}(0, \Sigma)$, the global minimizer of the pretraining loss implements one step of preconditioned GD, with a preconditioner determined by $\Sigma$ and $N$.

Zhang, Frei and Bartlett (2024) prove that gradient flow from a suitable initialization converges to this minimizer, with prediction

$$
\hat y = x_q^\top\, \Gamma^\star \Big(\frac{1}{N}\sum_i y_i x_i\Big), \qquad \Gamma^\star = \Big( \big(1 + \tfrac{1}{N}\big)\Sigma + \tfrac{\operatorname{tr}(\Sigma)}{N} I_d \Big)^{-1}.
$$

**Derivation in the isotropic case.** We can recover $\Gamma^\star$ for $\Sigma = I_d$ and noiseless labels directly. Restrict to $\Gamma = \gamma I$ and write $\hat\Sigma = \frac{1}{N}\sum_i x_i x_i^\top$, so $\hat y = \gamma\, x_q^\top \hat\Sigma\, w_\star$. With $w_\star$ and $x_q$ independent standard Gaussians,

$$
R(\gamma) = \mathbb{E}\big[(x_q^\top(\gamma\hat\Sigma - I)w_\star)^2\big] = \mathbb{E}\operatorname{tr}\big((\gamma \hat\Sigma - I)^2\big) = \gamma^2\, \mathbb{E}\operatorname{tr}(\hat\Sigma^2) - 2\gamma d + d .
$$

For Gaussian data, $\mathbb{E}[x x^\top x x^\top] = (d+2) I$, and the cross terms $i \ne j$ contribute $I$, so

$$
\mathbb{E}[\hat\Sigma^2] = \frac{N(d+2) + N(N-1)}{N^2} I = \Big(1 + \frac{d+1}{N}\Big) I .
$$

Minimizing the quadratic gives

$$
\gamma^\star = \frac{N}{N + d + 1}, \qquad R(\gamma^\star) = \frac{d\,(d+1)}{N + d + 1},
$$

which matches $\Gamma^\star$ above with $\Sigma = I$. Note the **shrinkage** $\gamma^\star < 1$: with few examples, the empirical covariance is noisy and the optimal step is damped.

**The gap to optimal estimation.** For noiseless data with $N \ge d$, ordinary least squares recovers $w_\star$ exactly and has zero risk, while the optimal one-step predictor still has risk $d(d+1)/(N+d+1)$, about $d/2$ at $N = d$. One step of GD is optimal **for the architecture**, not for the problem. This is the first crack in the analogy: whatever larger transformers do to approach least squares, it is not "one GD step per layer" with a small number of layers.

## 5. Deeper models: GD, Newton, or something else?

Garg et al. (2022) showed that trained transformers match least squares on in-context linear regression, and Akyürek et al. (2023) found that, depending on depth and width, the predictions move from GD-like to ridge-regression-like to OLS-like. Two more precise accounts compete:

- **Preconditioned GD per layer.** Ahn et al. (2023) prove that for multi-layer LSA, certain critical points of the training loss implement preconditioned GD, with preconditioners that adapt to the data covariance.
- **Second-order methods.** Fu et al. (2024) compare layer-wise predictions of trained transformers with iterations of GD and of **iterative Newton** for the matrix inverse. The transformer's error falls at a rate close to Newton's method, exponentially faster than GD, and each middle layer corresponds to roughly three Newton iterations. Transformers also succeed on ill-conditioned problems where GD struggles.

von Oswald et al. (2023b) go further and describe **mesa-optimization**: trained transformers contain a "mesa-layer" that solves a least-squares problem within the layer rather than taking a single gradient step. Bai et al. (2023) show that transformers can implement several such algorithms and **select** among them in context, which makes "the" algorithm of ICL an ill-posed notion.

## 6. Where the analogy breaks

**The dual form is almost a tautology.** Linear attention without softmax satisfies

$$
\sum_i v_i\,(k_i^\top q) = \Big(\sum_i v_i k_i^\top\Big) q = \Delta W\, q .
$$

A linear layer $W$ trained by one GD step on inputs $k_i$ with output-error signals $v_i$ receives exactly the update $\Delta W = \sum_i v_i k_i^\top$ (up to step size and sign). This is the fast-weight view of Schlag, Irie and Schmidhuber (2021), and Dai et al. (2023) use it to argue that GPT-style models perform implicit fine-tuning. But the identity holds for **any** linear attention, including random weights. It says nothing unless the $v_i$ are shown to be error signals of a meaningful loss. Deutch et al. (2024) make the point empirically: even untrained models reach ICL-GD similarity scores comparable to trained ones, even though they do not perform ICL.

**Softmax and real data.** The constructions rely on linear attention, Gaussian inputs, and training on a regression objective. Shen et al. (2024) list how these assumptions differ from emergent ICL in pretrained language models, and find that in LLaMA-7B, ICL and GD fine-tuning respond differently to the order of demonstrations and disagree on several behavioural metrics.

**Task diversity and Bayesian accounts.** Raventós et al. (2023) show a task-diversity threshold. Below it, the transformer behaves like the Bayesian estimator for the finite set of pretraining tasks: it does not learn an algorithm at all, it retrieves. Above it, its behaviour approaches ridge regression with a Gaussian prior over all tasks. Xie et al. (2022) model ICL as implicit Bayesian inference over latent concepts. Both accounts predict behaviour that "GD on the prompt" does not.

## 7. Comparison of accounts

| Account | Where it is exact | Prediction it makes | Main evidence | Main weakness |
|---|---|---|---|---|
| One GD step per layer | 1-layer LSA, Gaussian regression | risk $d(d+1)/(N+d+1)$ in the isotropic case | optimality and convergence proofs | far from least squares when $N \ge d$ |
| Preconditioned GD | multi-layer LSA | covariance-adapted steps | critical-point analysis | linear attention only |
| Second-order (Newton-like) | trained deep transformers on regression | error decays like Newton iterations | layer-wise probing | empirical, synthetic tasks |
| Bayesian inference | pretraining with latent concepts | prior-dependent behaviour, task-diversity threshold | synthetic mixtures, scaling studies | silent on mechanism |
| Implicit fine-tuning (dual form) | any linear attention | attention = weight update | similarity scores in LLMs | holds for random weights too |

## 8. Limitations and open questions

- **Softmax attention.** Exact correspondences mostly need linear attention. How far softmax heads can approximate these algorithms, and with what depth, is only partly understood.
- **From regression to language.** Natural-language ICL involves retrieval, format induction and copying (day 1 of this series), not only function fitting. A unified account that covers both induction-head behaviour and regression-style ICL is missing.
- **Identifiability.** Several algorithms produce nearly identical predictions on Gaussian data. Distinguishing them requires adversarially designed prompts (ill-conditioned or out-of-distribution), and studies rarely agree on the test set.
- **Training dynamics.** Why and when does a trained network move from one algorithm to another during training? Day 10 of this series looks at one striking case: ICL that appears and then disappears.

## 9. Practical takeaways

- When a paper reports "ICL-GD similarity" in a pretrained LLM, check the baselines. An untrained or shuffled model with the same architecture is the minimum control, because the dual-form identity guarantees nonzero similarity.
- For synthetic studies, report risk against the right reference: one-step GD, ridge with the optimal regularizer, and OLS. A model that beats one-step GD is not thereby "doing GD better"; it may be doing something else.
- Depth matters more than width for algorithmic ICL on regression. If a small model plateaus at the one-step risk $d(d+1)/(N+d+1)$, that is the architecture's limit, not a data problem.
- Prompt order sensitivity is a cheap diagnostic. GD on a sum of losses is invariant to example order, while real LLMs often are not, which is direct evidence against a pure GD mechanism.

## Further reading

- von Oswald et al. (2023) for the construction and its multi-layer extension; Zhang, Frei and Bartlett (2024) for the cleanest convergence analysis.
- Fu et al. (2024) for the case against first-order explanations.
- Day 1 of this series (induction heads) for the mechanistic account of ICL in language models.

## References

1. Brown, T. B., Mann, B., Ryder, N., et al. (2020). Language Models are Few-Shot Learners. *NeurIPS 2020*. arXiv:2005.14165.
2. Schlag, I., Irie, K., Schmidhuber, J. (2021). Linear Transformers Are Secretly Fast Weight Programmers. *ICML 2021*. arXiv:2102.11174.
3. Xie, S. M., Raghunathan, A., Liang, P., Ma, T. (2022). An Explanation of In-context Learning as Implicit Bayesian Inference. *ICLR 2022*. arXiv:2111.02080.
4. Garg, S., Tsipras, D., Liang, P., Valiant, G. (2022). What Can Transformers Learn In-Context? A Case Study of Simple Function Classes. *NeurIPS 2022*. arXiv:2208.01066.
5. Akyürek, E., Schuurmans, D., Andreas, J., Ma, T., Zhou, D. (2023). What Learning Algorithm Is In-Context Learning? Investigations with Linear Models. *ICLR 2023*. arXiv:2211.15661.
6. von Oswald, J., Niklasson, E., Randazzo, E., Sacramento, J., Mordvintsev, A., Zhmoginov, A., Vladymyrov, M. (2023). Transformers Learn In-Context by Gradient Descent. *ICML 2023*. arXiv:2212.07677.
7. von Oswald, J., Schlegel, M., Meulemans, A., et al. (2023b). Uncovering Mesa-Optimization Algorithms in Transformers. arXiv:2309.05858.
8. Dai, D., Sun, Y., Dong, L., Hao, Y., Ma, S., Sui, Z., Wei, F. (2023). Why Can GPT Learn In-Context? Language Models Implicitly Perform Gradient Descent as Meta-Optimizers. *Findings of ACL 2023*. arXiv:2212.10559.
9. Ahn, K., Cheng, X., Daneshmand, H., Sra, S. (2023). Transformers Learn to Implement Preconditioned Gradient Descent for In-Context Learning. *NeurIPS 2023*. arXiv:2306.00297.
10. Bai, Y., Chen, F., Wang, H., Xiong, C., Mei, S. (2023). Transformers as Statisticians: Provable In-Context Learning with In-Context Algorithm Selection. *NeurIPS 2023*. arXiv:2306.04637.
11. Raventós, A., Paul, M., Chen, F., Ganguli, S. (2023). Pretraining Task Diversity and the Emergence of Non-Bayesian In-Context Learning for Regression. *NeurIPS 2023*. arXiv:2306.15063.
12. Zhang, R., Frei, S., Bartlett, P. L. (2024). Trained Transformers Learn Linear Models In-Context. *JMLR*, 25. arXiv:2306.09927.
13. Mahankali, A., Hashimoto, T. B., Ma, T. (2024). One Step of Gradient Descent is Provably the Optimal In-Context Learner with One Layer of Linear Self-Attention. *ICLR 2024*. arXiv:2307.03576.
14. Fu, D., Chen, T.-Q., Jia, R., Sharan, V. (2024). Transformers Learn to Achieve Second-Order Convergence Rates for In-Context Linear Regression. *NeurIPS 2024*. arXiv:2310.17086.
15. Shen, L., Mishra, A., Khashabi, D. (2024). Do Pretrained Transformers Learn In-Context by Gradient Descent? *ICML 2024*. arXiv:2310.08540.
16. Deutch, G., Magar, N., Bar Natan, T., Dar, G. (2024). In-context Learning and Gradient Descent Revisited. *NAACL 2024*. arXiv:2311.07772.
