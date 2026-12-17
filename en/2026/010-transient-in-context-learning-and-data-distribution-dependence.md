---
canonical: https://mohammadnasser.com/en/daily/transient-in-context-learning-and-data-distribution-dependence
license: CC-BY-4.0
author: Naser Sadrmanesh
day: 10
date: 2026-12-17
lang: en
slug: transient-in-context-learning-and-data-distribution-dependence
track: AI
level: Frontier
title: "Transient In-Context Learning and Data-Distribution Dependence"
tldr: "Whether a transformer learns in context or in its weights depends on the training distribution. Burstiness, many rare classes and Zipfian frequencies favour in-context learning (ICL), and a Zipf exponent near 1 lets both strategies coexist. ICL is also often transient: it emerges, then fades as the network memorizes the same mappings in its weights, while training loss keeps falling. A simple frequency argument shows why: weight-based error on a Zipfian tail decays like T^(-(alpha-1)/alpha), so it eventually undercuts the fixed error of ICL. Recent mechanistic work explains transience as competition, and partly cooperation, between shared sub-circuits."
tags: [in-context-learning, training-dynamics, data-distribution, transformers, mechanistic-interpretability]
---

> Originally published at [https://mohammadnasser.com/en/daily/transient-in-context-learning-and-data-distribution-dependence](https://mohammadnasser.com/en/daily/transient-in-context-learning-and-data-distribution-dependence) · License: CC BY 4.0

## TL;DR

Whether a transformer learns **in context** (ICL) or **in its weights** (IWL) depends on the training distribution. Burstiness, many rare classes and Zipfian frequencies favour ICL, and a Zipf exponent near 1 lets both strategies coexist (Chan et al., 2022). ICL is also often **transient**: it emerges, then fades as the network memorizes the same mappings in its weights, all while training loss keeps falling (Singh et al., 2023). A simple frequency argument shows why: weight-based error on a Zipfian tail decays like $T^{-(\alpha-1)/\alpha}$, so it eventually undercuts the fixed error floor of ICL. Recent mechanistic work explains transience as competition, and partly cooperation, between shared sub-circuits (Singh et al., 2025), and shows that the relative learning speeds of these sub-circuits, rather than capacity limits, set the outcome (Nguyen and Reddy, 2024).

## 1. Problem statement

Consider few-shot classification sequences. There are $K$ classes with fixed labels $\ell(k)$. Each training sequence contains $N$ exemplar-label pairs followed by a query exemplar $x_q$ from class $k_q$, and the model must output $\ell(k_q)$. Two strategies both minimize training loss:

- **IWL**: map $x_q$ to $\ell(k_q)$ through weights, ignoring the context.
- **ICL**: find an exemplar of the same class in the context and copy its label, an induction-head-style operation (day 1 of this series).

They are separated at test time. An **ICL probe** uses held-out classes, or the training classes with permuted labels, so only the context can help. An **IWL probe** gives context that contains no exemplar of the query class.

The questions: which properties of the training distribution decide the strategy, and is the strategy that emerges stable under continued training?

## 2. Notation and the data levers

Let class frequencies follow a Zipf law with exponent $\alpha$:

$$
p(k) = \frac{k^{-\alpha}}{H_{K,\alpha}}, \qquad H_{K,\alpha} = \sum_{j=1}^{K} j^{-\alpha}.
$$

**Burstiness** $B$ is the number of context exemplars that share the query's class. Chan et al. (2022) identify three levers:

1. **Burstiness.** With $B = 0$, context is useless and only IWL can emerge. Bursty sequences make copying from context profitable.
2. **Many rare classes.** A large $K$, especially with many classes seen rarely, makes memorization slow and keeps ICL useful.
3. **Skewed frequencies.** With uniform frequencies, the two strategies traded off against each other in their experiments. With Zipfian frequencies around $\alpha = 1$, the same model performed well on both probes: head classes were memorized, and tail classes were handled in context.

They also found that these distributions elicited ICL in transformers but not in recurrent models of comparable size, a point we return to in section 6.

## 3. A frequency argument for the trade-off

The following stylized model is ours, not taken from the papers, but it captures the intuition behind their results. Assume a class is memorized once it has appeared $m$ times as a query, and ignore interference between classes. After $T$ training sequences, class $k$ has appeared about $T p(k)$ times, so the memorized classes are

$$
k \le k^\ast(T) = \Big( \frac{T}{m\,H_{K,\alpha}} \Big)^{1/\alpha}.
$$

IWL error on the training distribution is the mass of the unmemorized tail. For $\alpha > 1$ and $K \to \infty$,

$$
\varepsilon_{\text{IWL}}(T) = \sum_{k > k^\ast} p(k) \approx \frac{(k^\ast)^{1-\alpha}}{(\alpha-1) H_{\infty,\alpha}} \ \propto\ T^{-(\alpha-1)/\alpha}.
$$

ICL error, by contrast, does not depend on class frequency. Once the copying circuit exists, its error on bursty sequences is some floor $\varepsilon_{\text{ICL}} > 0$, set by imperfect matching of exemplars, noise and context length. Setting $\varepsilon_{\text{IWL}}(T^\ast) = \varepsilon_{\text{ICL}}$ gives a crossover time

$$
T^\ast = m\,H_{\infty,\alpha} \big( (\alpha-1) H_{\infty,\alpha}\, \varepsilon_{\text{ICL}} \big)^{-\alpha/(\alpha-1)} .
$$

Three predictions follow:

- For large $\alpha$ (a light tail), IWL catches up early, so there is little pressure toward ICL.
- As $\alpha \to 1^+$, $T^\ast$ diverges: the tail is so heavy that memorization never catches up within a realistic budget, and ICL stays useful. This is consistent with coexistence near $\alpha \approx 1$.
- A better ICL circuit (smaller $\varepsilon_{\text{ICL}}$) **delays** the crossover but does not remove it when $\alpha > 1$. Given enough training, a training set with a finite effective tail favours IWL.

The last point is the seed of transience.

## 4. Transience

Singh et al. (2023) train transformers on data where both strategies give correct answers. ICL first emerges, then disappears and gives way to IWL, **while training loss keeps decreasing**, which indicates an asymptotic preference for IWL. They observe this across model sizes and datasets, find that L2 regularization can make ICL more persistent, and present initial evidence that transience is driven by competition between ICL and IWL circuits.

**A gate model.** Chan, Chen, György and Schuurmans (2024) analyse a simplified model with a gate that chooses between an in-weight predictor and an in-context predictor, and use generalization-error and regret analysis to identify when each strategy emerges and when ICL disappears. A minimal version shows the mechanism. Let the output mix the two predictors with weight $g \in [0,1]$, and linearize the loss:

$$
\mathcal{L}(g, t) \approx g\,\varepsilon_{\text{ICL}} + (1-g)\,\varepsilon_{\text{IWL}}(t), \qquad \dot g \propto -\frac{\partial \mathcal{L}}{\partial g} = \varepsilon_{\text{IWL}}(t) - \varepsilon_{\text{ICL}} .
$$

Early in training, IWL error is high, so $g$ grows and ICL **emerges**. As memorization proceeds, $\varepsilon_{\text{IWL}}(t)$ falls below $\varepsilon_{\text{ICL}}$, the sign flips, and $g$ decays: ICL is **transient**. Weight decay acts on the memorization weights, whose norm must grow with the number of memorized classes, so it keeps $\varepsilon_{\text{IWL}}$ above a floor. If that floor exceeds $\varepsilon_{\text{ICL}}$, the sign never flips and ICL **persists**. This matches the L2 result qualitatively.

## 5. Mechanisms: competition and cooperation

The gate model treats the two strategies as separate modules. Mechanistic studies show that they are not.

- **Abrupt formation.** Reddy (2024) reproduces the data dependence of Chan et al. in a minimal attention-only network. ICL is driven by the abrupt emergence of an induction head, which then competes with IWL, and a two-parameter model of the induction head reproduces the full data-distribution dependence.
- **Learning speeds, not capacity.** Nguyen and Reddy (2024) show that the sub-circuits that memorize and those that generalize can be viewed as largely independent, and that the **relative rates** at which they learn explain the transition, rather than capacity constraints. They derive a memorization scaling law that sets the task-diversity threshold for generalization, and account for the long-tailed distribution of when ICL appears and for its transience.
- **Coopetition.** Singh et al. (2025) find that after ICL disappears, the asymptotic strategy is a hybrid they call **context-constrained in-weights learning** (CIWL). It competes with ICL and eventually replaces it, but the two share sub-circuits, so ICL cannot emerge quickly on its own: it is enabled by the slow development of CIWL. A minimal mathematical model reproduces these dynamics, and with it they identify a setup in which ICL is truly emergent and persistent.
- **Induction-head formation.** Singh et al. (2024) use activation clamping during training to show that multiple induction heads form additively and depend on specific earlier sub-circuits, which explains why their emergence is sudden.

## 6. Beyond classification

The same pattern, a general solution that appears and is then replaced by a specialized one, shows up in other settings:

- **Regression.** Raventós et al. (2023) find a task-diversity threshold for in-context linear regression. Carroll et al. (2025) describe the **transient ridge** phenomenon: at intermediate diversity, transformers first behave like ridge regression and then specialize to the training tasks, which they explain as an evolving trade-off between loss and model complexity, measured by the local learning coefficient.
- **Sequence modelling.** Park et al. (2024) train on finite mixtures of Markov chains and decompose behaviour into four algorithms (retrieval or inference, with unigram or bigram statistics) whose competition dynamics determine which dominates.
- **Language models.** Anand et al. (2024) study **structural** ICL on arbitrary novel tokens and find that it appears and then quickly disappears early in language-model pretraining. Building on active forgetting, they introduce methods that let in-context and in-weights solutions coexist.
- **Meta-learning.** Kirsch et al. (2022) characterize transitions between memorizing, generalizing and failing algorithms as model size and number of tasks vary, and show that general-purpose ICL is bottlenecked by accessible state size. That fits the transformer-versus-RNN gap observed by Chan et al.

## 7. Comparison

| Account | Unit of analysis | Explains emergence | Explains transience | Key lever |
|---|---|---|---|---|
| Data properties (Chan et al., 2022) | training distribution | yes | no | burstiness, $K$, Zipf $\alpha$ |
| Competition (Singh et al., 2023) | training trajectory | partly | yes | training length, L2 |
| Gate model (Chan et al., 2024) | two predictors and a gate | yes | yes | distribution, regret |
| Two-parameter induction head (Reddy, 2024) | minimal circuit | yes, abrupt | via competition | data statistics |
| Learning kinetics (Nguyen and Reddy, 2024) | independent sub-circuits | yes | yes | relative learning rates |
| Coopetition (Singh et al., 2025) | shared sub-circuits | yes, via CIWL | yes | data setup |

## 8. Limitations, implications and open problems

- **Over-training.** If ICL can fade with longer training, then compute-optimal recipes that train small models far beyond the usual token budget may trade away in-context ability. Monitoring ICL-style validation tasks during training is cheap insurance.
- **Natural language.** Language is bursty and roughly Zipfian with $\alpha \approx 1$, which by section 3 keeps ICL useful. Whether large-scale pretraining sits on the persistent side of the boundary, or only appears to because training stops early, is unknown.
- **Controlling the mix.** L2 regularization, active forgetting and distribution shaping all shift the balance. A principled objective for "how much in context versus in weights" is missing.
- **From toy to scale.** Most evidence comes from Omniglot-style classification, regression and Markov mixtures. Tracking ICL and IWL probes across the checkpoints of open large models is the obvious next step.

## 9. Practical takeaways

- Evaluate ICL and IWL with separate probes at every checkpoint, not only at the end. A single final number hides transience entirely.
- When building synthetic pretraining data, treat burstiness and the frequency exponent as first-class hyperparameters. Uniform class frequencies with few classes are the setting most likely to suppress ICL.
- If in-context ability matters downstream, weight decay and early stopping on ICL-style validation tasks are the cheapest known controls. Active forgetting of embeddings is a stronger intervention when novel tokens must be handled in context.
- Fine-tuning on narrow data can push a model toward the in-weights side of the trade-off. Re-check in-context performance after fine-tuning, especially for rare or new tokens.

## Further reading

- Singh et al. (2023) and Singh et al. (2025) as a pair: the phenomenon, then its mechanism.
- Nguyen and Reddy (2024) for a quantitative theory with testable scaling laws.
- Day 1 (induction heads) and day 6 (ICL as implicit gradient descent) of this series.

## References

1. Chan, S. C. Y., Santoro, A., Lampinen, A. K., Wang, J. X., Singh, A., Richemond, P. H., McClelland, J., Hill, F. (2022). Data Distributional Properties Drive Emergent In-Context Learning in Transformers. *NeurIPS 2022*. arXiv:2205.05055.
2. Olsson, C., Elhage, N., Nanda, N., et al. (2022). In-context Learning and Induction Heads. *Transformer Circuits Thread*. arXiv:2209.11895.
3. Kirsch, L., Harrison, J., Sohl-Dickstein, J., Metz, L. (2022). General-Purpose In-Context Learning by Meta-Learning Transformers. arXiv:2212.04458.
4. Raventós, A., Paul, M., Chen, F., Ganguli, S. (2023). Pretraining Task Diversity and the Emergence of Non-Bayesian In-Context Learning for Regression. *NeurIPS 2023*. arXiv:2306.15063.
5. Singh, A. K., Chan, S. C. Y., Moskovitz, T., Grant, E., Saxe, A. M., Hill, F. (2023). The Transient Nature of Emergent In-Context Learning in Transformers. *NeurIPS 2023*. arXiv:2311.08360.
6. Reddy, G. (2024). The Mechanistic Basis of Data Dependence and Abrupt Learning in an In-Context Classification Task. *ICLR 2024*. arXiv:2312.03002.
7. Singh, A. K., Moskovitz, T., Hill, F., Chan, S. C. Y., Saxe, A. M. (2024). What Needs to Go Right for an Induction Head? A Mechanistic Study of In-Context Learning Circuits and Their Formation. *ICML 2024*. arXiv:2404.07129.
8. Anand, S., Lepori, M. A., Merullo, J., Pavlick, E. (2024). Dual Process Learning: Controlling Use of In-Context vs. In-Weights Strategies with Weight Forgetting. arXiv:2406.00053.
9. Chan, B., Chen, X., György, A., Schuurmans, D. (2024). Toward Understanding In-context vs. In-weight Learning. arXiv:2410.23042.
10. Nguyen, A., Reddy, G. (2024). Differential Learning Kinetics Govern the Transition from Memorization to Generalization during In-Context Learning. arXiv:2412.00104.
11. Park, C. F., Lubana, E. S., Pres, I., Tanaka, H. (2024). Competition Dynamics Shape Algorithmic Phases of In-Context Learning. arXiv:2412.01003.
12. Carroll, L., Hoogland, J., Farrugia-Roberts, M., Murfet, D. (2025). Dynamics of Transient Structure in In-Context Linear Regression Transformers. arXiv:2501.17745.
13. Singh, A. K., Moskovitz, T., Dragutinovic, S., Hill, F., Chan, S. C. Y., Saxe, A. M. (2025). Strategy Coopetition Explains the Emergence and Transience of In-Context Learning. arXiv:2503.05631.
