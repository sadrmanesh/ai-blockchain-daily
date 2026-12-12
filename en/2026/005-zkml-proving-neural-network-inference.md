---
canonical: https://mohammadnasser.com/en/daily/zkml-proving-neural-network-inference
license: CC-BY-4.0
author: Naser Sadrmanesh
day: 5
date: 2026-12-12
lang: en
slug: zkml-proving-neural-network-inference
track: Intersection
level: Research
title: "zkML: Proving Neural Network Inference"
tldr: "zkML lets a prover convince anyone that y = f_W(x) for a committed model W without revealing W. The hard part is not cryptography but arithmetization: neural networks live in floating point and nonlinearities, while proof systems live in a prime field. Quantized integer inference maps cleanly to field arithmetic, sum-check makes matrix products cost linear rather than cubic prover work, and lookup arguments tame ReLU, rescaling and softmax. Prover cost is still several orders of magnitude above native inference, and what is proven is the quantized model, not the float one."
tags: [zero-knowledge, zkml, snark, verifiable-computation, quantization]
---

> Originally published at [https://mohammadnasser.com/en/daily/zkml-proving-neural-network-inference](https://mohammadnasser.com/en/daily/zkml-proving-neural-network-inference) · License: CC BY 4.0

## TL;DR

zkML lets a prover convince anyone that $y = f_W(x)$ for a committed model $W$, without revealing $W$. The hard part is not the cryptography but the **arithmetization**: neural networks are written in floating point and full of nonlinearities, while proof systems work over a prime field $\mathbb{F}_p$. Quantized integer inference maps cleanly onto field arithmetic. Sum-check protocols make matrix products cost the prover time linear in the size of the matrices rather than in the number of multiplications, and lookup arguments handle ReLU, rescaling and softmax. Prover cost is still several orders of magnitude above native inference, and what is proven is the **quantized** model, not the float model that was trained.

## 1. Problem statement

A model owner holds weights $W$ and publishes a commitment $c = \mathsf{Com}(W; \rho)$. For an input $x$, it wants to output $y$ together with a proof $\pi$ for the NP relation

$$
\mathcal{R} = \{ ((c, x, y);\ (W, \rho)) \ :\ c = \mathsf{Com}(W;\rho)\ \wedge\ y = f_W(x) \}.
$$

We want a **zkSNARK** for $\mathcal{R}$: completeness, knowledge soundness (a prover who convinces the verifier "knows" a valid $(W,\rho)$), zero knowledge (the proof reveals nothing about $W$ beyond $y$), and succinctness (proof size and verification time polylogarithmic in $|f|$, or constant).

Variants change what is hidden: a private input $x$ with public weights (private inference on a public model), or private weights with public inputs (model IP protection, the case above). The central difficulty is the same: **express $f_W$ as a small arithmetic circuit over $\mathbb{F}_p$**.

## 2. From floats to field elements

**Affine quantization.** Following Jacob et al. (2018), a real tensor is represented as $r \approx s\,(q - z)$, where $q$ is a $b$-bit integer, $s>0$ is a real scale and $z$ is an integer zero point. A dense layer $r_y = W_r r_x$ becomes

$$
q_{y,i} = z_y + \mathrm{round}\!\Big( M \sum_{j=1}^{k} (q_{W,ij} - z_W)(q_{x,j} - z_x) \Big), \qquad M = \frac{s_W s_x}{s_y}.
$$

The inner sum is an **integer** accumulator. $M$ is written as $M_0 \cdot 2^{-e}$ with integer $M_0$, so requantization is a multiplication followed by a right shift and rounding.

**Field embedding.** Encode a signed integer $a$ as $a \bmod p$. The accumulator for a length-$k$ dot product of $b$-bit values satisfies $|\mathrm{acc}| \le k\,2^{2b}$. Correctness requires no wraparound:

$$
2\,k\,2^{2b} < p \quad\Longleftrightarrow\quad \log_2 p > 2b + \log_2 k + 1 .
$$

With $b = 8$ and $k = 4096$ this needs about 30 bits, so a 254-bit field has room to spare. ZEN (Feng et al., 2021) exploits that slack by **packing** several small products into one field element.

**Non-native operations.** Three kinds of operation are not field multiplications:

- **Rescaling** (the shift by $e$ bits) needs a proof that $q = \lfloor a / 2^e \rfloor$, that is, $a = 2^e q + t$ with $0 \le t < 2^e$. That is a **range check**.
- **ReLU** needs a comparison $a \ge 0$, again a range check.
- **Softmax, GELU, exp** are transcendental. They are approximated by tables or polynomials.

A naive range check by bit decomposition costs $b$ constraints per value. **Lookup arguments** (plookup, Gabizon and Williamson, 2020) prove that every element of a witness column belongs to a fixed table $T$ at a cost of roughly $O(1)$ per lookup plus $O(|T|)$ for the table. For 8- or 16-bit activations this turns every nonlinearity into a table lookup, which is why modern zkML systems are lookup-centric.

## 3. Matrix multiplication with sum-check

A dense layer $C = AB$ with $A \in \mathbb{F}^{m\times k}$ and $B \in \mathbb{F}^{k\times n}$ costs $mkn$ multiplication gates in a generic circuit. Thaler (2013) showed how to do much better with the **sum-check protocol** (Lund, Fortnow, Karloff and Nisan, 1992).

Index rows, inner dimension and columns by bit strings $i \in \{0,1\}^{\log m}$, $j \in \{0,1\}^{\log k}$, $l \in \{0,1\}^{\log n}$, and let $\tilde A, \tilde B, \tilde C$ be the **multilinear extensions**: the unique polynomials of degree at most 1 in each variable that agree with the matrices on the Boolean cube. Then for all field points $(r_1, r_2)$,

$$
\tilde C(r_1, r_2) = \sum_{j \in \{0,1\}^{\log k}} \tilde A(r_1, j)\, \tilde B(j, r_2).
$$

This holds because both sides are multilinear in $(r_1, r_2)$ and agree on the cube. The verifier picks random $(r_1, r_2)$, and the parties run sum-check on the polynomial $g(j) = \tilde A(r_1, j)\tilde B(j, r_2)$, which has degree 2 in each of its $\log k$ variables. In round $t$ the prover sends a univariate quadratic $g_t(X)$, the verifier checks $g_t(0) + g_t(1)$ against the previous claim and replies with a random challenge. By the Schwartz-Zippel lemma the soundness error is at most

$$
\varepsilon \le \frac{2 \log_2 k}{|\mathbb{F}|},
$$

negligible for a 254-bit field. At the end the verifier needs only $\tilde A(r_1, r^*)$ and $\tilde B(r^*, r_2)$, which are opened from polynomial commitments. The prover's work is $O(mk + kn)$ field operations once $C$ is known, instead of $O(mkn)$ constraints. The multiplication itself still runs natively, but it is outside the proof.

This is the idea behind SafetyNets (Ghodsi et al., 2017), which used interactive proofs with quadratic activations, and zkCNN (Liu, Xie and Zhang, 2021), which added a sum-check for FFT-based convolution on top of a GKR-style protocol (Goldwasser, Kalai and Rothblum, 2015) for layered circuits.

## 4. Prover cost model

For a circuit with $N$ gates, a PLONK-style prover (Gabizon et al., 2019) does $O(N \log N)$ field operations for FFTs plus multi-scalar multiplications (MSMs) of size $O(N)$ for commitments. For a network with $P$ parameters and per-token FLOP count $\approx 2P$,

$$
T_{\text{prove}} \approx \alpha \cdot N \log N + \beta \cdot \mathrm{MSM}(N), \qquad N \approx c_{\text{lin}} \cdot P + c_{\text{nl}} \cdot A,
$$

where $A$ is the number of activations that need range checks or lookups. Two levers matter:

1. **$c_{\text{lin}}$**: with plain constraints, every multiplication costs at least one gate. With sum-check for matrix products, the linear layers cost about the size of the tensors, not the FLOP count.
2. **$c_{\text{nl}}$**: with bit decomposition, about $b$ gates per activation. With lookups, about one.

Recursive and folding schemes such as Nova (Kothapalli, Setty and Tzialla, 2022) fit models with repeated blocks well: each transformer block becomes one step of incremental computation, and the prover folds instances instead of proving one monolithic circuit. The cost per step is dominated by MSMs of the size of the step's witness.

**A worked estimate.** Take one $4096 \times 4096$ projection applied to a sequence of $n = 1024$ tokens, so $m = k = 4096$. A generic circuit pays $mkn \approx 1.7 \times 10^{10}$ multiplication gates for this single layer. Sum-check pays about $mk + kn + mn \approx 1.7\times 10^{7} + 2 \times 4.2 \times 10^{6} \approx 2.5 \times 10^{7}$ field operations, a reduction of roughly $700\times$. The gain comes entirely from the batch dimension: for a single token ($n = 1$), matrix-vector work is already linear in the matrix size and sum-check saves nothing. This is one reason why proving a long prompt in one batch is far cheaper per token than proving autoregressive decoding step by step, and why decoding remains the hard case for LLM-scale zkML.

## 5. The system landscape

| System | Backend | Key idea | Hides | Notes |
|---|---|---|---|---|
| SafetyNets (2017) | interactive proof | sum-check for linear layers, quadratic activations | nothing (soundness only) | changes the model to fit the proof |
| zkCNN (2021) | GKR + polynomial commitments | sum-check for FFT convolution | weights | fast prover for CNNs |
| ZEN (2021) | Groth16 | quantization-aware encoding, packing | weights or input | R1CS; large proving keys |
| Mystique (2021) | VOLE-based interactive ZK | conversions between arithmetic, Boolean and committed values | weights and input | interactive, very fast prover |
| Kang et al. (2022) | halo2 (PLONKish) | lookups for nonlinearities | weights | first ImageNet-scale SNARK |
| ZKML (Chen et al., 2024) | halo2 | optimizing compiler for circuit layout | weights | GPT-2-sized models |
| zkLLM (Sun et al., 2024) | sum-check + lookups on GPU | tlookup for tensor nonlinearities, zkAttn for softmax | weights | LLM-scale parameter counts |

The trend is clear: from general-purpose SNARKs with bit decomposition, toward sum-check for linear algebra and lookups for everything else, implemented on GPUs. A survey by Peng et al. (2025) classifies over a hundred papers along these axes.

## 6. What exactly is proven

A zkML proof establishes that the committed **quantized** network, run with a specified integer semantics, maps $x$ to $y$. It does **not** establish:

- that the quantized model matches the float model that was evaluated in a paper. The gap is $\|f^{\text{float}}_W(x) - f^{\text{int}}_W(x)\|$, which can be large for outlier-heavy activations;
- that $W$ was trained on any particular data, or trained at all (that needs a proof of training, far more expensive);
- that the model is good. South et al. (2024) address this with **verifiable evaluation**: a proof that the committed model achieves stated accuracy or fairness metrics on a public test set, packaged as an attestation.

There is also an information-theoretic caveat. Zero knowledge hides $W$ given the proof, but $y$ itself leaks information. A user who can query many inputs can mount model extraction attacks regardless of the proof system.

## 7. On-chain verification

For blockchains, the binding constraint is the verifier. Groth16 (Groth, 2016) has constant-size proofs (three group elements) and verification with a few pairings, which is cheap in an EVM precompile, but it needs a circuit-specific trusted setup. PLONK uses a universal setup with slightly larger proofs. STARKs (Ben-Sasson et al., 2018) need no trusted setup and are plausibly post-quantum, but their proofs are tens to hundreds of kilobytes. The common architecture is a fast transparent prover for the model, then recursive compression into a Groth16 proof for on-chain verification. Applications include oracles that attest to a model's output, on-chain games and agents whose policy is a committed network, and audits of model-serving providers.

## 8. Limitations and open problems

- **Nonlinearity cost.** Softmax and layer normalization over long sequences dominate prover time in transformers. Better arithmetizations of attention are an active area.
- **Floating-point semantics.** Proving IEEE-754 inference exactly is expensive. Most systems redefine the model as integer, which moves the trust question to the quantization step.
- **Proofs of training.** Proving SGD is orders of magnitude harder than proving inference, because the circuit grows with dataset size and number of steps.
- **Memory.** Prover memory, not time, often limits the model size. Streaming provers and folding help but do not remove the problem.
- **Composability with privacy.** Combining zkML with private inputs, private weights and multi-party settings (for example, the model owner and the data owner are different parties) is still mostly ad hoc.

## Further reading

- Thaler, *Proofs, Arguments, and Zero-Knowledge* (2022), chapters on sum-check and GKR, for full derivations.
- Kang et al. (2022) and Chen et al. (2024) for end-to-end engineering details on halo2.
- Day 3 of this series on superposition explains why activation outliers, and therefore quantization error, are structural features of large models.

## References

1. Lund, C., Fortnow, L., Karloff, H., Nisan, N. (1992). Algebraic Methods for Interactive Proof Systems. *Journal of the ACM*, 39(4), 859–868. doi:10.1145/146585.146605
2. Thaler, J. (2013). Time-Optimal Interactive Proofs for Circuit Evaluation. *CRYPTO 2013*. arXiv:1304.3812.
3. Goldwasser, S., Kalai, Y. T., Rothblum, G. N. (2015). Delegating Computation: Interactive Proofs for Muggles. *Journal of the ACM*, 62(4). doi:10.1145/2699436
4. Groth, J. (2016). On the Size of Pairing-Based Non-interactive Arguments. *EUROCRYPT 2016*. doi:10.1007/978-3-662-49896-5_11
5. Ghodsi, Z., Gu, T., Garg, S. (2017). SafetyNets: Verifiable Execution of Deep Neural Networks on an Untrusted Cloud. *NeurIPS 2017*. arXiv:1706.10268.
6. Jacob, B., Kligys, S., Chen, B., et al. (2018). Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference. *CVPR 2018*. arXiv:1712.05877.
7. Ben-Sasson, E., Bentov, I., Horesh, Y., Riabzev, M. (2018). Scalable, Transparent, and Post-Quantum Secure Computational Integrity. IACR ePrint 2018/046. https://eprint.iacr.org/2018/046
8. Gabizon, A., Williamson, Z. J., Ciobotaru, O. (2019). PLONK: Permutations over Lagrange-bases for Oecumenical Noninteractive Arguments of Knowledge. IACR ePrint 2019/953. https://eprint.iacr.org/2019/953
9. Gabizon, A., Williamson, Z. J. (2020). plookup: A Simplified Polynomial Protocol for Lookup Tables. IACR ePrint 2020/315. https://eprint.iacr.org/2020/315
10. Feng, B., Qin, L., Zhang, Z., Ding, Y., Chu, S. (2021). ZEN: An Optimizing Compiler for Verifiable, Zero-Knowledge Neural Network Inferences. IACR ePrint 2021/087. https://eprint.iacr.org/2021/087
11. Weng, C., Yang, K., Xie, X., Katz, J., Wang, X. (2021). Mystique: Efficient Conversions for Zero-Knowledge Proofs with Applications to Machine Learning. *USENIX Security 2021*. IACR ePrint 2021/730. https://eprint.iacr.org/2021/730
12. Liu, T., Xie, X., Zhang, Y. (2021). zkCNN: Zero Knowledge Proofs for Convolutional Neural Network Predictions and Accuracy. *ACM CCS 2021*. doi:10.1145/3460120.3485379
13. Kothapalli, A., Setty, S., Tzialla, I. (2022). Nova: Recursive Zero-Knowledge Arguments from Folding Schemes. *CRYPTO 2022*. doi:10.1007/978-3-031-15985-5_13
14. Kang, D., Hashimoto, T., Stoica, I., Sun, Y. (2022). Scaling up Trustless DNN Inference with Zero-Knowledge Proofs. arXiv:2210.08674.
15. Chen, B.-J., Waiwitlikhit, S., Stoica, I., Kang, D. (2024). ZKML: An Optimizing System for ML Inference in Zero-Knowledge Proofs. *EuroSys 2024*. doi:10.1145/3627703.3650088
16. Sun, H., Li, J., Zhang, H. (2024). zkLLM: Zero Knowledge Proofs for Large Language Models. *ACM CCS 2024*. arXiv:2404.16109.
17. South, T., Camuto, A., Jain, S., et al. (2024). Verifiable Evaluations of Machine Learning Models Using zkSNARKs. arXiv:2402.02675.
18. Peng, Z., Zhao, C., Wang, T., et al. (2025). A Survey of Zero-Knowledge Proof Based Verifiable Machine Learning. arXiv:2502.18535.
