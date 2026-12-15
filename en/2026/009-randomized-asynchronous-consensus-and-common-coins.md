---
canonical: https://mohammadnasser.com/en/daily/randomized-asynchronous-consensus-and-common-coins
license: CC-BY-4.0
author: Naser Sadrmanesh
day: 9
date: 2026-12-16
lang: en
slug: randomized-asynchronous-consensus-and-common-coins
track: Blockchain
level: Research
title: "Randomized Asynchronous Consensus and Common Coins"
tldr: "FLP rules out deterministic asynchronous consensus, but not randomized consensus that terminates with probability 1. Ben-Or's 1983 protocol uses private coins and needs exponentially many rounds in expectation when f is linear in n. A common coin, which gives every honest process the same unpredictable bit, cuts this to an expected constant, and a unique threshold signature on the round number is the standard way to build one. The Mostefaoui-Moumen-Raynal protocol reaches O(n^2) messages per round and O(1) expected rounds with t < n/3, and asynchronous blockchains such as HoneyBadgerBFT and Dumbo are built on such binary agreement."
tags: [consensus, asynchronous, randomized-algorithms, threshold-cryptography, bft]
---

> Originally published at [https://mohammadnasser.com/en/daily/randomized-asynchronous-consensus-and-common-coins](https://mohammadnasser.com/en/daily/randomized-asynchronous-consensus-and-common-coins) · License: CC BY 4.0

## TL;DR

FLP (day 2) rules out **deterministic** asynchronous consensus, but not **randomized** consensus that terminates with probability 1. Ben-Or's 1983 protocol uses private coins and needs exponentially many rounds in expectation when $f$ is linear in $n$. A **common coin**, which gives every honest process the same unpredictable bit, cuts this to an expected constant, and a unique threshold signature on the round number is the standard way to build one. The Mostéfaoui-Moumen-Raynal protocol reaches $O(n^2)$ messages per round and $O(1)$ expected rounds with $t < n/3$ and no signatures except inside the coin. Asynchronous BFT systems such as HoneyBadgerBFT and Dumbo are built on this kind of binary agreement.

## 1. Problem statement

There are $n$ processes connected by reliable authenticated channels in a fully **asynchronous** network: messages between correct processes are eventually delivered, but the adversary controls all delays and the order of delivery. Up to $f$ processes are Byzantine. Each process has a binary input. We want:

- **Agreement**: no two correct processes decide differently.
- **Validity**: if all correct processes start with $v$, every correct decision is $v$.
- **Probabilistic termination**: every correct process decides with probability 1.

Agreement and validity must hold in **every** execution. Only termination is probabilistic. That is exactly the gap FLP leaves open: the non-terminating executions still exist, but they have probability zero.

The adversary model matters. We assume an **adaptive** scheduler that sees all message contents (except private coin values not yet used) and chooses delivery order, but cannot predict coin outcomes before they are revealed.

## 2. Ben-Or's protocol with private coins

We give the crash-fault version with $f < n/2$, which shows the structure. Each process holds an estimate $x$, and each round $r$ has two phases.

1. **Report.** Broadcast $(\textsc{report}, r, x)$ and wait for $n-f$ reports. If more than $n/2$ carry the same $v$, broadcast $(\textsc{propose}, r, v)$, otherwise $(\textsc{propose}, r, \bot)$.
2. **Propose.** Wait for $n-f$ proposals. If at least $f+1$ carry the same $v \neq \bot$, **decide** $v$. If at least one carries $v \neq \bot$, set $x \leftarrow v$. Otherwise set $x$ to a fresh **local coin flip**.

**Agreement.** Two different values cannot both be proposed in round $r$: each needs more than $n/2$ reports, two such sets intersect, and every process sends one report per round. If some process decides $v$ in round $r$, it saw $f+1$ proposals for $v$. Any other process waits for $n-f$ proposals, and $(n-f) + (f+1) > n$, so it sees at least one proposal for $v$ and adopts $v$. All processes start round $r+1$ with $v$, and validity of the next round forces a decision on $v$.

**Termination and its cost.** In a round where no value is proposed, all processes flip coins. With probability at least $2^{-n}$ all coins agree, after which the next round decides. So the expected number of rounds is at most $2^{n}$. Ben-Or also shows that when $f = O(\sqrt{n})$, the expected number of rounds is constant, because a large majority for one value is likely by chance. The Byzantine version needs $n > 5f$ and adjusted thresholds.

Bracha (1987) improved resilience to the optimal $n \ge 3f+1$ by building the protocol on **reliable broadcast**, which prevents Byzantine processes from sending different values to different processes:

- On $\textsc{initial}(v)$ from the sender, send $\textsc{echo}(v)$.
- On $\lceil (n+f+1)/2 \rceil$ $\textsc{echo}(v)$ messages, or $f+1$ $\textsc{ready}(v)$ messages, send $\textsc{ready}(v)$ (once).
- On $2f+1$ $\textsc{ready}(v)$ messages, deliver $v$.

The $f+1$ amplification rule guarantees **totality**: if one correct process delivers, all do. But with private coins the expected round count is still exponential when $f = \Theta(n)$.

## 3. Common coins

The exponential cost comes from asking $n$ independent coins to agree. A **common coin** removes the problem.

**Definition.** A protocol $\mathsf{Coin}(r)$ is a $(1-\delta)$-common coin if (i) with probability at least $1-\delta$ every correct process that calls it obtains the same bit $s_r$; (ii) $s_r$ is uniform; (iii) **unpredictability**: no information about $s_r$ is available to the adversary until at least one correct process has invoked $\mathsf{Coin}(r)$.

Three constructions, in historical order:

- **Dealer-shared coins.** Rabin (1983) assumes a trusted dealer that distributes Shamir shares of a long sequence of random bits in advance. Reconstructing bit $r$ requires $f+1$ shares, so the adversary learns it only when correct processes release theirs. Expected rounds become constant.
- **Setup-free coins.** Canetti and Rabin (1993) build a common coin from asynchronous verifiable secret sharing with optimal resilience $n \ge 3f+1$ and no trusted dealer, with expected constant rounds but large polynomial communication.
- **Threshold cryptography.** Cachin, Kursawe and Shoup (2005) give a coin based on a threshold Diffie-Hellman construction in the random-oracle model, and practical asynchronous agreement built on it. The modern variant uses **unique threshold signatures** such as BLS (Boneh, Lynn and Shacham, 2004): with threshold $f+1$,

$$
s_r = H\big(\sigma_r\big) \bmod 2, \qquad \sigma_r = \mathsf{ThreshSign}_{sk}(\text{instance} \,\|\, r).
$$

Uniqueness means every correct process reconstructs the same $\sigma_r$ from any $f+1$ valid shares, so the coin is perfectly common. Unforgeability means the adversary, holding at most $f$ shares, cannot compute $\sigma_r$ before a correct process releases its share. The price is a **setup**: a trusted dealer or a distributed key generation.

## 4. Binary agreement in expected constant rounds

Mostéfaoui, Moumen and Raynal (2015) give a signature-free binary agreement for $t < n/3$ with $O(n^2)$ messages per round and $O(1)$ expected rounds, given a common coin. Its building block is **binary-value broadcast** (BV-broadcast):

- To BV-broadcast $v$, send $\textsc{bval}(v)$ to all.
- On $\textsc{bval}(v)$ from $f+1$ distinct processes, send $\textsc{bval}(v)$ if not done yet.
- On $\textsc{bval}(v)$ from $2f+1$ distinct processes, add $v$ to the local set $\mathit{bin\_values}$.

Every value in a correct process's $\mathit{bin\_values}$ was BV-broadcast by some correct process (it needs $f+1$ support, so at least one is correct), and a value that enters one correct $\mathit{bin\_values}$ eventually enters all of them.

**Round $r$ with estimate $\mathit{est}$:**

1. BV-broadcast $\mathit{est}$ and wait until $\mathit{bin\_values} \neq \emptyset$.
2. Broadcast $\textsc{aux}(w)$ for some $w \in \mathit{bin\_values}$. Wait for $n-f$ $\textsc{aux}$ messages from distinct processes whose values all lie in $\mathit{bin\_values}$, and let $\mathit{vals}$ be the set of those values.
3. $s \leftarrow \mathsf{Coin}(r)$.
4. If $\mathit{vals} = \{v\}$: set $\mathit{est} \leftarrow v$, and decide $v$ if $v = s$. Otherwise ($\mathit{vals} = \{0,1\}$), set $\mathit{est} \leftarrow s$.

**Lemma (singletons agree).** If correct processes $p$ and $q$ end round $r$ with $\mathit{vals}_p = \{v\}$ and $\mathit{vals}_q = \{v'\}$, then $v = v'$.

*Proof.* Their $\textsc{aux}$ sets have size $n-f$ each and intersect in at least $n - 2f \ge f+1$ processes, so at least one correct process is in both. A correct process sends one $\textsc{aux}$ per round. $\square$

**Expected rounds.** In any round, either no correct process has a singleton, and then all correct processes set $\mathit{est} = s$ and converge, or all singletons equal some $v$ that is fixed before the coin is revealed, in which case all correct processes converge if $s = v$, which has probability $1/2$. Once all correct processes hold the same estimate $v$, the other value can never enter a correct $\mathit{bin\_values}$ (it lacks $f+1$ support), so every later round has $\mathit{vals} = \{v\}$, and the processes decide in the first round where $s = v$. Each phase takes an expected two rounds, so the expected number of rounds is about four.

The phrase "fixed before the coin is revealed" hides a subtlety. Crain (2020) notes that the termination argument of the perfect-coin version relies on a fair scheduler, and gives variants that terminate without that assumption, with fewer broadcasts per round. The lesson is the same as for view changes on day 7: in asynchronous protocols, liveness arguments are where informal proofs most often fail.

## 5. Lower bounds and optimality

Randomization does not make consensus free. Attiya and Censor (2008) prove that the total step complexity of randomized consensus in asynchronous shared memory is $\Theta(n^2)$, by improving both the lower and the upper bounds. Aspnes (2003) surveys how the achievable cost depends on the adversary: weaker adversaries, which cannot see coin flips or the internal state of processes, allow much cheaper shared coins. For message passing with Byzantine faults, $O(n^2)$ messages per round is a natural floor for all-to-all protocols, and the Dolev-Reischuk intuition from day 4 explains why going below it needs committees and assumptions about message erasure.

## 6. From binary agreement to blockchains

Binary agreement decides one bit. A blockchain needs to agree on a **set of transactions**. The standard reduction is **asynchronous common subset** (ACS):

- **HoneyBadgerBFT** (Miller et al., 2016): every node reliably broadcasts its batch, and $n$ parallel binary agreements decide which batches to include. Threshold encryption hides batch contents until the set is fixed, so the adversary cannot censor selectively. Waiting for $n$ binary agreements costs expected $O(\log n)$ rounds, the expected maximum of $n$ geometric variables.
- **Dumbo** (Guo et al., 2020) reduces the number of binary agreement instances to a constant, which greatly improves latency in practice.
- **Validated agreement.** Abraham, Malkhi and Spiegelman (2019) give asynchronous validated Byzantine agreement with expected $O(1)$ time and expected $O(n^2)$ words, which is asymptotically optimal and directly yields multi-valued agreement with an external validity predicate.
- **Hybrid designs.** Ditto (Gelashvili et al., 2022) runs a fast partially synchronous path and falls back to an asynchronous protocol when the network misbehaves, getting most of the latency of the first and the robustness of the second.

## 7. Comparison

| Protocol | Resilience | Coin | Expected rounds | Messages per round | Setup |
|---|---|---|---|---|---|
| Ben-Or (1983) | crash $f < n/2$; Byzantine $f < n/5$ | private | $2^{O(n)}$; $O(1)$ if $f = O(\sqrt n)$ | $O(n^2)$ | none |
| Bracha (1987) | $f < n/3$ | private | exponential | $O(n^2)$ per broadcast | none |
| Rabin (1983) | constant fraction of $n$ | dealer-shared | $O(1)$ | $O(n^2)$ | trusted dealer |
| Canetti-Rabin (1993) | $f < n/3$ | AVSS-based | $O(1)$ | large polynomial | none |
| Cachin-Kursawe-Shoup (2005) | $f < n/3$ | threshold crypto | $O(1)$ | $O(n^2)$ | dealer or DKG |
| Mostéfaoui-Moumen-Raynal (2015) | $f < n/3$ | any common coin | $O(1)$ | $O(n^2)$ | that of the coin |

## 8. Limitations and open questions

- **Setup cost.** Threshold coins need a distributed key generation, which is expensive in asynchrony and must be rerun when the validator set changes. Efficient asynchronous DKG is an active topic.
- **Expected versus tail latency.** "Expected constant rounds" still allows a geometric tail. For ACS with $n$ parallel instances, the maximum matters, and engineering effort goes into removing that $\log n$ factor.
- **Adaptive corruption.** Coins based on threshold signatures are secure against adaptive corruption only under additional assumptions, and fully adaptive security is costly.
- **Post-quantum coins.** BLS and Diffie-Hellman constructions are not quantum-safe. Practical post-quantum unique threshold signatures are still missing.

## Further reading

- Aspnes (2003) for a survey of randomized consensus and the role of the adversary.
- Cachin, Kursawe and Shoup (2005) for the threshold-cryptography toolbox behind practical asynchronous BFT.
- Day 2 (FLP) and day 4 (lower bounds) of this series.

## References

1. Ben-Or, M. (1983). Another Advantage of Free Choice: Completely Asynchronous Agreement Protocols. *PODC 1983*, 27–30. doi:10.1145/800221.806707
2. Rabin, M. O. (1983). Randomized Byzantine Generals. *FOCS 1983*, 403–409. doi:10.1109/SFCS.1983.48
3. Fischer, M. J., Lynch, N. A., Paterson, M. S. (1985). Impossibility of Distributed Consensus with One Faulty Process. *Journal of the ACM*, 32(2), 374–382. doi:10.1145/3149.214121
4. Bracha, G. (1987). Asynchronous Byzantine Agreement Protocols. *Information and Computation*, 75(2), 130–143. doi:10.1016/0890-5401(87)90054-X
5. Canetti, R., Rabin, T. (1993). Fast Asynchronous Byzantine Agreement with Optimal Resilience. *STOC 1993*. doi:10.1145/167088.167105
6. Aspnes, J. (2003). Randomized Protocols for Asynchronous Consensus. *Distributed Computing*, 16, 165–175. doi:10.1007/s00446-002-0081-5
7. Boneh, D., Lynn, B., Shacham, H. (2004). Short Signatures from the Weil Pairing. *Journal of Cryptology*, 17(4), 297–319. doi:10.1007/s00145-004-0314-9
8. Cachin, C., Kursawe, K., Shoup, V. (2005). Random Oracles in Constantinople: Practical Asynchronous Byzantine Agreement Using Cryptography. *Journal of Cryptology*, 18(3), 219–246. doi:10.1007/s00145-005-0318-0
9. Attiya, H., Censor, K. (2008). Tight Bounds for Asynchronous Randomized Consensus. *Journal of the ACM*, 55(5). doi:10.1145/1411509.1411510
10. Mostéfaoui, A., Moumen, H., Raynal, M. (2015). Signature-Free Asynchronous Binary Byzantine Consensus with t < n/3, O(n²) Messages, and O(1) Expected Time. *Journal of the ACM*, 62(4). doi:10.1145/2785953
11. Miller, A., Xia, Y., Croman, K., Shi, E., Song, D. (2016). The Honey Badger of BFT Protocols. *ACM CCS 2016*. doi:10.1145/2976749.2978399
12. Abraham, I., Malkhi, D., Spiegelman, A. (2019). Asymptotically Optimal Validated Asynchronous Byzantine Agreement. *PODC 2019*. doi:10.1145/3293611.3331612
13. Crain, T. (2020). Two More Algorithms for Randomized Signature-Free Asynchronous Binary Byzantine Consensus with t < n/3 and O(n²) Messages and O(1) Round Expected Termination. arXiv:2002.08765.
14. Guo, B., Lu, Z., Tang, Q., Xu, J., Zhang, Z. (2020). Dumbo: Faster Asynchronous BFT Protocols. *ACM CCS 2020*. doi:10.1145/3372297.3417262
15. Gelashvili, R., Kokoris-Kogias, L., Sonnino, A., Spiegelman, A., Xiang, Z. (2022). Jolteon and Ditto: Network-Adaptive Efficient Consensus with Asynchronous Fallback. *Financial Cryptography 2022*. arXiv:2106.10362.
