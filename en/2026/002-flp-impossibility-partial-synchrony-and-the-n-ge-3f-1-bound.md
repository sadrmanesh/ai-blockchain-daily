---
canonical: https://mohammadnasser.com/en/daily/flp-impossibility-partial-synchrony-and-the-n-ge-3f-1-bound
license: CC-BY-4.0
author: Naser Sadrmanesh
day: 2
date: 2026-12-09
lang: en
slug: flp-impossibility-partial-synchrony-and-the-n-ge-3f-1-bound
track: Blockchain
level: Research
title: "FLP Impossibility, Partial Synchrony and the n ≥ 3f+1 Bound"
tldr: "No deterministic protocol solves consensus in a fully asynchronous network if even one process may crash (FLP, 1985). Every production BFT chain escapes this result by weakening one assumption: randomization (termination with probability 1), partial synchrony (safety always, liveness after an unknown Global Stabilization Time), or synchrony (Nakamoto-style probabilistic finality). Under partial synchrony with Byzantine faults, n ≥ 3f+1 is necessary and sufficient, and the proof is a one-line quorum-intersection argument. The same geometry explains accountable safety and the availability-finality dilemma that shapes Ethereum's Gasper."
tags: [consensus, bft, distributed-systems, impossibility]
---

> Originally published at [https://mohammadnasser.com/en/daily/flp-impossibility-partial-synchrony-and-the-n-ge-3f-1-bound](https://mohammadnasser.com/en/daily/flp-impossibility-partial-synchrony-and-the-n-ge-3f-1-bound) · License: CC BY 4.0

## TL;DR

No deterministic protocol solves consensus in a fully asynchronous network if even a single process may crash (Fischer, Lynch and Paterson, 1985). Every production BFT chain escapes this by weakening one assumption: **randomization** (termination with probability 1), **partial synchrony** (safety always, liveness after an unknown Global Stabilization Time), or **synchrony** (Nakamoto-style probabilistic finality). Under partial synchrony with Byzantine faults, $n \ge 3f+1$ is both necessary and sufficient, and the core of the proof is a quorum-intersection inequality. The same geometry explains accountable safety and the availability-finality dilemma behind Ethereum's Gasper.

## 1. Problem statement

A set of $n$ processes $P = \{p_1,\ldots,p_n\}$, at most $f$ of which are faulty, each start with an input $v_i \in V$. A protocol solves **consensus** if every execution satisfies:

- **Agreement**: no two correct processes decide different values.
- **Validity**: if all correct processes start with $v$, then $v$ is the only possible decision. (Weaker and stronger variants exist; the choice matters for lower bounds.)
- **Termination**: every correct process eventually decides.

Agreement and validity are **safety** properties (violated in finite prefixes); termination is a **liveness** property. The whole field is the study of which combinations of fault model (crash, omission, Byzantine), timing model and cryptographic setup allow all three.

## 2. Timing models

Let $\Delta$ bound message delay and $\Phi$ bound relative process speed.

- **Synchronous**: $\Delta$ and $\Phi$ exist and are known.
- **Asynchronous**: no bounds at all. Messages between correct processes are eventually delivered, but the adversary controls the schedule.
- **Partially synchronous** (Dwork, Lynch and Stockmeyer, 1988): there is a **Global Stabilization Time** (GST), unknown to the protocol and chosen by the adversary, after which a known bound $\Delta$ holds. Equivalently (DLS show both variants), a bound exists but is unknown.

Partial synchrony is the model behind PBFT, Tendermint, HotStuff and Casper FFG: they guarantee safety in every execution and liveness only after GST.

## 3. The FLP theorem

**Theorem (FLP 1985).** In the asynchronous message-passing model, no deterministic protocol solves binary consensus if one process may crash, even when messages are reliable.

*Proof sketch.* A **configuration** $C$ is the vector of process states plus the multiset of in-flight messages. An **event** $e = (p, m)$ delivers $m$ to $p$ (or $\emptyset$ for a null step). Call $C$ **0-valent** if every reachable decision from $C$ is 0, **1-valent** analogously, and **bivalent** if both are reachable.

*Lemma 1 (bivalent start).* Some initial configuration is bivalent. Order initial configurations so that adjacent ones differ in the input of one process $p$. By validity, the all-0 configuration is 0-valent and the all-1 configuration is 1-valent, so some adjacent pair $C_0, C_1$ is 0-valent and 1-valent respectively. Run both with $p$ crashed from the start: the remaining processes cannot distinguish them, so they decide the same value, contradicting the univalence of one of them.

*Lemma 2 (bivalence can be preserved).* Let $C$ be bivalent and $e=(p,m)$ applicable to $C$. Let $\mathcal{C}$ be the configurations reachable from $C$ without applying $e$, and $\mathcal{D} = \{ e(E) : E \in \mathcal{C}\}$. Then $\mathcal{D}$ contains a bivalent configuration.

Suppose not; then $\mathcal{D}$ contains both 0-valent and 1-valent configurations (by bivalence of $C$), and there exist neighbours $E_0, E_1 = e'(E_0)$ in $\mathcal{C}$ with $e(E_0)$ 0-valent and $e(E_1)$ 1-valent, where $e' = (p', m')$. If $p' \ne p$, events at different processes commute: $e(e'(E_0)) = e'(e(E_0))$, which would be both 1-valent and reachable from a 0-valent configuration, a contradiction. If $p' = p$, consider a finite deciding run $\sigma$ from $E_0$ in which $p$ takes no steps (possible because the protocol must tolerate $p$ crashing). Then $\sigma$ commutes with both $e$ and $e' e$, which yields a configuration reachable from both a 0-valent and a 1-valent configuration, again a contradiction. $\square$

Iterating Lemma 2 with a fair round-robin choice of $e$ builds an infinite admissible execution in which every configuration is bivalent, so no process ever decides. Note what the proof does *not* need: Byzantine behaviour, message loss, or more than one fault. One silent process plus an adversarial scheduler suffices.

## 4. Three escapes

**Randomization.** Ben-Or (1983) gave an asynchronous protocol that terminates with probability 1 for $f < n/5$ Byzantine faults, using private coins and expected exponential rounds. With a **common coin** (for example a threshold signature on the round number), the expected number of rounds drops to $O(1)$. HoneyBadgerBFT and its successors are of this kind. FLP is not contradicted, because termination is probabilistic: there remain zero-probability non-terminating executions.

**Partial synchrony.** DLS (1988) show consensus is solvable with $f < n/3$ Byzantine faults (no signatures needed) or $f < n/2$ crash faults. Safety never depends on timing; timeouts only drive leader changes. Chandra and Toueg (1996) recast this with **failure detectors**: the eventually weak detector $\Diamond\mathcal{W}$ suffices for crash consensus with a correct majority.

**Synchrony with probabilistic finality.** Nakamoto consensus assumes a known $\Delta$ and replaces deterministic agreement with a common-prefix property: a block $k$ deep is reverted with probability that decays exponentially in $k$ under an honest-majority assumption. Pass, Seeman and shelat (2017) prove this formally and show that the guarantees degrade as the adversary's delay grows relative to the block time.

## 5. Why $n \ge 3f+1$

**Sufficiency via quorum intersection.** Let quorums have size $q$. A protocol can only wait for $n - f$ messages (the $f$ faulty may stay silent), so $q \le n-f$. Two quorums $Q_1, Q_2$ intersect in at least $2q - n$ processes. For safety, the intersection must contain at least one correct process, which, because up to $f$ members of it may be Byzantine, requires

$$
|Q_1 \cap Q_2| \ge 2q - n \ge f + 1 .
$$

With $q = n - f$: $2(n-f) - n \ge f+1 \iff n \ge 3f+1$. Then any two certificates (sets of $q$ signed votes) for conflicting values imply some correct process voted twice, which correct processes never do.

**Necessity (partition argument).** Suppose $n = 3f$ and split $P$ into $A, B, C$ with $|A|=|B|=|C|=f$. Consider:

- World 1: $C$ is Byzantine and silent; $A \cup B$ have input 0. Termination (they cannot wait for $C$) and validity force a decision on 0.
- World 2: $A$ is Byzantine and silent; $B \cup C$ have input 1, so they decide 1.
- World 3: $B$ is Byzantine and plays input 0 toward $A$ and input 1 toward $C$, while messages between $A$ and $C$ are delayed until after both decide (allowed before GST). $A$ sees World 1 and decides 0; $C$ sees World 2 and decides 1, violating agreement.

Hence $n \ge 3f+1$ is necessary in partial synchrony even with signatures, because signatures cannot prevent $B$ from equivocating while $A$ and $C$ cannot communicate. In **synchrony with signatures**, the bound relaxes: Dolev-Strong broadcast tolerates any $f < n$, and consensus needs $f < n/2$. Without signatures in synchrony, Pease, Shostak and Lamport (1980) show $n \ge 3f+1$ again.

**Complexity.** Dolev and Reischuk (1985) prove that deterministic Byzantine agreement needs $\Omega(n + f^2)$ messages in the worst case. PBFT pays $O(n^2)$ per view and $O(n^3)$ in its view change; HotStuff (Yin et al., 2019) reaches linear communication per view by using threshold signatures and one extra phase, at the cost of latency.

## 6. Consequences for blockchains

**Accountable safety.** The quorum-intersection argument gives more than safety: if two conflicting certificates exist, the intersection of size $\ge n - 2f$ contains at least $f+1$ processes who signed both, and those signatures are a cryptographic proof of misbehaviour. Casper FFG's slashing conditions are this argument turned into an economic rule: a safety violation implies that at least one third of stake can be slashed. Sheng et al. (2021) study which BFT protocols admit such **forensic support** and show that it depends on protocol details, not only on the quorum sizes.

**The availability-finality dilemma.** A **dynamically available** ledger stays live when an unknown and varying number of participants is offline (a Nakamoto property). A finality-safe ledger stays safe under network partitions (a BFT property). An analogue of the CAP theorem says no single ledger has both. Neu, Tas and Tse (2021) resolve this with **ebb-and-flow** protocols, which produce two ledgers: an available full ledger and a finalized prefix that is safe under partition. Gasper (LMD-GHOST plus Casper FFG) has exactly this structure. Lewis-Pye and Roughgarden (2023) formalize degrees of permissionlessness and prove impossibility results that make this tension precise.

## 7. Limitations and open questions

- **Validity definitions.** Lower bounds are sensitive to the validity notion (strong, weak, external validity as used by blockchains). Civit et al. (2023) give a general characterization of which validity properties are solvable and at what cost, and show that some classic bounds change with the validity notion.
- **GST in practice.** Partial synchrony is a worst-case model. Real networks have heavy-tailed delays, and protocols differ widely in performance between "after GST" and "during asynchrony". Modelling that middle regime is still informal.
- **Adaptive adversaries and committees.** Committee-based protocols sample a subset, so the bound $f < n/3$ must hold *in each committee* with high probability. Tail bounds and adaptive corruption complicate this.
- **Economic versus cryptographic faults.** The $3f+1$ argument counts processes or stake. It does not model rational deviations, bribery, or MEV-driven equivocation, where the cost of corruption matters more than its count.
- **Permissionless lower bounds.** The theory of consensus with unknown and changing participation is young. Tight bounds on latency and communication for dynamically available protocols are open.

## Further reading

- Lynch, *Distributed Algorithms* (1996), chapters 6 and 12, for full proofs.
- Day 4 of this series covers round and message lower bounds in depth; day 7 revisits PBFT's view change.
- On this site: the Persian introductory course at /fa/learn/blockchain for the non-specialist version of consensus.

## References

1. Fischer, M. J., Lynch, N. A., Paterson, M. S. (1985). Impossibility of Distributed Consensus with One Faulty Process. *Journal of the ACM*, 32(2), 374–382. doi:10.1145/3149.214121
2. Pease, M., Shostak, R., Lamport, L. (1980). Reaching Agreement in the Presence of Faults. *Journal of the ACM*, 27(2), 228–234. doi:10.1145/322186.322188
3. Lamport, L., Shostak, R., Pease, M. (1982). The Byzantine Generals Problem. *ACM TOPLAS*, 4(3), 382–401. doi:10.1145/357172.357176
4. Ben-Or, M. (1983). Another Advantage of Free Choice: Completely Asynchronous Agreement Protocols. *PODC 1983*, 27–30. doi:10.1145/800221.806707
5. Dolev, D., Reischuk, R. (1985). Bounds on Information Exchange for Byzantine Agreement. *Journal of the ACM*, 32(1), 191–204. doi:10.1145/2455.214112
6. Dwork, C., Lynch, N., Stockmeyer, L. (1988). Consensus in the Presence of Partial Synchrony. *Journal of the ACM*, 35(2), 288–323. doi:10.1145/42282.42283
7. Chandra, T. D., Toueg, S. (1996). Unreliable Failure Detectors for Reliable Distributed Systems. *Journal of the ACM*, 43(2), 225–267. doi:10.1145/226643.226647
8. Castro, M., Liskov, B. (1999). Practical Byzantine Fault Tolerance. *OSDI 1999*.
9. Pass, R., Seeman, L., shelat, a. (2017). Analysis of the Blockchain Protocol in Asynchronous Networks. *EUROCRYPT 2017*.
10. Yin, M., Malkhi, D., Reiter, M. K., Gueta, G. G., Abraham, I. (2019). HotStuff: BFT Consensus with Linearity and Responsiveness. *PODC 2019*. arXiv:1803.05069.
11. Neu, J., Tas, E. N., Tse, D. (2021). Ebb-and-Flow Protocols: A Resolution of the Availability-Finality Dilemma. *IEEE S&P 2021*. arXiv:2009.04987.
12. Sheng, P., Wang, G., Nayak, K., Kannan, S., Viswanath, P. (2021). BFT Protocol Forensics. *ACM CCS 2021*. arXiv:2010.06785.
13. Buterin, V., Hernandez, D., Kamphefner, T., et al. (2020). Combining GHOST and Casper. arXiv:2003.03052.
14. Lewis-Pye, A., Roughgarden, T. (2023). Permissionless Consensus. arXiv:2304.14701.
15. Civit, P., Gilbert, S., Guerraoui, R., Komatovic, J., Paramonov, A., Vidigueira, M. (2023). On the Validity of Consensus. *PODC 2023*.
