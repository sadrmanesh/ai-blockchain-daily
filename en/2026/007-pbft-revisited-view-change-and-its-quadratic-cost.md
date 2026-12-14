---
canonical: https://mohammadnasser.com/en/daily/pbft-revisited-view-change-and-its-quadratic-cost
license: CC-BY-4.0
author: Naser Sadrmanesh
day: 7
date: 2026-12-14
lang: en
slug: pbft-revisited-view-change-and-its-quadratic-cost
track: Blockchain
level: Research
title: "PBFT Revisited: View Change and Its Quadratic Cost"
tldr: "PBFT's normal case is a clean three-phase protocol whose safety follows from quorum intersection. Its difficulty is the view change: the new leader must learn every value that might have been committed, which forces all-to-all messages carrying certificates, O(n^2) messages and O(n^3) authenticators per view change. HotStuff makes the view change linear by adding a phase, Tendermint by waiting a timeout, Jolteon by accepting a quadratic view change to save latency. Since Dolev-Reischuk forces Omega(n^2) in the worst case anyway, the real question is where to pay it."
tags: [consensus, bft, pbft, hotstuff, state-machine-replication]
---

> Originally published at [https://mohammadnasser.com/en/daily/pbft-revisited-view-change-and-its-quadratic-cost](https://mohammadnasser.com/en/daily/pbft-revisited-view-change-and-its-quadratic-cost) · License: CC BY 4.0

## TL;DR

PBFT's normal case is a clean three-phase protocol whose safety follows from quorum intersection. The difficulty is the **view change**: the new leader must learn every value that might already have been committed, which forces all-to-all messages that carry certificates, so $O(n^2)$ messages and $O(n^3)$ authenticators per view change. HotStuff makes the view change linear by adding a phase, Tendermint by waiting out a timeout, and Jolteon accepts a quadratic view change in exchange for lower latency. Because the Dolev-Reischuk bound forces $\Omega(n^2)$ messages in the worst case anyway, the real design question is not whether to pay a quadratic cost but **where**.

## 1. Problem statement

We want **state machine replication** (SMR) among $n = 3f+1$ replicas, up to $f$ of them Byzantine, in partial synchrony (day 2 of this series). Clients submit requests; correct replicas must execute the same requests in the same order (**safety**), and every request from a correct client must eventually execute (**liveness**, after GST).

PBFT (Castro and Liskov, 1999, 2002) organizes time into **views** $v = 0, 1, 2, \dots$, each with primary $p_v = v \bmod n$. Within a view, the primary orders requests. If it is faulty or slow, replicas move to view $v+1$. Safety must hold across views no matter how many view changes occur.

## 2. The normal case

Notation: $\langle \cdot \rangle_i$ is a message signed by replica $i$ (the original PBFT uses MAC vectors; signatures simplify the exposition). $d = H(m)$ is the request digest. A **quorum** is any set of $2f+1$ replicas.

1. **Pre-prepare.** The primary assigns sequence number $s$ and broadcasts $\langle \textsc{pre-prepare}, v, s, d \rangle_{p_v}$.
2. **Prepare.** A backup that accepts it broadcasts $\langle \textsc{prepare}, v, s, d \rangle_i$. Replica $i$ is **prepared** for $(v, s, d)$ when it holds the pre-prepare and $2f$ matching prepares from distinct backups: a **prepared certificate** from a quorum.
3. **Commit.** A prepared replica broadcasts $\langle \textsc{commit}, v, s, d \rangle_i$ and is **committed-local** once it holds $2f+1$ matching commits. It then executes $m$ after all lower sequence numbers.

Phases 2 and 3 are all-to-all, so the normal case costs $O(n^2)$ messages per request (batched in practice).

**Lemma 1 (uniqueness within a view).** No two correct replicas are prepared for $(v, s, d)$ and $(v, s, d')$ with $d \neq d'$.

*Proof.* Each certificate is backed by a quorum. Two quorums intersect in at least $2(2f+1) - (3f+1) = f+1$ replicas, at least one of them correct. A correct replica sends at most one prepare per $(v, s)$ (the primary counts its pre-prepare as its vote). $\square$

The prepare phase gives agreement **within** a view. The commit phase exists for **across** views: commit means "a quorum is prepared", which is what the next primary needs to learn.

**Checkpoints.** Every $K$ requests, replicas broadcast a signed digest of their state; $2f+1$ matching ones form a **stable checkpoint**, which lets logs be truncated. Sequence numbers are confined to a window $(h, h + L]$ above the last stable checkpoint $h$.

## 3. The view change

A backup whose timer expires stops accepting messages in view $v$ and broadcasts

$$
\langle \textsc{view-change}, v+1, h, \mathcal{C}, \mathcal{P} \rangle_i ,
$$

where $h$ is its last stable checkpoint, $\mathcal{C}$ is the $2f+1$ messages proving it, and $\mathcal{P}$ contains, for every $s \in (h, h+L]$ at which $i$ is prepared, the prepared certificate with the highest view.

The new primary $p_{v+1}$ collects a quorum of valid view-change messages $\mathcal{V}$ and computes:

- $h_{\min}$ = the highest stable checkpoint in $\mathcal{V}$, and $s_{\max}$ = the highest sequence number in any certificate in $\mathcal{V}$;
- for each $s \in (h_{\min}, s_{\max}]$: if some certificate in $\mathcal{V}$ covers $s$, re-propose the digest $d$ of the certificate with the **highest view**; otherwise propose a null request.

It broadcasts $\langle \textsc{new-view}, v+1, \mathcal{V}, \mathcal{O} \rangle$, where $\mathcal{O}$ is the set of new pre-prepares. Each replica recomputes $\mathcal{O}$ from $\mathcal{V}$ and rejects the new view if they differ. That check is what makes a Byzantine new primary harmless.

**Theorem (safety across views).** If a correct replica commits $(v, s, d)$, then every pre-prepare for sequence number $s$ in any view $v' > v$ that correct replicas accept carries digest $d$.

*Proof.* Commit means $2f+1$ replicas are prepared for $(v,s,d)$, so a set $R$ of at least $f+1$ correct replicas holds certificates for it. Induct on $v' > v$. A new-view message for $v'$ contains a quorum $\mathcal{V}$, which intersects $R$ in at least one correct replica $r$, because $(2f+1) + (f+1) > 3f+1$. The certificate that $r$ reports for $s$ has view at least $v$. By the induction hypothesis, all pre-prepares for $s$ in views $v, \dots, v'-1$ carry $d$, so by Lemma 1 every certificate for $s$ with view in $[v, v')$ is for $d$. A certificate for $d' \ne d$ in $\mathcal{V}$ must therefore have view less than $v$, so the highest-view certificate is for $d$, and the recomputation rule forces $\mathcal{O}$ to re-propose $d$. $\square$

The proof shows **why** the view change is expensive: the new primary cannot trust any single replica's claim, so it must forward the evidence (certificates) to everyone, and everyone must check it.

## 4. Counting the cost

Let $L$ be the window size and use $\kappa$ for the size of one signature.

- Each view-change message carries up to $L$ certificates of $2f+1$ signatures: $O(Ln\kappa)$ bits.
- All $n$ replicas broadcast one: $O(n^2)$ messages and $O(L n^3 \kappa)$ bits.
- The new-view message contains $2f+1$ view-change messages: $O(L n^2 \kappa)$ bits, sent to $n$ replicas, again $O(L n^3 \kappa)$.

So one view change costs **$O(n^2)$ messages and $O(n^3)$ authenticators**. The MAC-based PBFT of the journal version avoids signatures but adds view-change acknowledgements, with the same asymptotic shape. Under partial synchrony, an adversary can force $f$ consecutive faulty or slow primaries, so the worst case before a decision after GST is $O(f n^2) = O(n^3)$ messages and $O(n^4)$ authenticators.

Compare with the lower bound (day 4): Dolev and Reischuk give $\Omega(n^2)$ messages in the worst case. Lewis-Pye (2022) showed this is achievable in partial synchrony with $O(n^2)$ worst-case messages, optimistic responsiveness and $O(n)$ mean message complexity. PBFT is therefore suboptimal by a factor of $n$ in messages, and more in bits.

## 5. Three ways to make the view change cheaper

**Compress certificates (SBFT).** Threshold signatures turn a $2f+1$-signature certificate into one constant-size signature. SBFT (Golan Gueta et al., 2019) uses collectors and threshold signatures to linearize the normal case, so each certificate becomes $O(\kappa)$, and view-change messages shrink to $O(L\kappa)$.

**Add a phase (HotStuff).** HotStuff (Yin et al., 2019) uses three voting phases, each leader-to-all and all-to-leader, with threshold-signed **quorum certificates** (QCs). A replica **locks** on a QC only at the second phase. In a new view, the leader collects $n-f$ new-view messages, each carrying the sender's highest prepare QC, and extends the highest of these, $\mathit{highQC}$. The key invariant: if any correct replica is locked on a QC of view $v$, at least $f+1$ correct replicas hold a prepare QC of view at least $v$, so any $n-f$ messages include one, and $\mathit{highQC}$ is at least as recent as every correct lock. The leader never needs to collect evidence from all replicas, and the view change costs $O(n)$ messages of constant size.

**Why the third phase?** With only two phases, a correct replica might be locked on a QC that the new leader cannot see among its $n-f$ messages: the **hidden lock** problem. The leader then either collects locks with proofs from everyone (PBFT, quadratic) or waits for the maximum network delay $\Delta$ so that all locks surface (Tendermint; Buchman, Kwon and Milosevic, 2018), which gives up **responsiveness**. HotStuff pays one extra round trip to keep both linearity and responsiveness. HotStuff-2 (Malkhi and Nayak, 2023) shows that two phases suffice for optimistic responsiveness, waiting only when the new leader lacks a certificate from the previous view.

**Accept the quadratic view change (Jolteon).** Gelashvili et al. (2022) observe that linear protocols still have quadratic cost in the worst case, so they use a two-chain commit with a quadratic, timeout-certificate-based view change. Normal-case latency drops, and the view change pays the quadratic cost that the lower bound would extract anyway.

## 6. View synchronization

Even a linear view change does not make the protocol linear overall: correct replicas must first **agree on which view they are in**. Naive synchronizers have replicas broadcast when they advance, which is $O(n^2)$ per view, so $O(n^3)$ over $f$ faulty leaders. Cogsworth (Naor et al., 2019) achieves optimistically linear synchronization, Naor and Keidar (2020) give expected linear communication with random leaders, and Bravo, Chockler and Gotsman (2020) define a synchronizer abstraction with latency bounds for PBFT-like protocols. This is why recent protocols treat view synchronization as part of the consensus core rather than as a separate module. Roughly speaking, Lewis-Pye's quadratic protocol groups views into epochs of $f+1$ views and pays one all-to-all synchronization step per epoch instead of per view, so that $f$ faulty leaders in a row cost $O(n^2)$ messages in total rather than $O(n^3)$.

## 7. A warning about speculation

Zyzzyva (Kotla et al., 2007) has a one-round fast path: clients accept a result once $3f+1$ replicas reply speculatively. Abraham et al. (2017) found a **safety violation** in Zyzzyva's view change with four replicas and one or two view changes, appearing already in the first log slot, plus a liveness violation in FaB. Their lesson generalizes: fast paths move the burden to the view change, and that is exactly where informal arguments fail.

## 8. Comparison

| Protocol | Voting phases | Normal-case messages | View-change authenticators | Responsive |
|---|---|---|---|---|
| PBFT | 2 (+ pre-prepare) | $O(n^2)$ | $O(n^3)$ | yes |
| Tendermint | 2 (+ proposal) | $O(n^2)$ | $O(n^2)$, waits $\Delta$ | no |
| SBFT | collector-based | $O(n)$ | reduced by threshold signatures | yes |
| HotStuff | 3 | $O(n)$ | $O(n)$ | yes |
| Jolteon | 2 | $O(n)$ | $O(n^2)$ | yes |
| HotStuff-2 | 2 | $O(n)$ | $O(n)$ optimistically | optimistically |

## 9. Limitations and open questions

- **Worst case versus expected case.** Linear per view does not mean linear per decision. Tight bounds for the **expected** cost with randomized leaders and adaptive adversaries are still being worked out.
- **Bits versus messages.** Threshold signatures make certificates small but require a distributed key generation, which is itself quadratic or worse and must be repeated when the validator set changes.
- **Verification.** View-change logic is where published protocols have failed. Machine-checked proofs of complete protocols, including checkpoints and state transfer, remain rare.
- **Pipelining and DAGs.** Chained HotStuff and DAG-based protocols overlap phases of consecutive blocks, which changes how view-change costs amortize. A unified cost model across these designs is missing.

## Further reading

- Castro and Liskov (2002) for the full protocol, including MAC-based authentication and proactive recovery.
- Yin et al. (2019) for the hidden-lock argument and chained HotStuff.
- Day 4 of this series for the Dolev-Reischuk bound used above.

## References

1. Castro, M., Liskov, B. (1999). Practical Byzantine Fault Tolerance. *OSDI 1999*. https://www.usenix.org/conference/osdi-99/practical-byzantine-fault-tolerance
2. Castro, M., Liskov, B. (2002). Practical Byzantine Fault Tolerance and Proactive Recovery. *ACM Transactions on Computer Systems*, 20(4), 398–461. doi:10.1145/571637.571640
3. Dolev, D., Reischuk, R. (1985). Bounds on Information Exchange for Byzantine Agreement. *Journal of the ACM*, 32(1), 191–204. doi:10.1145/2455.214112
4. Kotla, R., Alvisi, L., Dahlin, M., Clement, A., Wong, E. (2007). Zyzzyva: Speculative Byzantine Fault Tolerance. *SOSP 2007*. doi:10.1145/1294261.1294267
5. Abraham, I., Gueta, G., Malkhi, D., Alvisi, L., Kotla, R., Martin, J.-P. (2017). Revisiting Fast Practical Byzantine Fault Tolerance. arXiv:1712.01367.
6. Buchman, E., Kwon, J., Milosevic, Z. (2018). The Latest Gossip on BFT Consensus. arXiv:1807.04938.
7. Golan Gueta, G., Abraham, I., Grossman, S., Malkhi, D., Pinkas, B., Reiter, M. K., Seredinschi, D.-A., Tamir, O., Tomescu, A. (2019). SBFT: A Scalable and Decentralized Trust Infrastructure. *DSN 2019*. arXiv:1804.01626.
8. Yin, M., Malkhi, D., Reiter, M. K., Gueta, G. G., Abraham, I. (2019). HotStuff: BFT Consensus with Linearity and Responsiveness. *PODC 2019*. arXiv:1803.05069.
9. Naor, O., Baudet, M., Malkhi, D., Spiegelman, A. (2019). Cogsworth: Byzantine View Synchronization. arXiv:1909.05204.
10. Naor, O., Keidar, I. (2020). Expected Linear Round Synchronization: The Missing Link for Linear Byzantine SMR. *DISC 2020*. arXiv:2002.07539.
11. Bravo, M., Chockler, G., Gotsman, A. (2020). Making Byzantine Consensus Live. *DISC 2020*. arXiv:2008.04167.
12. Gelashvili, R., Kokoris-Kogias, L., Sonnino, A., Spiegelman, A., Xiang, Z. (2022). Jolteon and Ditto: Network-Adaptive Efficient Consensus with Asynchronous Fallback. *Financial Cryptography 2022*. arXiv:2106.10362.
13. Lewis-Pye, A. (2022). Quadratic Worst-Case Message Complexity for State Machine Replication in the Partial Synchrony Model. arXiv:2201.01107.
14. Malkhi, D., Nayak, K. (2023). Extended Abstract: HotStuff-2: Optimal Two-Phase Responsive BFT. IACR ePrint 2023/397. https://eprint.iacr.org/2023/397
