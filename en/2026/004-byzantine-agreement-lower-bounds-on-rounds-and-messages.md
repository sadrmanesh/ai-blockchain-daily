---
canonical: https://mohammadnasser.com/en/daily/byzantine-agreement-lower-bounds-on-rounds-and-messages
license: CC-BY-4.0
author: Naser Sadrmanesh
day: 4
date: 2026-12-11
lang: en
slug: byzantine-agreement-lower-bounds-on-rounds-and-messages
track: Blockchain
level: Graduate
title: "Byzantine Agreement: Lower Bounds on Rounds and Messages"
tldr: "Even in a perfectly synchronous network, agreement has an irreducible price. Any deterministic protocol tolerating f crash faults needs f+1 rounds in its worst run, and Dolev and Reischuk showed that deterministic Byzantine agreement needs Omega(n + f^2) messages. Both bounds are tight, and they explain why blockchains use early stopping, committees and randomization."
tags: [consensus, byzantine-agreement, lower-bounds, distributed-systems]
---

> Originally published at [https://mohammadnasser.com/en/daily/byzantine-agreement-lower-bounds-on-rounds-and-messages](https://mohammadnasser.com/en/daily/byzantine-agreement-lower-bounds-on-rounds-and-messages) · License: CC BY 4.0

## TL;DR

Even in a perfectly synchronous network, agreement has an irreducible price. Any deterministic protocol that tolerates $f$ crash faults needs $f+1$ rounds in some run (Fischer and Lynch, 1982), and the cleanest proof is a bivalency argument (Aguilera and Toueg, 1999) that carries over to Byzantine faults for free. Dolev and Reischuk (1985) showed that deterministic Byzantine agreement needs $\Omega(n + f^2)$ messages, and the $\Omega(f^2)$ term comes from an argument that isolates a single honest process. Both bounds are tight. Together they explain why blockchains that want to go faster or cheaper must use early stopping, committees, or randomization against a weakened adversary.

## 1. Problem statement

We work in the **synchronous lock-step model**. There are $n$ processes $p_1,\dots,p_n$, connected by reliable authenticated point-to-point channels. Computation proceeds in rounds: in round $r$ every process sends messages, receives all messages sent to it in round $r$, and updates its state. At most $f$ processes are faulty.

Two problems are standard:

- **Byzantine broadcast (BB)**: a designated sender $s$ has input $v$. Agreement: all correct processes output the same value. Validity: if $s$ is correct, they output $v$. Termination: every correct process outputs.
- **Byzantine agreement (BA)**: every process has an input $v_i$. Agreement and termination are the same; validity says that if all correct processes have input $v$, the output is $v$.

The fault model can be **crash** (a process stops, possibly in the middle of sending a round's messages), **omission**, or **Byzantine** (arbitrary behaviour). We also distinguish **unauthenticated** protocols from **authenticated** ones, where a public-key infrastructure (PKI) gives unforgeable signatures.

The question: how many **rounds** and **messages** must a correct protocol use in the worst case?

## 2. Notation

A **configuration** after round $k$, written $C^k$, is the vector of local states. A **run** is determined by the inputs and by the **failure pattern**: which processes crash, in which round, and which of their last-round messages are delivered. For a set of processes $S$, two configurations are **indistinguishable to $S$**, written $C \sim_S D$, if every process in $S$ has the same local state in both.

Fix a deterministic consensus protocol for binary inputs. For a configuration $C$, consider all extensions allowed by the remaining fault budget. $C$ is **$v$-valent** if every extension decides $v$, and **bivalent** if both $0$ and $1$ are possible. The basic tool is:

**Indistinguishability principle.** If $C \sim_S D$ and the processes outside $S$ crash immediately, then every process in $S$ behaves identically in both extensions, so it decides the same value in both.

## 3. The $f+1$ round lower bound

**Theorem (Fischer and Lynch, 1982; Dolev and Strong, 1983).** If $n \ge f+2$, every deterministic consensus protocol that tolerates $f$ crash faults has a run in which some correct process decides no earlier than round $f+1$.

Because a Byzantine process can simulate a crash, the same bound holds for Byzantine agreement. We follow the bivalency proof of Aguilera and Toueg (1999), which needs three lemmas.

**Lemma 1 (bivalent initial configuration).** Some initial configuration $C^0$ is bivalent, even if only one crash is allowed.

*Proof.* Order the initial configurations $I_0, I_1, \dots, I_n$, where $I_j$ gives input $1$ to $p_1,\dots,p_j$ and $0$ to the rest. By validity $I_0$ is $0$-valent and $I_n$ is $1$-valent. If none is bivalent, there is a $j$ such that $I_{j-1}$ is $0$-valent and $I_j$ is $1$-valent. These two differ only in the input of $p_j$. Crash $p_j$ before it sends anything: the other processes cannot tell the two runs apart, so they decide the same value in both, which contradicts the different valencies. $\square$

**Lemma 2 (bivalence survives one more round).** Let $k \le f-1$. If $C^{k-1}$ is bivalent and at most $k-1$ processes have crashed, then some one-round extension $C^k$ with at most $k$ crashes is bivalent.

*Proof.* Suppose every such extension is univalent. Let $C^*$ be the extension with no new crash, and say it is $0$-valent. Because $C^{k-1}$ is bivalent, some extension $C'$ is $1$-valent, and in $C'$ exactly one process $p$ crashes in round $k$ and delivers its round-$k$ messages to only a subset of processes. Build a chain from $C^*$ to $C'$. Let $q_1,\dots,q_m$ be the processes whose round-$k$ message from $p$ is lost in $C'$, and let $D_i$ be the extension in which $p$ crashes in round $k$ and its messages to $q_1,\dots,q_i$ are lost. Also take $D_0$ to be the extension in which $p$ crashes at the end of round $k$ after sending everything. $D_0$ and $C^*$ differ only in $p$'s state, so crashing $p$ makes them indistinguishable, and $D_0$ is $0$-valent. $D_m = C'$ is $1$-valent. So some adjacent pair $D_{i}, D_{i+1}$ has different valencies. They differ only in the state of $q_{i+1}$. Crash $q_{i+1}$ at the start of round $k+1$. That brings the total to at most $k+1 \le f$ crashes, which is allowed. The remaining processes cannot distinguish the two runs, so they decide the same value, a contradiction. $\square$

**Lemma 3 (the last round cannot finish).** If $C^{f-1}$ is bivalent with at most $f-1$ crashes, then some run has a correct process that has not decided by the end of round $f$.

*Proof.* Suppose every correct process decides by round $f$. Then every round-$f$ extension is univalent, and as before there is a chain of extensions $D_0,\dots,D_m$ that go from $0$-valent to $1$-valent and differ only in whether $q_{i+1}$ receives $p$'s last message. We can no longer crash $q_{i+1}$, because $p$ already uses the last unit of the fault budget. But $n \ge f+2$ guarantees a third correct process $r \notin \{p, q_{i+1}\}$. Its state at the end of round $f$ is the same in $D_i$ and $D_{i+1}$, and it has already decided. So both configurations lead to the same decision, a contradiction. $\square$

Lemma 1 followed by $f-2$ applications of Lemma 2 gives a bivalent $C^{f-1}$ with at most $f-1$ crashes, and Lemma 3 finishes the proof. Intuitively, each round the adversary spends one crash to hide one bit of information, and it can do that $f$ times.

**Tightness.** FloodSet (every process floods the set of values it has seen for $f+1$ rounds, then decides the minimum) matches the bound for crash faults. For Byzantine faults with signatures, the **Dolev-Strong** protocol solves broadcast in $f+1$ rounds for any $f < n$: a value is accepted in round $r$ only if it carries a chain of $r$ distinct signatures starting with the sender's. Without signatures and with $n > 3f$, Garay and Moses (1998) reach $f+1$ rounds with polynomial communication.

**Early stopping.** The bound is about the worst case. If only $t \le f$ faults actually occur, Dolev, Reischuk and Strong (1990) show that $\min(f+1, t+2)$ rounds are necessary and achievable. Dwork and Moses (1990) showed that **simultaneous** decisions require common knowledge, so their stopping time depends on how much the faulty processes have revealed.

## 4. The message lower bound

**Theorem (Dolev and Reischuk, 1985).** Every deterministic Byzantine broadcast protocol has a run in which correct processes send $\Omega(f^2)$ messages. With signatures, the number of signatures exchanged is $\Omega(nf)$.

With the trivial $\Omega(n)$, this gives $\Omega(n + f^2)$. We follow the version in Abraham et al. (2019).

*Proof.* Suppose a protocol always uses fewer than $(f/2)^2$ messages. Let $V$ be a set of $f/2$ processes that does not contain the sender.

- **Execution $E$.** The sender is correct with input $v$. The processes in $V$ are Byzantine in a mild way: they follow the protocol, except that they ignore the first $f/2$ messages they receive and never reply to those senders. Since fewer than $(f/2)^2$ messages are sent in total, some $p \in V$ receives at most $f/2$ messages in $E$. Let $A(p)$ be the set of processes that send to $p$, so $|A(p)| \le f/2$. In $E$, process $p$ has effectively received nothing.
- **Execution $E'$.** Now $p$ is correct. The faulty set is $(V \setminus \{p\}) \cup A(p)$, which has size at most $f$. Processes in $V \setminus \{p\}$ behave as in $E$. Processes in $A(p)$ behave exactly as in $E$, except that they do not send to $p$.

In $E'$, correct process $p$ receives no messages, so it is in the same state as in a run where everyone is silent toward it. Because the protocol is deterministic, it outputs a fixed value $b$ that does not depend on $v$. Every other correct process sees exactly what it saw in $E$, so it outputs $v$ by validity. Choosing $v \ne b$ breaks agreement in $E'$. $\square$

The argument is about **information flow**: some honest process must hear from at least $f/2$ others, or the adversary can simulate silence toward it.

## 5. Tightness and escape routes

The quadratic bound is tight in synchrony. Momose and Ren (2021) give authenticated BA with $O(n^2)$ words for $f < n/2$, and Spiegelman (2021) gives protocols whose cost adapts to the number of actual faults. Civit et al. (2022) closed the question for partial synchrony: Byzantine consensus is $\Theta(n^2)$ messages there too, so the Dolev-Reischuk bound is not just a synchronous artifact.

There are three ways around the bound, each of which changes the model:

1. **Randomization with a weaker adversary.** King and Saia (2011) broke the $O(n^2)$ bit barrier against an adaptive adversary, with $\tilde O(n^{1.5})$ bits. Abraham et al. (2019) showed exactly what is needed: subquadratic BA is impossible against a strongly adaptive adversary that can perform **after-the-fact removal** (corrupt a process and erase a message it has just sent). It becomes possible, with near-optimal resilience and expected constant rounds, if the adversary cannot erase messages already sent and a PKI is available.
2. **Committee sampling.** Protocols that let a small committee speak (with verifiable random functions) send $o(n^2)$ messages, but rely on the same "no after-the-fact removal" assumption. Once a committee member speaks, it is too late to stop the message.
3. **Optimistic paths.** Linear protocols such as HotStuff have $O(n)$ messages per view, but $f$ consecutive faulty leaders still force $\Omega(n^2)$ in total, consistent with the bound (day 7 of this series analyses this in detail).

## 6. Comparison

| Model | Resilience | Rounds (worst case) | Messages (deterministic) | Representative protocol |
|---|---|---|---|---|
| Sync, crash | $f < n$ | $f+1$ | $O(n^2)$ | FloodSet |
| Sync, Byzantine, signatures | broadcast $f < n$, BA $f < n/2$ | $f+1$ | $O(n^2)$ words | Dolev-Strong, Momose-Ren |
| Sync, Byzantine, no signatures | $f < n/3$ | $f+1$ | polynomial | Garay-Moses |
| Partial synchrony, Byzantine | $f < n/3$ | $O(f)$ views after GST | $\Theta(n^2)$ | Civit et al., Lewis-Pye |
| Randomized, weakly adaptive adversary | close to $f < n/2$ | expected $O(1)$ | subquadratic | Abraham et al. (2019) |

Every row that beats $f+1$ rounds or $n^2$ messages relaxes determinism, the adversary, or the worst case.

## 7. Consequences for blockchains

**Latency floors.** A permissioned chain with $f$ tolerated faults and deterministic leader rotation can face $f$ faulty leaders in a row, so worst-case latency after GST grows linearly in $f$. This is the $f+1$ argument in partially synchronous form.

**Communication floors.** A validator set of size $n = 1000$ implies on the order of $10^5$ to $10^6$ messages per decision in the worst case for any deterministic protocol, whatever its normal-case cost. This is why large proof-of-stake systems aggregate signatures (BLS), sample committees, or both.

**Adaptive corruption is a modelling choice.** Committee-based chains are secure only if the adversary cannot corrupt a committee member and erase its vote. The Abraham et al. lower bound tells us that this assumption is **necessary**, not just convenient.

## 8. Limitations and open questions

- **Bits versus messages.** Dolev-Reischuk counts messages. For long inputs of $L$ bits, the communication cost also has an $nL$ term, and the best protocols for large $L$ use erasure coding. Tight bounds for all ranges of $L$, $n$ and $f$ are still being refined.
- **Good-case versus worst-case.** Blockchains care about latency when the leader is honest. Lower bounds for this good case are different from the worst-case bounds above and depend subtly on the validity condition.

## Further reading

- Lynch, *Distributed Algorithms* (1996), chapter 6, for full proofs of the round bound and FloodSet.
- Abraham et al. (2019) for a modern treatment of the communication bound and the role of adaptivity.
- Day 2 of this series (FLP and the $n \ge 3f+1$ bound) for the timing models used here; day 9 for randomized asynchronous consensus.

## References

1. Pease, M., Shostak, R., Lamport, L. (1980). Reaching Agreement in the Presence of Faults. *Journal of the ACM*, 27(2), 228–234. doi:10.1145/322186.322188
2. Fischer, M. J., Lynch, N. A. (1982). A Lower Bound for the Time to Assure Interactive Consistency. *Information Processing Letters*, 14(4), 183–186. doi:10.1016/0020-0190(82)90033-3
3. Dolev, D., Strong, H. R. (1983). Authenticated Algorithms for Byzantine Agreement. *SIAM Journal on Computing*, 12(4), 656–666. doi:10.1137/0212045
4. Dolev, D., Reischuk, R. (1985). Bounds on Information Exchange for Byzantine Agreement. *Journal of the ACM*, 32(1), 191–204. doi:10.1145/2455.214112
5. Dolev, D., Reischuk, R., Strong, H. R. (1990). Early Stopping in Byzantine Agreement. *Journal of the ACM*, 37(4), 720–741. doi:10.1145/96559.96565
6. Dwork, C., Moses, Y. (1990). Knowledge and Common Knowledge in a Byzantine Environment: Crash Failures. *Information and Computation*, 88(2), 156–186. doi:10.1016/0890-5401(90)90014-9
7. Garay, J. A., Moses, Y. (1998). Fully Polynomial Byzantine Agreement for n > 3t Processors in t+1 Rounds. *SIAM Journal on Computing*, 27(1), 247–290. doi:10.1137/S0097539794265232
8. Aguilera, M. K., Toueg, S. (1999). A Simple Bivalency Proof that t-Resilient Consensus Requires t+1 Rounds. *Information Processing Letters*, 71(3–4), 155–158. doi:10.1016/S0020-0190(99)00100-3
9. King, V., Saia, J. (2011). Breaking the O(n^2) Bit Barrier: Scalable Byzantine Agreement with an Adaptive Adversary. *Journal of the ACM*, 58(4). arXiv:1002.4561.
10. Abraham, I., Chan, T.-H. H., Dolev, D., Nayak, K., Pass, R., Ren, L., Shi, E. (2019). Communication Complexity of Byzantine Agreement, Revisited. *PODC 2019*. arXiv:1805.03391.
11. Momose, A., Ren, L. (2021). Optimal Communication Complexity of Authenticated Byzantine Agreement. *DISC 2021*. arXiv:2007.13175.
12. Spiegelman, A. (2021). In Search for an Optimal Authenticated Byzantine Agreement. *DISC 2021*. arXiv:2002.06993.
13. Civit, P., Dzulfikar, M. A., Gilbert, S., Gramoli, V., Guerraoui, R., Komatovic, J., Vidigueira, M. (2022). Byzantine Consensus is Θ(n^2): The Dolev-Reischuk Bound is Tight even in Partial Synchrony! *DISC 2022*. arXiv:2208.09262.
14. Lewis-Pye, A. (2022). Quadratic Worst-Case Message Complexity for State Machine Replication in the Partial Synchrony Model. arXiv:2201.01107.
