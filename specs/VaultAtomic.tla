---- MODULE VaultAtomic ----
EXTENDS FiniteSets

CONSTANTS ATTEMPTS, WRITERS

VARIABLES committed, staged, scrubbed

vars == <<committed, staged, scrubbed>>

TypeOK ==
    /\ committed \subseteq ATTEMPTS
    /\ staged \in [WRITERS -> ATTEMPTS \cup {"none"}]
    /\ scrubbed \in [ATTEMPTS -> BOOLEAN]

NeverCommitUnscrubbed ==
    \A a \in committed : scrubbed[a]

Init ==
    /\ committed = {}
    /\ staged = [w \in WRITERS |-> "none"]
    /\ scrubbed = [a \in ATTEMPTS |-> a \in {"a1", "a2"}]

Stage(w, a) ==
    /\ staged[w] = "none"
    /\ scrubbed[a]
    /\ staged' = [staged EXCEPT ![w] = a]
    /\ UNCHANGED <<committed, scrubbed>>

Commit(w) ==
    /\ staged[w] # "none"
    /\ committed' = committed \cup {staged[w]}
    /\ staged' = [staged EXCEPT ![w] = "none"]
    /\ UNCHANGED scrubbed

Crash(w) ==
    /\ staged[w] # "none"
    /\ staged' = [staged EXCEPT ![w] = "none"]
    /\ UNCHANGED <<committed, scrubbed>>

Recover ==
    /\ staged' = [w \in WRITERS |-> "none"]
    /\ UNCHANGED <<committed, scrubbed>>

Next ==
    \/ (\E w \in WRITERS, a \in ATTEMPTS : Stage(w, a))
    \/ (\E w \in WRITERS : Commit(w))
    \/ (\E w \in WRITERS : Crash(w))
    \/ Recover

Spec == Init /\ [][Next]_vars

====
