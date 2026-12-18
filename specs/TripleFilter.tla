---- MODULE TripleFilter ----
EXTENDS Integers

CONSTANTS ATTEMPTS, WINDOW, MAX_TIME

VARIABLES state, scrubbed, sealed, mergedAt, incident, clock

vars == <<state, scrubbed, sealed, mergedAt, incident, clock>>

States == {"pending", "sealed_passed", "pr_merged", "admitted", "rejected"}
SealedResults == {"none", "pass", "fail"}

TypeOK ==
    /\ state \in [ATTEMPTS -> States]
    /\ scrubbed \in [ATTEMPTS -> BOOLEAN]
    /\ sealed \in [ATTEMPTS -> SealedResults]
    /\ mergedAt \in [ATTEMPTS -> -1..MAX_TIME]
    /\ incident \in [ATTEMPTS -> BOOLEAN]
    /\ clock \in 0..MAX_TIME

AdmittedRequiresAllThreeGates ==
    \A a \in ATTEMPTS :
        state[a] = "admitted" =>
            /\ scrubbed[a]
            /\ sealed[a] = "pass"
            /\ mergedAt[a] >= 0
            /\ ~incident[a]
            /\ clock - mergedAt[a] >= WINDOW

IncidentNeverAdmitted ==
    \A a \in ATTEMPTS :
        incident[a] => state[a] # "admitted"

Init ==
    /\ state = [a \in ATTEMPTS |-> "pending"]
    /\ scrubbed \in [ATTEMPTS -> BOOLEAN]
    /\ sealed = [a \in ATTEMPTS |-> "none"]
    /\ mergedAt = [a \in ATTEMPTS |-> -1]
    /\ incident = [a \in ATTEMPTS |-> FALSE]
    /\ clock = 0

PassSealed(a) ==
    /\ state[a] = "pending"
    /\ scrubbed[a]
    /\ sealed[a] = "none"
    /\ sealed' = [sealed EXCEPT ![a] = "pass"]
    /\ state' = [state EXCEPT ![a] = "sealed_passed"]
    /\ UNCHANGED <<scrubbed, mergedAt, incident, clock>>

FailSealed(a) ==
    /\ state[a] = "pending"
    /\ sealed[a] = "none"
    /\ sealed' = [sealed EXCEPT ![a] = "fail"]
    /\ state' = [state EXCEPT ![a] = "rejected"]
    /\ UNCHANGED <<scrubbed, mergedAt, incident, clock>>

MergePR(a) ==
    /\ state[a] = "sealed_passed"
    /\ mergedAt[a] = -1
    /\ mergedAt' = [mergedAt EXCEPT ![a] = clock]
    /\ state' = [state EXCEPT ![a] = "pr_merged"]
    /\ UNCHANGED <<scrubbed, sealed, incident, clock>>

CloseUnmerged(a) ==
    /\ state[a] \in {"pending", "sealed_passed"}
    /\ state' = [state EXCEPT ![a] = "rejected"]
    /\ UNCHANGED <<scrubbed, sealed, mergedAt, incident, clock>>

ReportIncident(a) ==
    /\ state[a] \in {"pending", "sealed_passed", "pr_merged"}
    /\ ~incident[a]
    /\ incident' = [incident EXCEPT ![a] = TRUE]
    /\ state' = [state EXCEPT ![a] = "rejected"]
    /\ UNCHANGED <<scrubbed, sealed, mergedAt, clock>>

Tick ==
    /\ clock < MAX_TIME
    /\ clock' = clock + 1
    /\ UNCHANGED <<state, scrubbed, sealed, mergedAt, incident>>

Admit(a) ==
    /\ state[a] = "pr_merged"
    /\ scrubbed[a]
    /\ sealed[a] = "pass"
    /\ mergedAt[a] >= 0
    /\ ~incident[a]
    /\ clock - mergedAt[a] >= WINDOW
    /\ state' = [state EXCEPT ![a] = "admitted"]
    /\ UNCHANGED <<scrubbed, sealed, mergedAt, incident, clock>>

HorizonStutter ==
    /\ clock = MAX_TIME
    /\ UNCHANGED vars

Next ==
    \/ (\E a \in ATTEMPTS : PassSealed(a))
    \/ (\E a \in ATTEMPTS : FailSealed(a))
    \/ (\E a \in ATTEMPTS : MergePR(a))
    \/ (\E a \in ATTEMPTS : CloseUnmerged(a))
    \/ (\E a \in ATTEMPTS : ReportIncident(a))
    \/ (\E a \in ATTEMPTS : Admit(a))
    \/ Tick
    \/ HorizonStutter

Spec == Init /\ [][Next]_vars

====
