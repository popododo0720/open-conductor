---- MODULE CanaryRollback ----
EXTENDS Integers

CONSTANTS CANDIDATES, MIN_CANARY_SAMPLES, MAX_ERROR_COUNT

VARIABLES stage, activeCandidate, canaryCandidate, canaryTraffic, samples, errors, deltaPassed

vars == <<stage, activeCandidate, canaryCandidate, canaryTraffic, samples, errors, deltaPassed>>

Stages == {"idle", "rendered", "canary", "promoted", "rolled_back"}

TypeOK ==
    /\ stage \in Stages
    /\ activeCandidate \in CANDIDATES \cup {"base"}
    /\ canaryCandidate \in CANDIDATES \cup {"none"}
    /\ canaryTraffic \in {0, 10, 100}
    /\ samples \in 0..MIN_CANARY_SAMPLES
    /\ errors \in 0..(MAX_ERROR_COUNT + 1)
    /\ deltaPassed \in BOOLEAN

CanaryRequiresDeltaFilter ==
    stage \in {"canary", "promoted"} => deltaPassed

PromotedRequiresHealthyCanary ==
    stage = "promoted" =>
        /\ samples >= MIN_CANARY_SAMPLES
        /\ errors <= MAX_ERROR_COUNT
        /\ canaryTraffic = 100

RolledBackZeroTraffic ==
    stage = "rolled_back" =>
        /\ canaryTraffic = 0
        /\ canaryCandidate = "none"

Init ==
    /\ stage = "idle"
    /\ activeCandidate = "base"
    /\ canaryCandidate = "none"
    /\ canaryTraffic = 0
    /\ samples = 0
    /\ errors = 0
    /\ deltaPassed = FALSE

RenderCandidate(c, passed) ==
    /\ stage \in {"idle", "promoted", "rolled_back"}
    /\ stage' = "rendered"
    /\ canaryCandidate' = c
    /\ canaryTraffic' = 0
    /\ samples' = 0
    /\ errors' = 0
    /\ deltaPassed' = passed
    /\ UNCHANGED activeCandidate

StartCanary ==
    /\ stage = "rendered"
    /\ deltaPassed
    /\ stage' = "canary"
    /\ canaryTraffic' = 10
    /\ samples' = 0
    /\ errors' = 0
    /\ UNCHANGED <<activeCandidate, canaryCandidate, deltaPassed>>

DiscardRendered ==
    /\ stage = "rendered"
    /\ ~deltaPassed
    /\ stage' = "idle"
    /\ canaryCandidate' = "none"
    /\ canaryTraffic' = 0
    /\ UNCHANGED <<activeCandidate, samples, errors, deltaPassed>>

RecordCanarySuccess ==
    /\ stage = "canary"
    /\ samples' = IF samples < MIN_CANARY_SAMPLES THEN samples + 1 ELSE MIN_CANARY_SAMPLES
    /\ UNCHANGED <<stage, activeCandidate, canaryCandidate, canaryTraffic, errors, deltaPassed>>

RecordCanaryError ==
    /\ stage = "canary"
    /\ samples' = IF samples < MIN_CANARY_SAMPLES THEN samples + 1 ELSE MIN_CANARY_SAMPLES
    /\ errors' = IF errors <= MAX_ERROR_COUNT THEN errors + 1 ELSE errors
    /\ UNCHANGED <<stage, activeCandidate, canaryCandidate, canaryTraffic, deltaPassed>>

Rollback ==
    /\ stage = "canary"
    /\ errors > MAX_ERROR_COUNT
    /\ stage' = "rolled_back"
    /\ canaryCandidate' = "none"
    /\ canaryTraffic' = 0
    /\ UNCHANGED <<activeCandidate, samples, errors, deltaPassed>>

Promote ==
    /\ stage = "canary"
    /\ deltaPassed
    /\ samples >= MIN_CANARY_SAMPLES
    /\ errors <= MAX_ERROR_COUNT
    /\ stage' = "promoted"
    /\ activeCandidate' = canaryCandidate
    /\ canaryCandidate' = "none"
    /\ canaryTraffic' = 100
    /\ UNCHANGED <<samples, errors, deltaPassed>>

Next ==
    \/ (\E c \in CANDIDATES, p \in BOOLEAN : RenderCandidate(c, p))
    \/ StartCanary
    \/ DiscardRendered
    \/ RecordCanarySuccess
    \/ RecordCanaryError
    \/ Rollback
    \/ Promote

Spec == Init /\ [][Next]_vars

====
