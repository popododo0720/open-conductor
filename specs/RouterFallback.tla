---- MODULE RouterFallback ----
EXTENDS Integers

CONSTANTS SLOTS, MAX_FAILS, COOLDOWN, RL_BACKOFF, MAX_TIME

VARIABLES circuit, failures, blockedUntil, lastSelected, clock

vars == <<circuit, failures, blockedUntil, lastSelected, clock>>

Circuits == {"closed", "open", "half_open"}

TypeOK ==
    /\ circuit \in [SLOTS -> Circuits]
    /\ failures \in [SLOTS -> 0..MAX_FAILS]
    /\ blockedUntil \in [SLOTS -> 0..(MAX_TIME + COOLDOWN + RL_BACKOFF)]
    /\ lastSelected \in SLOTS \cup {"none"}
    /\ clock \in 0..MAX_TIME

NeverSelectOpenSlot ==
    lastSelected # "none" =>
        /\ circuit[lastSelected] # "open"
        /\ clock >= blockedUntil[lastSelected]

OpenCircuitHasReason ==
    \A s \in SLOTS :
        circuit[s] = "open" =>
            \/ failures[s] >= MAX_FAILS
            \/ blockedUntil[s] > 0

Init ==
    /\ circuit = [s \in SLOTS |-> "closed"]
    /\ failures = [s \in SLOTS |-> 0]
    /\ blockedUntil = [s \in SLOTS |-> 0]
    /\ lastSelected = "none"
    /\ clock = 0

Select(s) ==
    /\ circuit[s] # "open"
    /\ clock >= blockedUntil[s]
    /\ lastSelected' = s
    /\ UNCHANGED <<circuit, failures, blockedUntil, clock>>

RecordSuccess(s) ==
    /\ circuit[s] # "open"
    /\ circuit' = [circuit EXCEPT ![s] = "closed"]
    /\ failures' = [failures EXCEPT ![s] = 0]
    /\ blockedUntil' = [blockedUntil EXCEPT ![s] = 0]
    /\ lastSelected' = IF lastSelected = s THEN "none" ELSE lastSelected
    /\ UNCHANGED clock

RecordFailure(s) ==
    /\ circuit[s] # "open"
    /\ LET nextFails == IF failures[s] + 1 >= MAX_FAILS THEN MAX_FAILS ELSE failures[s] + 1
           shouldOpen == circuit[s] = "half_open" \/ nextFails >= MAX_FAILS
       IN
           /\ failures' = [failures EXCEPT ![s] = IF shouldOpen THEN MAX_FAILS ELSE nextFails]
           /\ circuit' = [circuit EXCEPT ![s] = IF shouldOpen THEN "open" ELSE "closed"]
           /\ blockedUntil' =
                [blockedUntil EXCEPT ![s] = IF shouldOpen THEN clock + COOLDOWN ELSE blockedUntil[s]]
           /\ lastSelected' = IF lastSelected = s THEN "none" ELSE lastSelected
           /\ UNCHANGED clock

RecordRateLimit(s) ==
    /\ circuit[s] # "open"
    /\ circuit' = [circuit EXCEPT ![s] = "open"]
    /\ blockedUntil' = [blockedUntil EXCEPT ![s] = clock + RL_BACKOFF]
    /\ lastSelected' = IF lastSelected = s THEN "none" ELSE lastSelected
    /\ UNCHANGED <<failures, clock>>

ProbeHalfOpen(s) ==
    /\ circuit[s] = "open"
    /\ clock >= blockedUntil[s]
    /\ circuit' = [circuit EXCEPT ![s] = "half_open"]
    /\ UNCHANGED <<failures, blockedUntil, lastSelected, clock>>

Tick ==
    /\ clock < MAX_TIME
    /\ clock' = clock + 1
    /\ UNCHANGED <<circuit, failures, blockedUntil, lastSelected>>

HorizonStutter ==
    /\ clock = MAX_TIME
    /\ UNCHANGED vars

Next ==
    \/ (\E s \in SLOTS : Select(s))
    \/ (\E s \in SLOTS : RecordSuccess(s))
    \/ (\E s \in SLOTS : RecordFailure(s))
    \/ (\E s \in SLOTS : RecordRateLimit(s))
    \/ (\E s \in SLOTS : ProbeHalfOpen(s))
    \/ Tick
    \/ HorizonStutter

Spec == Init /\ [][Next]_vars

====
