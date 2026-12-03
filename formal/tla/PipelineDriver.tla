--------------------------- MODULE PipelineDriver ---------------------------
EXTENDS Naturals, Sequences

CONSTANTS MaxRows, Budget, InjectBug

VARIABLES
    cursor,        \* next source row index 1..MaxRows+1
    emitted,       \* sequence of emitted row ids
    tier,          \* "Interp" or "Native"
    waitingPage,   \* TRUE when waiting for next ResumeInput
    stepBudget,    \* remaining rows in current step
    done,          \* TRUE when Step::Done returned
    cancelled      \* TRUE when host dropped run early

vars == <<cursor, emitted, tier, waitingPage, stepBudget, done, cancelled>>

TypeOK ==
    /\ cursor \in 1..(MaxRows + 1)
    /\ emitted \in Seq(1..MaxRows)
    /\ tier \in {"Interp", "Native"}
    /\ waitingPage \in BOOLEAN
    /\ stepBudget \in 0..Budget
    /\ done \in BOOLEAN
    /\ cancelled \in BOOLEAN
    /\ ~(done /\ cancelled)

\* Safety: output rows form an exact prefix of 1..MaxRows, never duplicating or skipping.
RowSequenceValid ==
    /\ Len(emitted) <= MaxRows
    /\ \A i \in 1..Len(emitted) : emitted[i] = i

DoneImpliesComplete ==
    done => (Len(emitted) = MaxRows /\ RowSequenceValid)

Init ==
    /\ cursor = 1
    /\ emitted = <<>>
    /\ tier = "Interp"
    /\ waitingPage = TRUE
    /\ stepBudget = Budget
    /\ done = FALSE
    /\ cancelled = FALSE

\* Native tier becomes ready between step boundaries and upgrades/downgrades cleanly.
SwitchTier ==
    /\ ~done /\ ~cancelled
    /\ waitingPage
    /\ tier' = IF tier = "Interp" THEN "Native" ELSE "Interp"
    /\ UNCHANGED <<cursor, emitted, waitingPage, stepBudget, done, cancelled>>

\* Deliver a page when host answers Step::NeedPage.
DeliverPage ==
    /\ ~done /\ ~cancelled
    /\ waitingPage
    /\ waitingPage' = FALSE
    /\ stepBudget' = Budget
    /\ UNCHANGED <<cursor, emitted, tier, done, cancelled>>

\* Emit one row using active step budget; yields/requests page when budget exhausted.
EmitRow ==
    /\ ~done /\ ~cancelled
    /\ ~waitingPage
    /\ cursor <= MaxRows
    /\ stepBudget > 0
    /\ emitted' = Append(emitted, cursor)
    /\ cursor' = cursor + 1
    /\ stepBudget' = stepBudget - 1
    /\ waitingPage' = IF (stepBudget - 1 = 0 /\ cursor < MaxRows) THEN TRUE ELSE FALSE
    /\ UNCHANGED <<tier, done, cancelled>>

\* Yield back to caller when budget hits zero before EOF.
YieldStep ==
    /\ ~done /\ ~cancelled
    /\ ~waitingPage
    /\ stepBudget = 0
    /\ waitingPage' = TRUE
    /\ UNCHANGED <<cursor, emitted, tier, stepBudget, done, cancelled>>

\* Complete pipeline at EOF.
Finish ==
    /\ ~done /\ ~cancelled
    /\ cursor > MaxRows
    /\ done' = TRUE
    /\ waitingPage' = FALSE
    /\ UNCHANGED <<cursor, emitted, tier, stepBudget, cancelled>>

\* Host may cancel an active unfinished query.
Cancel ==
    /\ ~done /\ ~cancelled
    /\ cancelled' = TRUE
    /\ waitingPage' = FALSE
    /\ UNCHANGED <<cursor, emitted, tier, stepBudget, done>>

\* Terminal self-loop once query reaches Done or Cancelled.
TerminalStutter ==
    /\ (done \/ cancelled)
    /\ UNCHANGED vars

\* Injected bug: emit duplicate row after Done/terminal state if InjectBug = TRUE.
BugEmitAfterDone ==
    /\ InjectBug
    /\ done
    /\ emitted' = Append(emitted, 1)
    /\ UNCHANGED <<cursor, tier, waitingPage, stepBudget, done, cancelled>>

Next ==
    \/ SwitchTier
    \/ DeliverPage
    \/ EmitRow
    \/ YieldStep
    \/ Finish
    \/ Cancel
    \/ TerminalStutter
    \/ BugEmitAfterDone

FairSpec ==
    /\ Init
    /\ [][Next]_vars
    /\ WF_vars(DeliverPage)
    /\ WF_vars(EmitRow)
    /\ WF_vars(YieldStep)
    /\ WF_vars(Finish)

Terminates == <>(done \/ cancelled)

=============================================================================
