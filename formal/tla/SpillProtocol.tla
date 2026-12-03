---------------------------- MODULE SpillProtocol ----------------------------
EXTENDS Naturals, Sequences

CONSTANTS TotalRows, MemCap, InjectBug

VARIABLES
    nextIn,      \* next input row id 1..TotalRows+1
    inMem,       \* count of rows currently buffered in memory
    spilled,     \* count of rows written to SpillStore runs
    mergedOut,   \* count of rows emitted cleanly from finalize cursor
    held,        \* Ledger reserved units (0..MemCap+1)
    phase        \* "Ingest", "Merge", "Done"

vars == <<nextIn, inMem, spilled, mergedOut, held, phase>>

TypeOK ==
    /\ nextIn \in 1..(TotalRows + 1)
    /\ inMem \in 0..TotalRows
    /\ spilled \in 0..TotalRows
    /\ mergedOut \in 0..TotalRows
    /\ held \in 0..(TotalRows + 1)
    /\ phase \in {"Ingest", "Merge", "Done"}

LedgerBounded ==
    held <= MemCap

RowConservation ==
    (TotalRows + 1 - nextIn) + inMem + spilled + mergedOut = TotalRows

ZeroLeakAtDone ==
    phase = "Done" => (held = 0 /\ mergedOut = TotalRows)

Init ==
    /\ nextIn = 1
    /\ inMem = 0
    /\ spilled = 0
    /\ mergedOut = 0
    /\ held = 0
    /\ phase = "Ingest"

IngestRow ==
    /\ phase = "Ingest"
    /\ nextIn <= TotalRows
    /\ (InjectBug \/ held < MemCap)
    /\ held' = held + 1
    /\ inMem' = inMem + 1
    /\ nextIn' = nextIn + 1
    /\ UNCHANGED <<spilled, mergedOut, phase>>

FlushToSpill ==
    /\ phase = "Ingest"
    /\ inMem > 0
    /\ spilled' = spilled + inMem
    /\ inMem' = 0
    /\ held' = 0
    /\ UNCHANGED <<nextIn, mergedOut, phase>>

StartMerge ==
    /\ phase = "Ingest"
    /\ nextIn > TotalRows
    /\ phase' = "Merge"
    /\ UNCHANGED <<nextIn, inMem, spilled, mergedOut, held>>

\* Stream one merged row out (bounded merge buffer <= 1 unit at a time).
EmitMerged ==
    /\ phase = "Merge"
    /\ (inMem > 0 \/ spilled > 0)
    /\ IF inMem > 0
       THEN
           /\ inMem' = inMem - 1
           /\ held' = IF held > 0 THEN held - 1 ELSE 0
           /\ UNCHANGED spilled
       ELSE
           /\ spilled' = spilled - 1
           /\ UNCHANGED <<inMem, held>>
    /\ mergedOut' = mergedOut + 1
    /\ UNCHANGED <<nextIn, phase>>

Complete ==
    /\ phase = "Merge"
    /\ inMem = 0 /\ spilled = 0
    /\ held' = 0
    /\ phase' = "Done"
    /\ UNCHANGED <<nextIn, inMem, spilled, mergedOut>>

TerminalStutter ==
    /\ phase = "Done"
    /\ UNCHANGED vars

Next ==
    \/ IngestRow
    \/ FlushToSpill
    \/ StartMerge
    \/ EmitMerged
    \/ Complete
    \/ TerminalStutter

FairSpec ==
    /\ Init
    /\ [][Next]_vars
    /\ WF_vars(FlushToSpill)
    /\ WF_vars(IngestRow)
    /\ WF_vars(StartMerge)
    /\ WF_vars(EmitMerged)
    /\ WF_vars(Complete)

AlwaysFinishes == <>(phase = "Done")

=============================================================================
