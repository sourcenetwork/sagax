/-!
# Kept Row Store Proofs

Formalizes the value placement and the spill image of `crates/sagax-data/src/kept/`
(`store.rs`, `append.rs`, `gather.rs`, `spill.rs`) over byte lists:

1. A value goes inline (at most 12 bytes), to the page heap (up to `largeMin`) or to the large
   value table. `put` stores it and gives its location, `get` reads a location back
   (`gather_append_roundtrip`, in all three classes). A later append never changes what an
   earlier location reads (`get_ext`, `gather_all_append_all`), so a whole chunk of appended
   values gathers back in order.
2. A page is bytes: fixed regions, then a heap, and a heap location is an offset from the start
   of the buffer, never an address (`page_read_is_heap_read`). Moving the page to another base
   with its bytes unchanged reads every in-page location the same, so no location is rewritten
   (`gather_rebase`).
3. A spilled page is its fixed part (the locations, as words) and its heap bytes. Reading the
   image back gives the same page (`read_write_page`), so the rows of the page, gathered with the
   same large value table, are the same (`spill_readback_same_rows`). A large value is written
   to the spill log once and read at its offset after any later write (`large_log_readback`).

The model is the placement and image logic. The ledger and the stall protocol are checked in
`proofs/tla/KeptStore.tla`; bounds on a real page (4 GiB, `PAGE_MAX`) are not modelled.
-/

namespace SagaxProofs.KeptStore

abbrev Bytes := List UInt8

/-- Longest value stored inline in a 16-byte page view. -/
def inlineMax : Nat := 12

/-- Longest value stored in the heap; a longer one goes out of line (`LARGE_MIN`). -/
def largeMin : Nat := 262144

/-- Where a string or bytes value lives. -/
inductive Loc where
  | inline (bs : Bytes)
  | heap (len off : Nat)
  | large (idx : Nat)

/-- The page heap and the large value table of a store. -/
structure Store where
  heap : Bytes
  larges : List Bytes

/-- Store a value: append it to the heap or the large table, and say where it went. -/
def put (s : Store) (v : Bytes) : Store × Loc :=
  if v.length ≤ inlineMax then (s, .inline v)
  else if v.length ≤ largeMin then
    ({ s with heap := s.heap ++ v }, .heap v.length s.heap.length)
  else ({ s with larges := s.larges ++ [v] }, .large s.larges.length)

/-- Read a location; a range past the heap or an unknown large value reads as a miss. -/
def get (s : Store) : Loc → Option Bytes
  | .inline bs => some bs
  | .heap len off => if off + len ≤ s.heap.length then some ((s.heap.drop off).take len) else none
  | .large i => s.larges[i]?

/-- `t` only appended to `s`. -/
def Ext (s t : Store) : Prop := ∃ h l, t.heap = s.heap ++ h ∧ t.larges = s.larges ++ l

theorem Ext.refl (s : Store) : Ext s s := ⟨[], [], by simp, by simp⟩

theorem Ext.trans {s t u : Store} (a : Ext s t) (b : Ext t u) : Ext s u := by
  obtain ⟨h, l, h1, h2⟩ := a
  obtain ⟨h', l', h3, h4⟩ := b
  exact ⟨h ++ h', l ++ l', by simp [h3, h1], by simp [h4, h2]⟩

/-- A read that hits keeps hitting the same value after an append. -/
theorem get_ext {s t : Store} (e : Ext s t) (loc : Loc) (v : Bytes) (hv : get s loc = some v) :
    get t loc = some v := by
  obtain ⟨h, l, h1, h2⟩ := e
  cases loc with
  | inline bs => simpa [get] using hv
  | heap len off =>
    simp only [get] at hv ⊢
    split at hv
    · rename_i hb
      rw [h1]
      have hb' : off + len ≤ (s.heap ++ h).length := by simp; omega
      simp only [hb', ↓reduceIte]
      rw [List.drop_append_of_le_length (by omega),
        List.take_append_of_le_length (by simp; omega)]
      exact hv
    · simp at hv
  | large i =>
    simp only [get] at hv ⊢
    rw [h2, List.getElem?_append_left (List.getElem?_eq_some_iff.mp hv).1]
    exact hv

theorem put_ext (s : Store) (v : Bytes) : Ext s (put s v).1 := by
  unfold put
  split
  · exact Ext.refl s
  · split
    · exact ⟨v, [], rfl, by simp⟩
    · exact ⟨[], [v], by simp, rfl⟩

/-- Append one value and read it back, whichever class its length puts it in. -/
theorem gather_append_roundtrip (s : Store) (v : Bytes) :
    (v.length ≤ inlineMax → get (put s v).1 (put s v).2 = some v) ∧
    (inlineMax < v.length → v.length ≤ largeMin → get (put s v).1 (put s v).2 = some v) ∧
    (largeMin < v.length → get (put s v).1 (put s v).2 = some v) := by
  refine ⟨fun h => ?_, fun h1 h2 => ?_, fun h => ?_⟩
  · simp [put, h, get]
  · have : ¬ v.length ≤ inlineMax := by omega
    simp [put, this, h2, get]
  · have h1 : ¬ v.length ≤ inlineMax := by unfold largeMin at h; unfold inlineMax; omega
    have h2 : ¬ v.length ≤ largeMin := by omega
    simp [put, h1, h2, get]

/-- Append a chunk of values in order. -/
def appendAll (s : Store) : List Bytes → Store × List Loc
  | [] => (s, [])
  | v :: vs =>
    let r := put s v
    let q := appendAll r.1 vs
    (q.1, r.2 :: q.2)

/-- Read every location of a gather, or miss if one misses. -/
def gatherAll (s : Store) : List Loc → Option (List Bytes)
  | [] => some []
  | l :: ls => do
    let v ← get s l
    let vs ← gatherAll s ls
    pure (v :: vs)

theorem appendAll_ext (s : Store) (vs : List Bytes) : Ext s (appendAll s vs).1 := by
  induction vs generalizing s with
  | nil => exact Ext.refl s
  | cons v vs ih => exact (put_ext s v).trans (ih (put s v).1)

/-- A chunk of appended values gathers back, in order, from the store after all the appends. -/
theorem gather_all_append_all (s : Store) (vs : List Bytes) :
    gatherAll (appendAll s vs).1 (appendAll s vs).2 = some vs := by
  induction vs generalizing s with
  | nil => simp [appendAll, gatherAll]
  | cons v vs ih =>
    have h1 := (gather_append_roundtrip s v)
    have hv : get (put s v).1 (put s v).2 = some v := by
      by_cases a : v.length ≤ inlineMax
      · exact h1.1 a
      · by_cases b : v.length ≤ largeMin
        · exact h1.2.1 (by omega) b
        · exact h1.2.2 (by omega)
    have hv' := get_ext (appendAll_ext (put s v).1 vs) _ _ hv
    simp only [appendAll, gatherAll, hv']
    have := ih (put s v).1
    simp only [this]
    rfl

/-- A page buffer: the fixed regions (validity bits and value slots) of `heapStart` bytes, then
the heap. A heap location holds its offset from the start of the buffer, never an address. -/
structure PageBytes where
  fixed : Bytes
  heap : Bytes

def PageBytes.bytes (p : PageBytes) : Bytes := p.fixed ++ p.heap

/-- Read `len` bytes at offset `off` from the buffer that starts at `base` in memory `mem`. -/
def readAt (mem : Bytes) (base len off : Nat) : Option Bytes :=
  if base + off + len ≤ mem.length then some ((mem.drop (base + off)).take len) else none

/-- A heap location read in the page buffer is a heap-relative read of the heap part: the
offset counts the fixed regions, which the heap read does not. -/
theorem page_read_is_heap_read (p : PageBytes) (len off : Nat) (h : p.fixed.length ≤ off) :
    readAt p.bytes 0 len off = get ⟨p.heap, []⟩ (.heap len (off - p.fixed.length)) := by
  obtain ⟨k, rfl⟩ : ∃ k, off = p.fixed.length + k := ⟨off - p.fixed.length, by omega⟩
  have hk : p.fixed.length + k - p.fixed.length = k := by omega
  simp only [readAt, get, hk, PageBytes.bytes, List.length_append, Nat.zero_add]
  have hd : (p.fixed ++ p.heap).drop (p.fixed.length + k) = p.heap.drop k := by
    simp
  by_cases hb : k + len ≤ p.heap.length
  · have hb' : p.fixed.length + k + len ≤ p.fixed.length + p.heap.length := by omega
    simp [hb, hb', hd]
  · have hb' : ¬ p.fixed.length + k + len ≤ p.fixed.length + p.heap.length := by omega
    simp [hb, hb']

/-- Move the page to another base in memory with its bytes unchanged: a location that lies
inside the page reads the same, so the location needs no shift. -/
theorem gather_rebase (pre post : Bytes) (p : PageBytes) (len off : Nat)
    (hin : off + len ≤ p.bytes.length) :
    readAt (pre ++ p.bytes ++ post) pre.length len off = readAt p.bytes 0 len off := by
  have hb : pre.length + off + len ≤ (pre ++ p.bytes ++ post).length := by
    simp only [List.length_append]; omega
  have hb0 : off + len ≤ p.bytes.length := by omega
  have hd : (pre ++ p.bytes ++ post).drop (pre.length + off) = p.bytes.drop off ++ post := by
    rw [List.append_assoc, List.drop_append, List.drop_eq_nil_of_le (by omega),
      List.nil_append, Nat.add_sub_cancel_left,
      List.drop_append_of_le_length (by omega)]
  have hl : (p.bytes.drop off).length ≥ len := by simp; omega
  simp only [readAt, hb, ↓reduceIte, Nat.zero_add, hd, hb0]
  rw [List.take_append_of_le_length hl]

/-- A page: the locations of its rows and its heap bytes. -/
structure Page where
  slots : List Loc
  heap : Bytes

/-- The values of a page's rows, with the large value table they point into. -/
def rowsOf (larges : List Bytes) (p : Page) : List (Option Bytes) :=
  p.slots.map (get ⟨p.heap, larges⟩)

/-- A location as words: a tag, then its fields. -/
def encLoc : Loc → List Nat
  | .inline bs => 0 :: bs.length :: bs.map UInt8.toNat
  | .heap len off => [1, len, off]
  | .large i => [2, i]

def decLoc : List Nat → Option (Loc × List Nat)
  | 0 :: n :: rest =>
    if n ≤ rest.length then some (.inline ((rest.take n).map UInt8.ofNat), rest.drop n) else none
  | 1 :: len :: off :: rest => some (.heap len off, rest)
  | 2 :: i :: rest => some (.large i, rest)
  | _ => none

def decN : Nat → List Nat → Option (List Loc × List Nat)
  | 0, ws => some ([], ws)
  | k + 1, ws => do
    let (l, r) ← decLoc ws
    let (ls, r') ← decN k r
    pure (l :: ls, r')

theorem dec_enc_loc (l : Loc) (rest : List Nat) : decLoc (encLoc l ++ rest) = some (l, rest) := by
  cases l with
  | inline bs =>
    simp only [encLoc, decLoc, List.cons_append, List.length_append, List.length_map]
    simp only [Nat.le_add_right, ↓reduceIte]
    have h1 : (List.map UInt8.toNat bs ++ rest).take bs.length = List.map UInt8.toNat bs := by
      rw [List.take_append_of_le_length (by simp)]
      have := List.take_length (l := List.map UInt8.toNat bs)
      simpa using this
    have h2 : (List.map UInt8.toNat bs ++ rest).drop bs.length = rest := by
      simp
    rw [h1, h2]
    simp [List.map_map, Function.comp_def]
  | heap len off => rfl
  | large i => rfl

theorem dec_enc_locs (ls : List Loc) (rest : List Nat) :
    decN ls.length (ls.flatMap encLoc ++ rest) = some (ls, rest) := by
  induction ls with
  | nil => rfl
  | cons l ls ih =>
    simp [List.flatMap_cons, decN, dec_enc_loc, ih]

/-- A page as it is spilled: the row count, the locations as words, the heap bytes. -/
structure Image where
  n : Nat
  words : List Nat
  heap : Bytes

def writePage (p : Page) : Image := ⟨p.slots.length, p.slots.flatMap encLoc, p.heap⟩

def readPage (img : Image) : Option Page :=
  match decN img.n img.words with
  | some (ls, []) => some ⟨ls, img.heap⟩
  | _ => none

theorem read_write_page (p : Page) : readPage (writePage p) = some p := by
  have := dec_enc_locs p.slots []
  simp only [List.append_nil] at this
  simp [readPage, writePage, this]

/-- The spill store holds a page image per handle. -/
abbrev Spill := List Image

def spillWrite (st : Spill) (img : Image) : Spill × Nat := (st ++ [img], st.length)

def spillRead (st : Spill) (h : Nat) : Option Image := st[h]?

theorem spill_read_write (st : Spill) (img : Image) :
    spillRead (spillWrite st img).1 (spillWrite st img).2 = some img := by
  simp [spillRead, spillWrite]

/-- A spilled page reads back as the same page, and so gives the same rows. -/
theorem spill_readback_same_rows (st : Spill) (p : Page) (larges : List Bytes) :
    ((spillRead (spillWrite st (writePage p)).1 (spillWrite st (writePage p)).2).bind readPage
      = some p) ∧
    ((spillRead (spillWrite st (writePage p)).1 (spillWrite st (writePage p)).2).bind readPage).map
      (rowsOf larges) = some (rowsOf larges p) := by
  have h : (spillRead (spillWrite st (writePage p)).1 (spillWrite st (writePage p)).2).bind
      readPage = some p := by
    rw [spill_read_write]
    exact read_write_page p
  exact ⟨h, by rw [h]; rfl⟩

/-- The large value spill log: a value is appended once and read at its offset. -/
def logWrite (log bs : Bytes) : Bytes × Nat := (log ++ bs, log.length)

def logRead (log : Bytes) (off len : Nat) : Option Bytes :=
  if off + len ≤ log.length then some ((log.drop off).take len) else none

/-- A large value written once reads back at its offset, also after later writes: the first
copy is kept and never rewritten. -/
theorem large_log_readback (log bs later : Bytes) :
    logRead ((logWrite log bs).1 ++ later) (logWrite log bs).2 bs.length = some bs := by
  simp only [logRead, logWrite, List.length_append]
  have hb : log.length + bs.length ≤ log.length + bs.length + later.length := by omega
  simp only [hb, ↓reduceIte]
  rw [List.append_assoc, List.drop_left, List.take_append_of_le_length (by omega)]
  simp

end SagaxProofs.KeptStore
