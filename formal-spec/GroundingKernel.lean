/-
  ScholarDesk Pure Lean 4 Core GroundingKernel
  Binding Contract: docs/TOOLS_SPEC.md Section 4.2

  Constraints:
  - Pure Lean 4 Core (Init) ONLY (zero mathlib, zero sorry, zero axiom).
  - Deterministic integer arithmetic (score_x1000, default min_threshold_x1000 = 650).
  - Enforces non-empty retrieved hits, non-empty citations, exact (chunk_id, rel_path,
    page_start, page_end) subset match, valid page spans (1 <= page_start <= page_end),
    and every cited hit score_x1000 >= min_threshold_x1000.
  - Fail-closed stdin/stdout JSON CLI with zero filesystem or network side effects.
-/

namespace ScholarDesk.GroundingKernel

/-- Default calibrated integer relevance threshold (0.65 -> 650). -/
def defaultMinThresholdX1000 : Nat := 650

/-- Single retrieved chunk hit with deterministic integer score_x1000. -/
structure RetrievedChunk where
  chunkId : String
  relPath : String
  pageStart : Nat
  pageEnd : Nat
  scoreX1000 : Nat
  deriving Repr, DecidableEq, BEq

/-- Single cited chunk pointer emitted by the QA model. -/
structure CitedChunk where
  chunkId : String
  relPath : String
  pageStart : Nat
  pageEnd : Nat
  deriving Repr, DecidableEq, BEq

/-- Grounding verification input matching docs/TOOLS_SPEC.md Section 4.2. -/
structure GroundingInput where
  searchExecuted : Bool
  subjectMatched : Bool
  hasInlineCitations : Bool
  minThresholdX1000 : Nat
  retrievedHits : List RetrievedChunk
  citations : List CitedChunk
  deriving Repr, DecidableEq

/-- Kernel verdict: GROUNDED only when every grounding invariant holds; otherwise REFUSED. -/
inductive Verdict where
  | grounded
  | refused
  deriving Repr, DecidableEq

def Verdict.toJsonString : Verdict → String
  | .grounded => "GROUNDED"
  | .refused => "REFUSED"

/-- Deterministic kernel evaluation result. -/
structure EvalResult where
  verdict : Verdict
  reasons : List String
  deriving Repr, DecidableEq

/-- Valid 1-based page span check. -/
def validPageSpan (pageStart pageEnd : Nat) : Bool :=
  decide (1 ≤ pageStart ∧ pageStart ≤ pageEnd)

/-- Exact tuple match between a citation and a retrieved hit. -/
def matchesHit (c : CitedChunk) (h : RetrievedChunk) : Bool :=
  c.chunkId == h.chunkId &&
  c.relPath == h.relPath &&
  c.pageStart == h.pageStart &&
  c.pageEnd == h.pageEnd

/-- True iff citation c matches at least one retrieved hit exactly. -/
def citationInRetrieved (retrieved : List RetrievedChunk) (c : CitedChunk) : Bool :=
  retrieved.any (matchesHit c)

/-- True iff citation c matches a retrieved hit whose score_x1000 >= minThreshold. -/
def citationMeetsThreshold (minThreshold : Nat) (retrieved : List RetrievedChunk)
    (c : CitedChunk) : Bool :=
  retrieved.any (fun h => matchesHit c h && decide (minThreshold ≤ h.scoreX1000))

/-- True iff all retrieved hits and citations have valid 1-based page spans. -/
def allValidPageSpans (inp : GroundingInput) : Bool :=
  inp.retrievedHits.all (fun h => validPageSpan h.pageStart h.pageEnd) &&
  inp.citations.all (fun c => validPageSpan c.pageStart c.pageEnd)

/-- True iff every cited (chunk_id, rel_path, page_start, page_end) is in retrievedHits. -/
def allCitationsRetrieved (inp : GroundingInput) : Bool :=
  inp.citations.all (citationInRetrieved inp.retrievedHits)

/-- True iff every citation matches a retrieved hit with score_x1000 >= minThresholdX1000. -/
def allCitationsMeetThreshold (inp : GroundingInput) : Bool :=
  inp.citations.all (citationMeetsThreshold inp.minThresholdX1000 inp.retrievedHits)

/-- Collect all violated grounding invariants in deterministic order. -/
def collectReasons (inp : GroundingInput) : List String :=
  (if !inp.searchExecuted then ["SEARCH_NOT_EXECUTED"] else []) ++
  (if !inp.subjectMatched then ["SUBJECT_MISMATCH"] else []) ++
  (if !inp.hasInlineCitations then ["MISSING_INLINE_CITATIONS"] else []) ++
  (if inp.retrievedHits.isEmpty then ["EMPTY_RETRIEVED_HITS"] else []) ++
  (if inp.citations.isEmpty then ["EMPTY_CITATIONS"] else []) ++
  (if !allValidPageSpans inp then ["INVALID_PAGE_SPAN"] else []) ++
  (if !allCitationsRetrieved inp then
    ["UNRETRIEVED_OR_MISMATCHED_CITATION"]
  else if !allCitationsMeetThreshold inp then
    ["SCORE_BELOW_THRESHOLD"]
  else
    [])

/-- Core fail-closed grounding decision function. -/
def evaluate (inp : GroundingInput) : EvalResult :=
  if (collectReasons inp).isEmpty then
    { verdict := .grounded, reasons := [] }
  else
    { verdict := .refused, reasons := collectReasons inp }

/-! ## Formal Soundness & Fail-Closed Theorems -/

private theorem verdict_eq_refused_of_ne_grounded {v : Verdict} (h : v ≠ .grounded) :
    v = .refused := by
  cases v with
  | grounded => exact absurd rfl h
  | refused => rfl

theorem grounded_iff_all_invariants (inp : GroundingInput) :
    (evaluate inp).verdict = .grounded ↔
      inp.searchExecuted = true ∧
      inp.subjectMatched = true ∧
      inp.hasInlineCitations = true ∧
      inp.retrievedHits.isEmpty = false ∧
      inp.citations.isEmpty = false ∧
      allValidPageSpans inp = true ∧
      allCitationsRetrieved inp = true ∧
      allCitationsMeetThreshold inp = true := by
  unfold evaluate collectReasons
  cases hse : inp.searchExecuted <;>
    cases hsm : inp.subjectMatched <;>
    cases hic : inp.hasInlineCitations <;>
    cases hrh : inp.retrievedHits.isEmpty <;>
    cases hct : inp.citations.isEmpty <;>
    cases hps : allValidPageSpans inp <;>
    cases hcr : allCitationsRetrieved inp <;>
    cases hmt : allCitationsMeetThreshold inp <;>
    simp

theorem empty_citations_never_grounded (inp : GroundingInput)
    (h : inp.citations = []) : (evaluate inp).verdict = .refused := by
  apply verdict_eq_refused_of_ne_grounded
  intro hg
  have hall := (grounded_iff_all_invariants inp).mp hg
  have hne := hall.2.2.2.2.1
  simp [h] at hne

theorem empty_retrieved_hits_never_grounded (inp : GroundingInput)
    (h : inp.retrievedHits = []) : (evaluate inp).verdict = .refused := by
  apply verdict_eq_refused_of_ne_grounded
  intro hg
  have hall := (grounded_iff_all_invariants inp).mp hg
  have hne := hall.2.2.2.1
  simp [h] at hne

theorem unretrieved_citation_never_grounded (inp : GroundingInput) (c : CitedChunk)
    (hc : c ∈ inp.citations) (hunret : citationInRetrieved inp.retrievedHits c = false) :
    (evaluate inp).verdict = .refused := by
  apply verdict_eq_refused_of_ne_grounded
  intro hg
  have hall := (grounded_iff_all_invariants inp).mp hg
  have hret := hall.2.2.2.2.2.2.1
  unfold allCitationsRetrieved at hret
  have hc_true := List.all_eq_true.mp hret c hc
  rw [hunret] at hc_true
  cases hc_true

theorem below_threshold_citation_never_grounded (inp : GroundingInput) (c : CitedChunk)
    (hc : c ∈ inp.citations)
    (hlow : citationMeetsThreshold inp.minThresholdX1000 inp.retrievedHits c = false) :
    (evaluate inp).verdict = .refused := by
  apply verdict_eq_refused_of_ne_grounded
  intro hg
  have hall := (grounded_iff_all_invariants inp).mp hg
  have hthr := hall.2.2.2.2.2.2.2
  unfold allCitationsMeetThreshold at hthr
  have hc_true := List.all_eq_true.mp hthr c hc
  rw [hlow] at hc_true
  cases hc_true

theorem grounded_has_empty_reasons (inp : GroundingInput)
    (h : (evaluate inp).verdict = .grounded) : (evaluate inp).reasons = [] := by
  unfold evaluate at h ⊢
  split at h
  · simp_all
  · cases h

theorem refused_has_nonempty_reasons (inp : GroundingInput)
    (h : (evaluate inp).verdict = .refused) : (evaluate inp).reasons ≠ [] := by
  unfold evaluate at h ⊢
  split at h
  · cases h
  · rename_i hne
    simp [hne]
    intro hempty
    exact hne (by simp [hempty])

/-! ## Minimal Pure-Core JSON Parser & Serializer (Fail-Closed, Integer-Only) -/

private inductive JsonVal where
  | bool (b : Bool)
  | nat (n : Nat)
  | str (s : String)
  | arr (items : List JsonVal)
  | obj (entries : List (String × JsonVal))
  deriving Repr

private def skipWs (cs : List Char) : List Char :=
  match cs with
  | c :: rest =>
    if c == ' ' || c == '\t' || c == '\n' || c == '\r' then skipWs rest else cs
  | [] => []

private def parseStringChars (cs : List Char) (acc : List Char) :
    Except String (String × List Char) :=
  match cs with
  | [] => .error "UNTERMINATED_STRING"
  | '"' :: rest => .ok (String.ofList acc.reverse, rest)
  | '\\' :: esc :: rest =>
    match esc with
    | '"' => parseStringChars rest ('"' :: acc)
    | '\\' => parseStringChars rest ('\\' :: acc)
    | '/' => parseStringChars rest ('/' :: acc)
    | 'n' => parseStringChars rest ('\n' :: acc)
    | 'r' => parseStringChars rest ('\r' :: acc)
    | 't' => parseStringChars rest ('\t' :: acc)
    | _ => .error "UNSUPPORTED_ESCAPE"
  | '\\' :: [] => .error "UNTERMINATED_ESCAPE"
  | c :: rest => parseStringChars rest (c :: acc)

private def parseString (cs : List Char) : Except String (String × List Char) :=
  match skipWs cs with
  | '"' :: rest => parseStringChars rest []
  | _ => .error "EXPECTED_STRING"

private def isAsciiDigit (c : Char) : Bool :=
  '0' ≤ c && c ≤ '9'

private def parseNatLoop (cs : List Char) (acc : Nat) : Except String (Nat × List Char) :=
  match cs with
  | c :: rest =>
    if isAsciiDigit c then
      parseNatLoop rest (acc * 10 + (c.toNat - '0'.toNat))
    else if c == '.' || c == 'e' || c == 'E' then
      .error "NON_INTEGER_NUMBER"
    else
      .ok (acc, cs)
  | [] => .ok (acc, [])

private def parseNat (cs : List Char) : Except String (Nat × List Char) :=
  match cs with
  | c :: rest =>
    if isAsciiDigit c then
      parseNatLoop rest (c.toNat - '0'.toNat)
    else
      .error "EXPECTED_NONNEGATIVE_INT"
  | [] => .error "EXPECTED_NONNEGATIVE_INT"

mutual
  private def parseValue (fuel : Nat) (cs : List Char) :
      Except String (JsonVal × List Char) :=
    match fuel with
    | 0 => .error "JSON_PARSE_LIMIT_EXCEEDED"
    | fuel' + 1 =>
      match skipWs cs with
      | '"' :: rest => do
        let (s, rem) ← parseStringChars rest []
        pure (.str s, rem)
      | 't' :: 'r' :: 'u' :: 'e' :: rest => pure (.bool true, rest)
      | 'f' :: 'a' :: 'l' :: 's' :: 'e' :: rest => pure (.bool false, rest)
      | '[' :: rest => do
        let (items, rem) ← parseArrayItems fuel' rest []
        pure (.arr items, rem)
      | '{' :: rest => do
        let (entries, rem) ← parseObjectEntries fuel' rest []
        pure (.obj entries, rem)
      | c :: rest =>
        if isAsciiDigit c then do
          let (n, rem) ← parseNat (c :: rest)
          pure (.nat n, rem)
        else
          .error "UNSUPPORTED_OR_INVALID_JSON_VALUE"
      | [] => .error "UNEXPECTED_EOF"

  private def parseArrayItems (fuel : Nat) (cs : List Char) (acc : List JsonVal) :
      Except String (List JsonVal × List Char) :=
    match fuel with
    | 0 => .error "JSON_PARSE_LIMIT_EXCEEDED"
    | fuel' + 1 =>
      let cs' := skipWs cs
      match cs' with
      | ']' :: rest => pure (acc.reverse, rest)
      | _ => do
        let (val, afterVal) ← parseValue fuel' cs'
        let acc' := val :: acc
        match skipWs afterVal with
        | ',' :: rest =>
          match skipWs rest with
          | ']' :: _ => .error "TRAILING_COMMA"
          | _ => parseArrayItems fuel' rest acc'
        | ']' :: rest => pure (acc'.reverse, rest)
        | _ => .error "EXPECTED_COMMA_OR_CLOSE_BRACKET"

  private def parseObjectEntries (fuel : Nat) (cs : List Char)
      (acc : List (String × JsonVal)) :
      Except String (List (String × JsonVal) × List Char) :=
    match fuel with
    | 0 => .error "JSON_PARSE_LIMIT_EXCEEDED"
    | fuel' + 1 =>
      let cs' := skipWs cs
      match cs' with
      | '}' :: rest => pure (acc.reverse, rest)
      | _ => do
        let (key, afterKey) ← parseString cs'
        match skipWs afterKey with
        | ':' :: afterColon => do
          let (val, afterVal) ← parseValue fuel' afterColon
          if acc.any (fun kv => kv.1 == key) then
            .error s!"DUPLICATE_KEY:{key}"
          else
            let acc' := (key, val) :: acc
            match skipWs afterVal with
            | ',' :: rest =>
              match skipWs rest with
              | '}' :: _ => .error "TRAILING_COMMA"
              | _ => parseObjectEntries fuel' rest acc'
            | '}' :: rest => pure (acc'.reverse, rest)
            | _ => .error "EXPECTED_COMMA_OR_CLOSE_BRACE"
        | _ => .error "EXPECTED_COLON"
end

private def parseRootObject (raw : String) : Except String (List (String × JsonVal)) := do
  let fuel := raw.length * 4 + 16
  match ← parseValue fuel raw.toList with
  | (.obj entries, rem) =>
    match skipWs rem with
    | [] => pure entries
    | _ => .error "TRAILING_CHARACTERS"
  | (_, _) => .error "EXPECTED_JSON_OBJECT"

private def checkAllowedKeys (allowed : List String)
    (entries : List (String × JsonVal)) : Except String Unit := do
  for (k, _) in entries do
    if !allowed.contains k then
      throw s!"UNKNOWN_FIELD:{k}"

private def lookupBool (entries : List (String × JsonVal)) (key : String) :
    Except String Bool :=
  match entries.find? (fun kv => kv.1 == key) with
  | some (_, .bool b) => .ok b
  | some _ => .error s!"INVALID_BOOL_FIELD:{key}"
  | none => .error s!"MISSING_FIELD:{key}"

private def lookupNat (entries : List (String × JsonVal)) (key : String) :
    Except String Nat :=
  match entries.find? (fun kv => kv.1 == key) with
  | some (_, .nat n) => .ok n
  | some _ => .error s!"INVALID_INT_FIELD:{key}"
  | none => .error s!"MISSING_FIELD:{key}"

private def lookupNatOrDefault (entries : List (String × JsonVal)) (key : String)
    (defaultVal : Nat) : Except String Nat :=
  match entries.find? (fun kv => kv.1 == key) with
  | some (_, .nat n) => .ok n
  | some _ => .error s!"INVALID_INT_FIELD:{key}"
  | none => .ok defaultVal

private def lookupNonEmptyString (entries : List (String × JsonVal)) (key : String) :
    Except String String :=
  match entries.find? (fun kv => kv.1 == key) with
  | some (_, .str s) =>
    if s.isEmpty then .error s!"EMPTY_STRING_FIELD:{key}" else .ok s
  | some _ => .error s!"INVALID_STRING_FIELD:{key}"
  | none => .error s!"MISSING_FIELD:{key}"

private def lookupArray (entries : List (String × JsonVal)) (key : String) :
    Except String (List JsonVal) :=
  match entries.find? (fun kv => kv.1 == key) with
  | some (_, .arr items) => .ok items
  | some _ => .error s!"INVALID_ARRAY_FIELD:{key}"
  | none => .error s!"MISSING_FIELD:{key}"

private def retrievedHitKeys : List String :=
  ["chunk_id", "page_end", "page_start", "rel_path", "score_x1000"]

private def parseRetrievedChunk : JsonVal → Except String RetrievedChunk
  | .obj entries => do
    checkAllowedKeys retrievedHitKeys entries
    let chunkId ← lookupNonEmptyString entries "chunk_id"
    let relPath ← lookupNonEmptyString entries "rel_path"
    let pageStart ← lookupNat entries "page_start"
    let pageEnd ← lookupNat entries "page_end"
    let scoreX1000 ← lookupNat entries "score_x1000"
    pure {
      chunkId := chunkId
      relPath := relPath
      pageStart := pageStart
      pageEnd := pageEnd
      scoreX1000 := scoreX1000
    }
  | _ => .error "EXPECTED_RETRIEVED_HIT_OBJECT"

private def citationKeys : List String :=
  ["chunk_id", "page_end", "page_start", "rel_path"]

private def parseCitedChunk : JsonVal → Except String CitedChunk
  | .obj entries => do
    checkAllowedKeys citationKeys entries
    let chunkId ← lookupNonEmptyString entries "chunk_id"
    let relPath ← lookupNonEmptyString entries "rel_path"
    let pageStart ← lookupNat entries "page_start"
    let pageEnd ← lookupNat entries "page_end"
    pure {
      chunkId := chunkId
      relPath := relPath
      pageStart := pageStart
      pageEnd := pageEnd
    }
  | _ => .error "EXPECTED_CITATION_OBJECT"

private def allowedRootKeys : List String :=
  [ "citations"
  , "has_inline_citations"
  , "min_threshold_x1000"
  , "retrieved_hits"
  , "search_executed"
  , "subject_matched"
  ]

/-- Parse and validate raw JSON into a typed GroundingInput (fail-closed on any error). -/
def parseInput (raw : String) : Except String GroundingInput := do
  let entries ← parseRootObject raw
  checkAllowedKeys allowedRootKeys entries
  let searchExecuted ← lookupBool entries "search_executed"
  let subjectMatched ← lookupBool entries "subject_matched"
  let hasInlineCitations ← lookupBool entries "has_inline_citations"
  let minThresholdX1000 ←
    lookupNatOrDefault entries "min_threshold_x1000" defaultMinThresholdX1000
  let rawHits ← lookupArray entries "retrieved_hits"
  let retrievedHits ← rawHits.mapM parseRetrievedChunk
  let rawCitations ← lookupArray entries "citations"
  let citations ← rawCitations.mapM parseCitedChunk
  pure {
    searchExecuted := searchExecuted
    subjectMatched := subjectMatched
    hasInlineCitations := hasInlineCitations
    minThresholdX1000 := minThresholdX1000
    retrievedHits := retrievedHits
    citations := citations
  }

/-- End-to-end fail-closed JSON evaluation. -/
def evaluateJson (raw : String) : EvalResult :=
  match parseInput raw with
  | .ok inp => evaluate inp
  | .error err => { verdict := .refused, reasons := [err] }

theorem fail_closed_on_parse_error (raw : String) (err : String)
    (h : parseInput raw = .error err) :
    (evaluateJson raw).verdict = .refused := by
  simp [evaluateJson, h]

private def escapeJsonChar (c : Char) : String :=
  match c with
  | '"' => "\\\""
  | '\\' => "\\\\"
  | '\n' => "\\n"
  | '\r' => "\\r"
  | '\t' => "\\t"
  | _ => String.singleton c

private def escapeJsonString (s : String) : String :=
  s.toList.foldl (fun acc c => acc ++ escapeJsonChar c) ""

private def quoteJson (s : String) : String :=
  "\"" ++ escapeJsonString s ++ "\""

/-- Serialize EvalResult to deterministic sorted-key JSON matching docs/TOOLS_SPEC.md Section 4.2. -/
def EvalResult.toJson (res : EvalResult) : String :=
  let reasonsJson := String.intercalate "," (res.reasons.map quoteJson)
  "{\"reasons\":[" ++ reasonsJson ++ "],\"verdict\":" ++ quoteJson res.verdict.toJsonString ++ "}"

end ScholarDesk.GroundingKernel

def main : IO Unit := do
  let stdin ← IO.getStdin
  let raw ← stdin.readToEnd
  let result := ScholarDesk.GroundingKernel.evaluateJson raw
  IO.println result.toJson
