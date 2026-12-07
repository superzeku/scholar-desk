/-
  ScholarDesk Pure Lean 4 Core FileSafetyKernel
  Binding Contract: docs/TOOLS_SPEC.md Section 4.1

  Constraints:
  - Pure Lean 4 Core (Init) ONLY.
  - Structurally unrepresentable HardDelete: SafeOp only allows move | rename | archive.
  - All Ring-1 safety invariants formally proven without escape hatches.
  - Fail-closed stdin/stdout JSON CLI with zero filesystem or network side effects.
-/

namespace ScholarDesk.FileSafetyKernel

/-- Reversible file operations only. Destructive deletion is structurally unrepresentable. -/
inductive SafeOp where
  | move
  | rename
  | archive
  deriving Repr, DecidableEq, BEq

def SafeOp.fromString? : String → Option SafeOp
  | "move" => some .move
  | "rename" => some .rename
  | "archive" => some .archive
  | _ => none

/-- Input preconditions matching docs/TOOLS_SPEC.md Section 4.1. -/
structure SafetyInput where
  opType : SafeOp
  srcInsideVault : Bool
  dstInsideVault : Bool
  srcExists : Bool
  dstExists : Bool
  rollbackLogged : Bool
  humanApproved : Bool
  deriving Repr, DecidableEq

/-- Kernel verdict: ALLOW only when all Ring-1 and Ring-4 invariants hold; otherwise BLOCK. -/
inductive Verdict where
  | allow
  | block
  deriving Repr, DecidableEq

def Verdict.toJsonString : Verdict → String
  | .allow => "ALLOW"
  | .block => "BLOCK"

/-- Deterministic kernel evaluation result. -/
structure EvalResult where
  verdict : Verdict
  reasons : List String
  deriving Repr, DecidableEq

/-- Collect all violated safety preconditions in deterministic order. -/
def collectReasons (inp : SafetyInput) : List String :=
  (if !inp.srcInsideVault then ["SRC_OUTSIDE_VAULT"] else []) ++
  (if !inp.dstInsideVault then ["DST_OUTSIDE_VAULT"] else []) ++
  (if !inp.srcExists then ["SRC_NOT_FOUND"] else []) ++
  (if inp.dstExists then ["DST_ALREADY_EXISTS"] else []) ++
  (if !inp.rollbackLogged then ["ROLLBACK_NOT_LOGGED"] else []) ++
  (if !inp.humanApproved then ["HUMAN_APPROVAL_REQUIRED"] else [])

/-- Core fail-closed safety decision function. -/
def evaluate (inp : SafetyInput) : EvalResult :=
  if (collectReasons inp).isEmpty then
    { verdict := .allow, reasons := [] }
  else
    { verdict := .block, reasons := collectReasons inp }

/-! ## Formal Soundness & Fail-Closed Theorems -/

theorem allow_iff_all_invariants (inp : SafetyInput) :
    (evaluate inp).verdict = .allow ↔
      inp.srcInsideVault = true ∧
      inp.dstInsideVault = true ∧
      inp.srcExists = true ∧
      inp.dstExists = false ∧
      inp.rollbackLogged = true ∧
      inp.humanApproved = true := by
  cases inp with
  | mk op srcIn dstIn srcEx dstEx rb ha =>
    cases srcIn <;> cases dstIn <;> cases srcEx <;> cases dstEx <;> cases rb <;> cases ha <;>
      simp [evaluate, collectReasons]

theorem allow_implies_src_inside_vault (inp : SafetyInput)
    (h : (evaluate inp).verdict = .allow) : inp.srcInsideVault = true :=
  ((allow_iff_all_invariants inp).mp h).1

theorem allow_implies_dst_inside_vault (inp : SafetyInput)
    (h : (evaluate inp).verdict = .allow) : inp.dstInsideVault = true :=
  ((allow_iff_all_invariants inp).mp h).2.1

theorem allow_implies_src_exists (inp : SafetyInput)
    (h : (evaluate inp).verdict = .allow) : inp.srcExists = true :=
  ((allow_iff_all_invariants inp).mp h).2.2.1

theorem allow_implies_no_overwrite (inp : SafetyInput)
    (h : (evaluate inp).verdict = .allow) : inp.dstExists = false :=
  ((allow_iff_all_invariants inp).mp h).2.2.2.1

theorem allow_implies_rollback_logged (inp : SafetyInput)
    (h : (evaluate inp).verdict = .allow) : inp.rollbackLogged = true :=
  ((allow_iff_all_invariants inp).mp h).2.2.2.2.1

theorem allow_implies_human_approved (inp : SafetyInput)
    (h : (evaluate inp).verdict = .allow) : inp.humanApproved = true :=
  ((allow_iff_all_invariants inp).mp h).2.2.2.2.2

theorem all_ops_are_reversible (op : SafeOp) :
    op = .move ∨ op = .rename ∨ op = .archive := by
  cases op with
  | move => exact Or.inl rfl
  | rename => exact Or.inr (Or.inl rfl)
  | archive => exact Or.inr (Or.inr rfl)

theorem allow_has_empty_reasons (inp : SafetyInput)
    (h : (evaluate inp).verdict = .allow) : (evaluate inp).reasons = [] := by
  unfold evaluate at h ⊢
  split at h
  · simp_all
  · cases h

theorem block_has_nonempty_reasons (inp : SafetyInput)
    (h : (evaluate inp).verdict = .block) : (evaluate inp).reasons ≠ [] := by
  unfold evaluate at h ⊢
  split at h
  · cases h
  · rename_i hne
    simp [hne]
    intro hempty
    exact hne (by simp [hempty])

/-! ## Minimal Pure-Core JSON Parser & Serializer (Fail-Closed) -/

private inductive JsonVal where
  | bool (b : Bool)
  | str (s : String)
  deriving Repr, DecidableEq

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

private def parseValue (cs : List Char) : Except String (JsonVal × List Char) :=
  match skipWs cs with
  | '"' :: rest => do
    let (s, rem) ← parseStringChars rest []
    pure (.str s, rem)
  | 't' :: 'r' :: 'u' :: 'e' :: rest => pure (.bool true, rest)
  | 'f' :: 'a' :: 'l' :: 's' :: 'e' :: rest => pure (.bool false, rest)
  | _ => .error "UNSUPPORTED_OR_INVALID_JSON_VALUE"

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
        let (val, afterVal) ← parseValue afterColon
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

private def parseFlatObject (raw : String) : Except String (List (String × JsonVal)) := do
  let cs := skipWs raw.toList
  match cs with
  | '{' :: rest => do
    let (entries, rem) ← parseObjectEntries (raw.length + 1) rest []
    match skipWs rem with
    | [] => pure entries
    | _ => .error "TRAILING_CHARACTERS"
  | _ => .error "EXPECTED_JSON_OBJECT"

private def lookupBool (entries : List (String × JsonVal)) (key : String) :
    Except String Bool :=
  match entries.find? (fun kv => kv.1 == key) with
  | some (_, .bool b) => .ok b
  | some (_, .str _) => .error s!"INVALID_BOOL_FIELD:{key}"
  | none => .error s!"MISSING_FIELD:{key}"

private def lookupOpType (entries : List (String × JsonVal)) : Except String SafeOp :=
  match entries.find? (fun kv => kv.1 == "op_type") with
  | some (_, .str s) =>
    match SafeOp.fromString? s with
    | some op => .ok op
    | none => .error "UNSUPPORTED_OP_TYPE"
  | some (_, .bool _) => .error "INVALID_STRING_FIELD:op_type"
  | none => .error "MISSING_FIELD:op_type"

private def allowedKeys : List String :=
  [ "dst_exists"
  , "dst_inside_vault"
  , "human_approved"
  , "op_type"
  , "rollback_logged"
  , "src_exists"
  , "src_inside_vault"
  ]

/-- Parse and validate raw JSON into a typed SafetyInput (fail-closed on any schema violation). -/
def parseInput (raw : String) : Except String SafetyInput := do
  let entries ← parseFlatObject raw
  for (k, _) in entries do
    if !allowedKeys.contains k then
      throw s!"UNKNOWN_FIELD:{k}"
  let opType ← lookupOpType entries
  let srcInsideVault ← lookupBool entries "src_inside_vault"
  let dstInsideVault ← lookupBool entries "dst_inside_vault"
  let srcExists ← lookupBool entries "src_exists"
  let dstExists ← lookupBool entries "dst_exists"
  let rollbackLogged ← lookupBool entries "rollback_logged"
  let humanApproved ← lookupBool entries "human_approved"
  pure {
    opType := opType
    srcInsideVault := srcInsideVault
    dstInsideVault := dstInsideVault
    srcExists := srcExists
    dstExists := dstExists
    rollbackLogged := rollbackLogged
    humanApproved := humanApproved
  }

/-- End-to-end fail-closed JSON evaluation. -/
def evaluateJson (raw : String) : EvalResult :=
  match parseInput raw with
  | .ok inp => evaluate inp
  | .error err => { verdict := .block, reasons := [err] }

theorem fail_closed_on_parse_error (raw : String) (err : String)
    (h : parseInput raw = .error err) :
    (evaluateJson raw).verdict = .block := by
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

/-- Serialize EvalResult to deterministic sorted-key JSON matching docs/TOOLS_SPEC.md Section 4.1. -/
def EvalResult.toJson (res : EvalResult) : String :=
  let reasonsJson := String.intercalate "," (res.reasons.map quoteJson)
  "{\"reasons\":[" ++ reasonsJson ++ "],\"verdict\":" ++ quoteJson res.verdict.toJsonString ++ "}"

end ScholarDesk.FileSafetyKernel

def main : IO Unit := do
  let stdin ← IO.getStdin
  let raw ← stdin.readToEnd
  let result := ScholarDesk.FileSafetyKernel.evaluateJson raw
  IO.println result.toJson
