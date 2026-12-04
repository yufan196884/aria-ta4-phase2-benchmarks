/-
Print the real Lean command boundaries of each input file, one JSON line per file.

Usage (inside the verifier image, from the Mathlib project):
  lake env lean --run CommandSpans.lean FILE...

Each file is elaborated with Lean's own frontend after its import header, so notation,
namespaces and options declared in the file are honoured. Spans are UTF-8 byte
offsets [start, stop) of each command's syntax, excluding trailing whitespace.
Imports are processed once per distinct header (importing Mathlib per file would
exhaust memory).
-/
import Lean
open Lean Elab

abbrev HeaderCache := IO.Ref (Array (String × Environment × MessageLog))

def spansOf (cache : HeaderCache) (input : String) (fileName : String) : IO Json := do
  let inputCtx := Parser.mkInputContext input fileName
  let (header, parserState, messages) ← Parser.parseHeader inputCtx
  let key := toString header
  let (env, messages) ← match (← cache.get).find? (·.1 == key) with
    | some (_, env, msgs) => pure (env, msgs)
    | none => do
      let (env, msgs) ← processHeader header {} messages inputCtx
      cache.modify (·.push (key, env, msgs))
      pure (env, msgs)
  let s ← IO.processCommands inputCtx parserState (Command.mkState env messages {})
  let spans := s.commands.filterMap fun stx =>
    match stx.getPos?, stx.getTailPos? with
    | some p, some q => some (Json.arr #[toJson p.byteIdx, toJson q.byteIdx])
    | _, _ => none
  let headerEnd := parserState.pos.byteIdx
  return Json.mkObj [("file", toJson fileName), ("header_end", toJson headerEnd),
                     ("spans", Json.arr spans)]

unsafe def main (args : List String) : IO Unit := do
  Lean.initSearchPath (← Lean.findSysroot)
  enableInitializersExecution
  let cache ← IO.mkRef #[]
  for file in args do
    let input ← IO.FS.readFile file
    IO.println (← spansOf cache input file).compress
