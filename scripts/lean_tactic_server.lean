/-
  scripts/lean_tactic_server.lean — Persistent Stateful Lean 4 Tactic JSON-RPC Server
  For LiTorch (`lib/lean.scm`) and Proof World Model (PWM) training / tree search.

  Protocol (1 JSON object per line on stdin -> 1 JSON object per line on stdout):
    {"cmd":"ping"}
    {"cmd":"start","goal":"∀ a b : Nat, a + b = b + a"}
    {"cmd":"tactic","state_id":0,"tactic":"intro a b"}
    {"cmd":"clear"}
    {"cmd":"quit"}

  Every `state_id` is an immutable snapshot of (Core.State, Meta.State, Term.State, goals),
  enabling O(1) branching and backtracking for MCTS / Best-First / World-Model search!
-/

import Lean

open Lean
open Lean.Meta
open Lean.Elab
open Lean.Elab.Term
open Lean.Elab.Tactic

structure SavedProofState where
  rootMVar   : MVarId
  goals      : List MVarId
  coreState  : Core.State
  metaState  : Meta.State
  termState  : Term.State

structure ServerState where
  env     : Environment
  nextId  : Nat := 0
  states  : Std.HashMap Nat SavedProofState := {}

def formatGoal (mvarId : MVarId) : MetaM String := do
  let fmt ← Meta.ppGoal mvarId
  return fmt.pretty

def formatGoals (goals : List MVarId) : MetaM (List String) := do
  goals.mapM formatGoal

def collectErrorMessages (coreSt : Core.State) : IO (List String) := do
  let mut errs : List String := []
  for msg in coreSt.messages.toList do
    if msg.severity == MessageSeverity.error then
      let s ← msg.toString
      errs := errs ++ [s.trimAscii.toString]
  return errs

def mkCoreCtx (fileName : String := "<litorch>") : Core.Context := {
  fileName := fileName
  fileMap := FileMap.ofString ""
  maxHeartbeats := 400000
}

def handleStart (srv : ServerState) (goalStr : String) : IO (ServerState × Json) := do
  match Parser.runParserCategory srv.env `term goalStr "<goal>" with
  | .error err =>
    return (srv, Json.mkObj [("ok", false), ("error", s!"parse error: {err}")])
  | .ok stx =>
    let coreCtx := mkCoreCtx "<goal>"
    let coreSt0 : Core.State := { env := srv.env }
    let metaCtx : Meta.Context := {}
    let metaSt0 : Meta.State := {}
    let termCtx : Term.Context := { declName? := some `_litorch_goal }
    let termSt0 : Term.State := {}
    let act : TermElabM (MVarId × List String) := do
      let goalType ← Term.elabType stx
      Term.synthesizeSyntheticMVarsNoPostponing
      let goalType ← instantiateMVars goalType
      let mvarExpr ← Meta.mkFreshExprSyntheticOpaqueMVar goalType `_litorch_goal
      let mvarId := mvarExpr.mvarId!
      let gStrs ← formatGoals [mvarId]
      return (mvarId, gStrs)
    try
      let ((((mvarId, gStrs), termSt1), metaSt1), coreSt1) ←
        ((act.run termCtx termSt0).run metaCtx metaSt0).toIO coreCtx coreSt0
      let errs ← collectErrorMessages coreSt1
      if !errs.isEmpty then
        return (srv, Json.mkObj [("ok", false), ("error", String.intercalate "; " errs)])
      let sid := srv.nextId
      let saved : SavedProofState := {
        rootMVar := mvarId
        goals := [mvarId]
        coreState := { coreSt1 with messages := {} }
        metaState := metaSt1
        termState := termSt1
      }
      let srv' := { srv with nextId := sid + 1, states := srv.states.insert sid saved }
      let resp := Json.mkObj [
        ("ok", true),
        ("state_id", sid),
        ("goals", toJson gStrs),
        ("num_goals", gStrs.length),
        ("solved", false)
      ]
      return (srv', resp)
    catch e =>
      return (srv, Json.mkObj [("ok", false), ("error", toString e)])

def handleTactic (srv : ServerState) (sid : Nat) (tacStr : String) : IO (ServerState × Json) := do
  let some saved := srv.states.get? sid
    | return (srv, Json.mkObj [("ok", false), ("error", s!"unknown state_id {sid}")])
  if saved.goals.isEmpty then
    return (srv, Json.mkObj [("ok", false), ("error", "no open goals (already solved)")])
  match Parser.runParserCategory saved.coreState.env `tactic tacStr "<tactic>" with
  | .error err =>
    return (srv, Json.mkObj [("ok", false), ("error", s!"tactic parse error: {err}")])
  | .ok stx =>
    let coreCtx := mkCoreCtx "<tactic>"
    let coreSt0 := { saved.coreState with messages := {} }
    let metaCtx : Meta.Context := {}
    let termCtx : Term.Context := { declName? := some `_litorch_goal }
    let tacCtx : Tactic.Context := { elaborator := .anonymous }
    let tacSt0 : Tactic.State := { goals := saved.goals }
    let act : TermElabM (List MVarId × List String × Bool × Option String) := do
      let ((), tacSt1) ← (evalTactic stx).run tacCtx |>.run tacSt0
      Term.synthesizeSyntheticMVarsNoPostponing
      let remaining ← tacSt1.goals.filterM fun g => do
        return !(← g.isAssigned)
      if remaining.isEmpty then
        -- Full kernel-grade check: no sorry, no leftover metavars, valid type!
        let proof ← instantiateMVars (mkMVar saved.rootMVar)
        if proof.hasSorry then
          return (remaining, [], false, some "proof contains sorry")
        if proof.hasExprMVar then
          return (remaining, [], false, some "proof contains unassigned metavariables")
        Meta.check proof
        return ([], [], true, none)
      else
        let gStrs ← formatGoals remaining
        return (remaining, gStrs, false, none)
    try
      let ((((remaining, gStrs, solved, reject?), termSt1), metaSt1), coreSt1) ←
        ((act.run termCtx saved.termState).run metaCtx saved.metaState).toIO coreCtx coreSt0
      let errs ← collectErrorMessages coreSt1
      if !errs.isEmpty then
        return (srv, Json.mkObj [("ok", false), ("error", String.intercalate "; " errs)])
      if let some rej := reject? then
        return (srv, Json.mkObj [("ok", false), ("error", rej)])
      let newSid := srv.nextId
      let newSaved : SavedProofState := {
        rootMVar := saved.rootMVar
        goals := remaining
        coreState := { coreSt1 with messages := {} }
        metaState := metaSt1
        termState := termSt1
      }
      let srv' := { srv with nextId := newSid + 1, states := srv.states.insert newSid newSaved }
      let resp := Json.mkObj [
        ("ok", true),
        ("state_id", newSid),
        ("parent_id", sid),
        ("goals", toJson gStrs),
        ("num_goals", gStrs.length),
        ("solved", solved)
      ]
      return (srv', resp)
    catch e =>
      return (srv, Json.mkObj [("ok", false), ("error", toString e)])

unsafe def main (args : List String) : IO Unit := do
  initSearchPath (← findSysroot)
  enableInitializersExecution
  let imports : Array Import :=
    if args.isEmpty then #[{ module := `Init }]
    else args.toArray.map fun m => { module := m.toName }
  let env ← importModules imports {} (trustLevel := 0) (loadExts := true)
  let mut srv : ServerState := { env := env }
  let stdin ← IO.getStdin
  let stdout ← IO.getStdout
  while true do
    let line ← stdin.getLine
    if line.isEmpty then break
    let trimmed := line.trimAscii.toString
    if trimmed.isEmpty then continue
    match Json.parse trimmed with
    | .error err =>
      stdout.putStrLn (Json.mkObj [("ok", false), ("error", s!"json parse error: {err}")]).compress
      stdout.flush
    | .ok req =>
      let cmd := (req.getObjValAs? String "cmd").toOption.getD ""
      match cmd with
      | "quit" =>
        stdout.putStrLn (Json.mkObj [("ok", true), ("bye", true)]).compress
        stdout.flush
        break
      | "ping" =>
        stdout.putStrLn (Json.mkObj [("ok", true), ("lean_version", Lean.versionString)]).compress
        stdout.flush
      | "clear" =>
        srv := { srv with states := {}, nextId := 0 }
        stdout.putStrLn (Json.mkObj [("ok", true), ("cleared", true)]).compress
        stdout.flush
      | "start" =>
        let goalStr := (req.getObjValAs? String "goal").toOption.getD ""
        let (srv', resp) ← handleStart srv goalStr
        srv := srv'
        stdout.putStrLn resp.compress
        stdout.flush
      | "tactic" =>
        let sid := (req.getObjValAs? Nat "state_id").toOption.getD 999999999
        let tacStr := (req.getObjValAs? String "tactic").toOption.getD ""
        let (srv', resp) ← handleTactic srv sid tacStr
        srv := srv'
        stdout.putStrLn resp.compress
        stdout.flush
      | other =>
        stdout.putStrLn (Json.mkObj [("ok", false), ("error", s!"unknown cmd: {other}")]).compress
        stdout.flush
