# Boxing analytics schema (layers, entities, evidence)

Goal: from single movements up to multi-minute analyst-style breakdowns (e.g. *The Modern Martial Artist*: "Lewis had
a jab for all occasions", "How Trinidad threw forward hooks to split the guard", "How Lewis destroyed Tyson's
peek-a-boo") for **any** boxer, with every claim backed by measurable evidence.

## Layers
| Layer | What | Examples | Source |
|---|---|---|---|
| **L0 Signals** | per-frame 3D bodies of both fighters, positions, camera, audio | skeletons, landmarks, ring position | pipeline |
| **L1 Actions** | atomic actions with attributes | punch (type, hand, **target region**), defence (type), guard state, footwork, feint, clinch | rules (sport pack) |
| **L2 Exchanges** | attacker action ↔ defender response + outcome | jab → slip (landed? no) → counter cross | pairing of both fighters' L1 in time windows |
| **L3 Patterns** | recurring structures across exchanges | setups (feint→hook), counters, traps (bait repeated), entries/exits, V-step, rhythm breaks | sequence mining + library definitions |
| **L4 Phases & tactics** | intervals with a tactical state | range (outside/mid/inside/clinch), ring position (centre/ropes/corner), initiative, pressure vs. retreat, adjustments over rounds | segmentation of L0–L3 |
| **L5 Insights** | analyst-style claims with evidence | "B's peek-a-boo slips are beaten by A's jab to the chest: 14/18 slips met by a check hook" | claim templates + evidence queries |

## L1 actions (attributes)
- **Punch:** type (1–6, overhand, check hook, shovel…), hand, **target region** (head: chin/temple/top · body:
  solar plexus/liver/ribs/arms-gloves), **variant** (jab: range-finder, pawing/blinding, power, step-in, check,
  up-jab, double/triple), outcome (landed / blocked / parried / slipped / missed; with probability), speed etc.
- **Defence:** slip (in/out), roll/duck, pull/lean back, block/cover (high guard, earmuffs), parry/catch, shoulder roll,
  clinch, footwork exit (step back, pivot, lateral, L-step), counter-ready (returns fire within X ms).
- **Guard state** (per frame, continuous + label): high guard, peek-a-boo, Philly shell / shoulder roll, long guard
  (extended lead), low hands, cross-arm; **tightness** (fist→chin, elbow→ribs distances), **height**, **distance**
  of the guard from the face (close/distant), lead-hand position (extended / at cheek / low).
- **Footwork:** stance, switch, step F/B/L/R, pivot, V-step, pendulum, shuffle, cut-off step.
- **Feint:** incomplete punch, shoulder/hip/hand/foot feint (onset without extension), level change.

## Statistics (per fighter, round, fight; computed from L1–L2)
Thrown / landed / blocked / slipped by punch type and **target region** · connect % · jabs vs power punches ·
defence rate by attacker punch type (**how many shots defended, with what defence**) · counters per exchange ·
guard usage time by type · distance covered (calibrated or odometry) · time per range and ring zone ·
output per round, bursts, pauses · predictability (transition entropy) · tells (pre-punch movements).
Note: "landed" from video needs contact estimation (fist path vs opponent body region + opponent head/body
displacement); it carries a probability and is validated against official punch stats where available.

## External inputs (all time-aligned)
- **Commentary audio** → speech-to-text with timestamps → mentions ("big right hand", "he's switching southpaw")
  → aligned to events with a learned **delay** (commentary lags the action ~0.5–3 s; estimated by matching mentions
  to detected events) → weak labels + interpretation hints.
- **Analyst breakdowns** (e.g. TMMA transcripts): Claude extracts **concepts** (named patterns, claims, causal
  stories) → concept library entries with measurable signatures → validated on the same fights.
- **Official stats** (punch counts per round) → validation of L1/L2.

## Entities (database)
`fighters` (bio, height/reach, stance, styles) · `trainers` + `lineage` (trainer–fighter, fighter→trainer) ·
`styles` (peek-a-boo, Philly shell, out-boxer…) · `fights` · `rounds` · `clips/shots` (camera kind, time base,
replay mapping) · `tracks` · `events` (L1, kind + attributes JSON) · `exchanges` (L2: attacker/defender events,
outcome, latency) · `patterns` (L3 definitions) + `pattern_hits` · `phases` (L4 intervals) · `insights` (L5:
claim, template, evidence query, event ids, counts, confidence, source: system / analyst / commentator) ·
`annotations` (commentary/analyst text with aligned time) · `concepts` (library of named ideas with signatures).

## How analyst concepts become reusable
1. Collect breakdowns (transcripts + the fights they analyse).
2. Claude extracts each concept as: name, description, **preconditions** (e.g. opponent uses peek-a-boo),
   **signature** in L1–L4 terms (e.g. "jab to the chest when opponent's head drops below the shoulder line"),
   **effect** claimed (e.g. "stops entries"), and source + timestamps.
3. The signature becomes a query over the schema; it is checked on the analysed fight (does the data show it?).
4. Validated concepts run on every other boxer → "this fighter uses Lewis' jab-to-chest answer 12 times".
5. Insight templates combine concepts with statistics into the multi-minute narrative structure
   (thesis → evidence clips → counter-strategy → adjustment).
