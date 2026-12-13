# Knowledge tree + tutorials

Hierarchy that targets research and produces step-by-step tutorials (technique, execution, intention).

```
Discipline (boxing)
└─ Style / school (peek-a-boo, Philly shell, out-boxing, Mexican style …)
   ├─ Trainers (lineage: Cus D'Amato → Kevin Rooney / Teddy Atlas …; fighters who became trainers)
   └─ Fighters (Mike Tyson, Floyd Patterson …)
      └─ Techniques: single actions + combinations (in the style's OWN numbering system, e.g. peek-a-boo numbers,
         mapped to our neutral punch types 1–6 / defence / footwork) + defensive moves + footwork patterns
         └─ Variants (context: range, opponent guard, setup) → phases → intention, cues, faults, drills
```
Each node collects **sources**, and statements are attributed: *what the trainer said* (e.g. D'Amato on a punch),
*how the fighter explains it* (interviews, seminars), *analyst breakdowns* (e.g. TMMA), *science*. Each statement is
tagged with node + level (fundamental / style / fighter-specific) + source (link + timestamp / book + page).

## Technique node (YAML, filled by research)
```yaml
id: boxing/peekaboo/tyson/combo_<style-number>      # e.g. the "6+8" the user mentioned, numbers per style system
discipline: boxing
style: peekaboo
fighter: mike_tyson                 # null = style-level technique
trainers: [cus_damato, kevin_rooney]
numbering: {system: damato_peekaboo, code: "6-8", neutral: ["?", "?"]}   # confirmed in research
actions: [{neutral: rear_hook, target: body}, {neutral: lead_hook, target: head}]   # example shape only
context: {range: mid, opponent_guard: high, setup: slip_right}
phases:
  - id: setup
    intent: "…"                      # what you are trying to do
    execution: "…"                   # what the body does (feet, hips, shoulders, hands, head)
    weight: "…"
    tension: {braced: [], relaxed: []}
    think: "…"                       # the mental cue / focus during this phase
    checkpoints: [hip_rotation_deg >= 20, chin_above_shoulders <= …]   # measurable, from our parameters
  - id: execution …
  - id: recovery …
faults: [{id: …, signature: "…", fix_cue: "…"}]
drills: [{name: "…", steps: ["…"]}]
sources:
  - {who: cus_damato, kind: trainer, ref: "<book/video>", t: "…", claim: "…"}
  - {who: mike_tyson, kind: fighter, ref: "<interview>", t: "…", claim: "…"}
  - {who: tmma, kind: analyst, ref: "<video>", t: "…", claim: "…"}
reference_clips: [{fight: "…", t: "…"}]    # ingested pro clips showing it (3D ghosts for comparison)
```

## Tutorial structure (generated from a technique node, step by step)
1. **What & why**: the idea of the technique, when to use it (context, style), who made it famous.
2. **Starting position**: stance, guard, weight; 3D demo (fighter ghost) + checkpoints.
3. **Phase by phase**: intention → execution → what to think → what to feel (tension/relaxation); slow-motion 3D of the
   pro, joint trails on the parts that matter in this phase.
4. **Common faults** and their fixes (cue per fault).
5. **Drills**: progressions from shadow to bag to pads.
6. **Your attempt**: record → same pipeline → your 3D next to the pro (time-aligned) → checkpoint-by-checkpoint
   feedback → the cue that fixes your biggest deviation → retest; cue effectiveness is tracked per user.

Research per node is targeted: "D'Amato on <technique>", "Tyson explains <technique>", "<analyst> breakdown of
<fighter> <technique>". Conflicting statements are kept side by side with their sources.
