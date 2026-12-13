# UI & user journey

## How it runs
- **A local web app.** A Python backend (FastAPI) runs on the laptop: pipeline jobs, SQLite DB, Claude calls. The UI opens in the browser at `http://localhost:8000`.
  Started with one double-click (`Start Movement Analysis.bat` / desktop shortcut). It can be wrapped as a desktop window later (pywebview/Tauri); nothing else changes.
- **Phone → laptop without cables:** the app shows a **QR code**; scanning it on the iPhone opens an upload page served by the same local server over Wi-Fi.
  Record (or pick from Photos) → upload directly into the session. Alternative: a watched folder (iCloud Drive / OneDrive) for auto-import.
- **Claude inside the app:**
  - **Claude API** for quick jobs: uncertain labels, session analysis text, "Ask Claude" chat, athlete lookups.
  - **Claude Code** (headless, `claude -p` with `sport_packs/_recipe/SETUP_PIPELINE.md`) for heavy jobs that write code and files: setting up a new sport, new metrics.
- **Frontend:** React (Vite) + the three.js viewer as a component. The current `viewer/index.html` becomes that component.
- **Videos:** my own videos stay local (my choice: keep or delete after analysis). Pro videos are always deleted after analysis.

## Navigation (left sidebar)
```
 ┌───────────────┐
 │ ● Home        │  overview, "Start training", today's focus cue
 │ ▶ Train       │  new session: upload / phone QR / (later) live
 │ ☰ Sessions    │  my history, each with a report
 │ ★ Library     │  pros, instructors, clips (links only)
 │ ⇄ Compare     │  me vs. pro / style, ghost overlay, heatmaps
 │ ✋ Moves       │  technique cards: phases, intent, cues, demos
 │ 📈 Progress    │  parameters over time, cue effectiveness
 │───────────────│
 │ 💬 Ask Claude  │  drawer, available on every screen, knows the current context
 │ ⚙ Settings    │  profile, sports, camera guide, API key, storage, GPU
 └───────────────┘
 Top bar: sport switcher [Boxing ▾]  ·  job progress indicator
```

## First launch (onboarding: 4 screens, about 3 minutes)
1. **Choose your sport.** Cards: *Boxing ✓ ready* · *+ Add a sport*.
   *Add a sport* starts the **sport-setup pipeline** (research → files → environment → validation) as a background job, with a step list.
   The user only confirms the environment preview ("is this a proper ring / platform?") and a few keyframes.
2. **Your profile:** name, height, reach (or *"measure me"*: a 5 s T-pose video), stance, level,
   style interest (*classic*, *peek-a-boo*, *out-boxer*… or *"not sure: find my style later"*).
3. **How to film:** an animated diagram (phone at hip height, 3–4 m away, 45° front-side, **whole body in frame**, slo-mo 120/240 fps for punches).
   **Test shot:** record 3 s → the app checks full body, lighting and fps → green ✓ or a concrete fix ("step back 1 m").
4. **Done → Home.**

## Flow A: Analyse my training (the main loop)
```
Train ─► [Upload] or [Phone QR] ─► drill type (shadowboxing / bag / pads / sparring / "jab drill")
      ─► Processing (step list; can leave the screen) ─► Quick review (only if needed) ─► Session report ─► Retest
```
**Quick review**, at most 3–4 clicks and skipped when nothing is unclear:
- *"Which one is you?"* only when more than 1 person is tracked (the person-selection screen).
- Usable segments on a timeline: partial-body stretches are greyed out automatically.
- Time base: phone files carry their fps, so real time vs. slo-mo is set automatically; only unknown sources ask.
- Uncertain actions (confidence < 0.5): small cards with a looping 1 s clip, *"Jab or lead hook?"* → one click. Answers train the classifier.

**Session report** (one screen, three zones):
```
 ┌─────────────────────────────────────────────┬──────────────────────────┐
 │  VIDEO + OVERLAY   ⇆   3D VIEWER (ring)      │  SUMMARY                 │
 │  (synced; toggle or side by side)           │  92 punches · 1: 41 2: 28 │
 │                                             │  top combos: 1-2, 1-1-2   │
 │                                             │  rate 3.1/s → 2.2/s (fatigue)│
 ├─────────────────────────────────────────────┤  FINDINGS (max 3)        │
 │ timeline: 1 1 2 │1-2-3│ 1 2 ... combo bands │  ① Arm punching on 2      │
 │ [▶] [½×] [¼×] [frame]  [ghost: Canelo ▾]     │    hip turn 9° (pros 25–40)│
 └─────────────────────────────────────────────┤    cue: "squash the bug…" │
                                               │    [Retest this]          │
 Click a punch token → drawer: parameters vs. pro range, 3D replay of just that punch, instructor demo │
```
**Retest:** record the same drill → before/after on the same parameters → the cue's effectiveness is stored for me.

## Flow B: Add a pro reference
```
Library ─► [+ Add clip] ─► paste link ─► embedded player: drag IN/OUT (Claude can suggest ranges)
        ─► athlete name (autocomplete; Claude fetches height/reach with source → confirm)
        ─► click athlete (+ opponent) on the person-selection frame ─► time base (replays flagged automatically)
        ─► processed in background → video deleted → appears in the athlete's page
```
**Athlete page:** tabs **Profile** (mode 1: what he does) · **Signature** (mode 2: vs. pros / his style cluster) ·
**Weak spots** (mode 3: candidates with evidence + confidence) · **Patterns** ("opponent jabs → he slips right + hook, 68 %") · **Clips**.
**Instructor page:** their cues (by school), the demonstration clips in 3D, which of my faults they address.

## Flow C: Compare
Pick **me** + **a pro / a style cluster / my past self** → pick an action (*cross*) → views:
3D ghost overlay (time-aligned) · tennis-style parameter heatmap · parameter cards with ranges.

## Flow D: Moves (technique library)
Card per action: phases, intent, weight, tension/relaxation, breathing, cues.
Filter **Fundamentals** vs. **Style: peek-a-boo / Philly shell / …**. Instructor demo in 3D, plus *"my numbers on this move"*.

## Flow E: Ask Claude
A drawer on every screen. It knows the context (session, selected punch, athlete) and can query the DB:
*"Why is my cross slower in round 3?"*, *"Show me Tyson's counters after a jab"*, which opens the matching 3D replays.

## Settings
Profile & body measurements · **Sports** (installed packs, *Add a sport*) · camera guide · Claude API key / Claude Code path ·
storage (keep my own videos? cache size) · GPU / 3D model choice.

## Build order for the UI
1. **v0.1:** backend + Train (upload) + processing + session report with overlay video + 3D viewer.
2. **v0.2:** phone QR upload, quick review cards, Moves cards.
3. **v0.3:** Library / add pro clip, athlete pages (modes 1–3).
4. **v0.4:** Compare, Progress, Ask Claude drawer.
5. **v0.5:** *Add a sport* (setup pipeline via Claude Code).
