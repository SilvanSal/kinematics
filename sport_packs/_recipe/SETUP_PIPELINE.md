# Sport-pack setup pipeline (instructions for Claude)

When the user picks a sport that has no folder in `sport_packs/`, Claude runs these steps **in order**.
Every step writes files into `sport_packs/<sport>/`, and the state is tracked in `pack.yaml`
(`status: researching | building | validating | ready`), so an interrupted setup can resume.
Boxing (`sport_packs/boxing/`) is the reference implementation: copy its structure.

## Step 1: Research (always first; everything else depends on it)
Produce `research.md` with sources (link + timestamp for videos, book + page, paper DOI):
1. **Action taxonomy:** the atomic actions of the sport and any existing notation
   (boxing: punch numbers 1–6; squat: one action with phases). Include defence and footwork where relevant.
2. **Phases per action** (e.g. load → drive → extension → retract).
3. **Candidate parameters per phase:** definition, why it matters, expected range, source.
4. **Fundamentals vs. style:** which teachings apply to everyone and which belong to a school or style
   (boxing: peek-a-boo, Philly shell, out-boxing...). Name the schools and their key instructors.
5. **Instructor sources:** the best instructional videos and books per school, ranked by clarity.
   Instructor material comes first for intentions and cues; scientific papers check the mechanics.
6. **Environment:** the standard training/competition space with official dimensions
   (ring, platform + rack, court, mat...). Cite the rule source.
7. **Capture guide:** best camera positions per action, distance, height, minimum fps, framing (full body!).
8. **Reference athletes:** well-known performers per style, with height/reach sources, for the pro library.

## Step 2: Generate the pack files
| File | Content |
|---|---|
| `pack.yaml` | name, version, status, units, default camera views, list of files |
| `actions.yaml` | action list + tokens + **deterministic recognition rules** on body-relative descriptors, segmentation and combination settings |
| `<action>.yaml` | movement card: phases, intent, weight, tension/relaxation, breathing, cues (`scope: fundamental` or `scope: {style: X}`, focus internal/external, source), parameters, faults → cue links |
| `metrics/*.py` | one function per parameter, signature `f(skeleton, event) -> (value, unit)` |
| `build_scene.py` → `scene.json` | the 3D environment as generic primitives (box / cylinder / tube), from the researched dimensions. Neutral (white/grey) look. |
| `capture_guide.md` | what the user sees before filming |
| `references.yaml` | suggested pro clips (link + timestamps + athlete), no video files |

## Step 3: Build and preview the environment
Run `build_scene.py`, export a viewer with an existing skeleton, and show the user a screenshot.
Adjust until it looks right (user confirms once).

## Step 4: Validate the recognition and metrics
1. Run the pipeline on 2–3 full-body test clips (user's own or free-licensed).
2. Render overlay keyframes per detected action. **Claude checks them against the frames**, then the user
   confirms with a quick look (no angle measuring).
3. Fix rules or metrics that misfire. Record known limits in `pack.yaml`.

## Step 5: Seed the reference library
Ingest the clips from `references.yaml` (download segment → analyse → delete video).
Learn `invariants` vs. `style_parameters` from the pro data and write them back into the movement cards.

## Step 6: Activate
Set `status: ready`. The sport appears in the app's sport picker.

## Rules for Claude
- Numbers are always computed by code on skeletons, never estimated by looking at video.
- Every cue and parameter needs a source. Paraphrase; don't copy text.
- Prefer full-body, real-time footage. Flag slow-motion and partial-body segments.
- Ask the user only for: confirming the environment preview, confirming keyframes, choosing styles to include.
