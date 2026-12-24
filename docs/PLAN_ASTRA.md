# Plan: Astra as the eyes, our geometry as the ruler (2026-12-24)

Status: PROPOSAL, nothing built yet. Goal: analyse many complete fights of great fighters, precisely enough that
the statistics mean something, at a few dollars per fight.

## 1. The idea in one paragraph
Astra understands *what happens* (punch, type, landed or not, who, feint, clinch, knockdown). Our pipeline measures
*how* (distance, position, speed, posture). Neither does the other's job. Astra watches only the exchanges, not the
whole fight; 3D runs only where it is needed; and every answer Astra gives and the user confirms trains a small local
model that takes over the easy cases. So cost per fight falls as the library grows.

## 2. What a fight costs (12 rounds = 36 min)
Assumptions: OpenAI's example of 404 tokens per 768x432 frame scaled by picture area, sound 20 tokens/s, no
compression counted (so input is an upper bound), 150k answer tokens per fight (40k in the last row) = GUESS,
30 % of the fight active = GUESS (in the Olympic dataset paper a distance filter removed about 70 %).

| How Astra is used | Standard ($8/$40 per M) | Half price (batch) |
|---|---|---|
| Whole fight, 30 fps | $216 | $108 |
| Whole fight, 10 fps | $76 | $38 |
| **Exchanges only, 10 fps, cropped to the fighters** | **$15** | **$8** |
| Later: only unclear exchanges + 5 % spot checks | $4.60 | $2.30 |

100 fights, first 20 in the third way and 80 in the last: about $340 (batch) to $680 (standard).
Not known yet: whether video works in batch. The 8-hour window ($4.80/$24) lies in between.

**The real bottleneck is our own computing time.** Measured on Ali-Frazier (2448 frames, two fighters, RTX 2000 laptop):
tracking 4 min, SAM 16 min, refine 33 min, everything after 45 min = 2.4 s per frame. A 36-min fight at 30 fps would
take **43 hours**, 13 hours for the active 30 %. This must fall by about 10x or there is no "big scale".

## 3. The system
1. **Source choice.** Whole, unedited fights at real speed. That removes speed ramps, replays and most odd cameras
   instead of repairing them. Highlight clips remain a viewer feature, not a data source.
2. **Scout** (local, whole fight, about 2 h at 30 fps today). Cuts, who is where, 2D pose, distance. Marks every moment
   that *could* be an exchange. Tuned to miss nothing; false alarms are fine.
3. **Astra reads the exchanges.** Short windows, cropped, both fighters marked, with sound. It is NOT told what our
   pipeline found, so the two stay independent. Fixed answer format with start / contact time, type, hand, target,
   outcome, defence used, and "can't tell".
4. **3D only where it pays.** Fast version for exchanges; the full chain (refine, ring, leg IK) only for the moments
   shown in the viewer.
5. **Referee step.** Astra and geometry agree -> accepted. They disagree (Astra "landed", glove 40 cm away) -> second
   look by Astra at a higher frame rate -> still open -> user's queue, one key per case.
6. **Student model.** Small local model trained on confirmed answers. Takes the easy cases; Astra keeps the unclear ones.
7. **Fight database.** One row per exchange: round, time, ring position, distance, who started, the sequence of
   actions, outcome, confidence, link to the video moment. Everything in ANALYTICS_SCHEMA.md is a query on this.
8. **Scouting report.** A language model writes it from database numbers only; each claim links to its video moments.

## 4. Our known problems
| Problem | Answer |
|---|---|
| Punches missed (3 of 6 found), wrong type | Astra + student |
| Landed / blocked / missed | Astra for the picture and sound, 3D distance as the check |
| Punches nobody proposes | Astra also watches random 5 % of the "quiet" time -> we know our miss rate |
| Who is who after cuts and clinches | Astra once per camera shot, against reference pictures |
| Slow motion, replays | Avoided by source choice; Astra flags replays |
| Skeleton wrong (lying, hidden) | Astra flags it -> no measurements from there. The event still counts |
| Feet floating / sliding | NOT solved by Astra. Statistics use ring position and distance, not foot contact, until foot labels prove it |
| 3D accuracy | NOT solved by Astra. In a test of its predecessor (GPT-6 Astra) 3D reconstruction error was 2.3x a specialist's |
| 43 h per fight | Fast SAM 3D Body (paper: up to 10.9x faster, GPU for that number unknown), less frames, refine only for showpieces, rented GPU |

## 5. Precision at scale
- **Gold set:** about 5 rounds from different eras labelled fully by the user, never used for training. One round is
  labelled twice: how often the user agrees with themselves is the ceiling for any system.
- **Corrected numbers:** the gold set gives the error rates per punch type; fight statistics carry a range, not a bare number.
- **CompuBox round totals** are a sanity check, not truth: for Canelo-Crawford it counted 123 landed for Canelo,
  the AI system DeepStrike 68.
- A statement about a fighter is only shown if it is bigger than its error range.

## 6. Steps, each with a stop rule
| Step | What | Go on only if |
|---|---|---|
| **1. Duel** (cap $20) | One labelled round: Astra vs. our pipeline vs. the user. 5 / 10 / 15 fps, with and without crop, with and without sound. Real cost measured | Astra clearly beats our detection and the cost is near the table |
| **2. Speed** | Fast SAM, 3D only on exchanges, time per step measured | quality on the benchmark holds and a fight runs overnight |
| **3. One whole fight** | Everything end to end, database, spot checks | round totals plausible, miss rate known |
| **4. One fighter, 10 fights** | First real profile; student trained | the profile says something true that is not obvious |
| **5. Library** | 10 fighters x 10 fights, comparisons | - |

Work that stops meanwhile: hand tuning of punch detection, and more geometry fixes for single clips.

## 7. Risks
- **Astra 6.3 is untested on boxing.** No independent numbers found for fast, short actions. Step 1 exists for this.
- **Student model and OpenAI's terms:** a classifier trained on their output is allowed if it is not distributed or
  sold. If the app is ever sold: train on the user's own labels, or clear it first.
- **Footage rights:** OpenAI's terms make us responsible for having the rights to what we send. To settle before anything public.
- **Competition:** Jabbr's DeepStrike already counts punches for broadcasters. Counting is not our edge; patterns across
  many fights of great fighters is.
- **Lock-in:** the model sits behind one interface (like `ma/llm.py`), so it can be exchanged.
- **Public data:** BoxingVI (6,915 punches, our same six types, licence not stated, footage type unclear) can give an
  early test of punch types; the Olympic set is non-commercial and has punch / no punch only.

## 8. Technical notes
- `video_read` in the Responses API; only gpt-6.3-astra. Client mode: our app serves the frames, so the file stays here,
  with time range, `frames.fps`, `frames.crop`, `frames.size` and sound. Keep requests under 272k input tokens (price doubles).
- Key like the DeepSeek one: git-ignored file, entered by the user, spending limit set in the OpenAI account.
- Known flaw to fix on the way: `apply_review` in `ma/llm.py` shifts bodies after leg IK, no-overlap and the benchmark numbers.

Sources: [video guide](https://developers.openai.com/api/docs/guides/tools-video-understanding),
[prices](https://openai.com/index/introducing-gpt-6-3-astra/), [batch prices](https://journal.qualiteg.com/gpt-6-3-astra-guide/),
[GPT-6 Astra vision test](https://arxiv.org/html/2609.35718v1), [Fast SAM 3D Body](https://github.com/yangtiming/Fast-SAM-3D-Body),
[OpenAI terms](https://openai.com/policies/services-agreement/), [Olympic dataset](https://www.mdpi.com/1099-4300/26/8/617),
[BoxingVI](https://github.com/Bikudebug/BoxingVI), [DeepStrike vs CompuBox](https://www.jabbr.ai/news/canelo-crawford-scorecard-controversy-september-13th-2025)
