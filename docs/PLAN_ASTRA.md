# Plan: many whole fights, about 1 h of computing and a few dollars each (24 Dec 2026)

Status: DESIGN, nothing built yet, no paid model called. Replaces this morning's version. Based on four research reports;
the main claims were re-checked. **[M]** measured, **[S]** sourced, **[E]** estimate.

## 1. The design
1. **Whole fight, cheap, local.** Read the video once: cuts, both fighters, 2D pose.
2. **In parallel: ring position** by geometry from ropes and corners (section 3).
3. **Find the exchanges.** Distance signal OR a very cheap vision model (GPT-6 Luna) marks a moment -> it is kept.
4. **Read the exchanges.** Astra (or the cheaper GPT-6.2 Sol) gets contact sheets, not video (section 4).
5. **Zoomed sheet** for unclear hits. "Can't tell" is a valid answer.
6. **Spot checks:** 5 % random quiet time goes to Astra too. The only honest way to know what step 3 misses.
7. **SAM only on about 3 frames per selected punch.** Refine, leg IK, no-overlap, body shape: only when a moment is opened
   in the viewer. They add almost nothing to the statistics.
8. **Fight database**, statistics with error ranges, reports with links to the video.

Outside the exchanges we keep position, distance, coarse guard and rhythm. Feints are the hardest part and come later.

## 2. Speed: 43 h -> about 1 h
Where the time went on Ali-Frazier [M, log]: no-overlap fit 20 min, SAM 10, refine 9, ring search 7, leg IK 6, tracking 4.
(Earlier note "refine 33 min" was wrong.)

| Change | Effect | Result changes? |
|---|---|---|
| Read video in order instead of jumping | 3.6 instead of 129 ms per frame on Tyson, about 800 on Ali [M] | no |
| Body model on 468 instead of 18,439 mesh points | refine 58 -> 15 s [M] | no (0.00 mm) |
| Long windows instead of many small ones | refine about 15x together with the above [M] | contact weights must be rescaled |
| YOLO in batches, half precision | 38 -> 9 ms per frame [M] | 0.2 px |
| SAM in batches, loaded once instead of up to 4 times | 304 -> 180 ms per person [M] | 0.6 mm |

These alone: 43 h -> 7-9 h [E]. The rest comes from the design above.

**Laptop budget for a 36-min fight [E]:** one video pass 13 min, ring 5-8, SAM on about 900 punches 10-17, loading, database
and analytics 7 = **35-45 min**, plugged in. Not run end to end yet.
Fallbacks: rented RTX 4090 (whole fight in 3D at 15/s in 45-60 min, $0.35-0.90 [E]); InstantHMR (about 1 ms per person, same
body format; the accurate weights are non-commercial, the commercial ones clearly weaker: 72 vs 49 mm on EMDB-1 [S]; untested in clinches).

## 3. Ring position: the present fit is wrong
- It puts the Tyson TV camera 5 m from the ring; the ropes say about 40 m. The lens limit in `ma/ring.py:261-262` (0.6-2.0x)
  excludes the true value (5.6x). Only the canvas edge is used, and the accept test checks only that same edge.
- Effect: fighters off by a median 0.36 m sideways and 0.7-1.0 m in depth, up to 2.7 m [M, against the new solution].
- **New:** camera from rope corners with a free lens, one fixed place per camera, then only pan / tilt / zoom per frame (8-13 ms,
  CPU), re-found after cuts by matching the background. Corners left out of the fit are predicted to 1.5 cm (median) [M].
- **Accuracy [E]:** TV 5-10 cm sideways, 20-35 cm in depth. Good for centre / ropes / corner, pressure, distance with a range.
  Not for single steps.
- An LLM does not measure here; it names corners after a cut and flags odd views.
- **Open:** automatic rope detection (first try made 3 of 5 frames worse; needs a small trained detector), real cuts, and
  whether SAM gets better with the correct lens.

## 4. Pictures and answers for Astra
- **Exchange sheet:** 4x4 cells of 256 px, 15 fps, 1.07 s, time or number printed in each cell; 1,229 tokens.
- **Contact sheet:** 4 context cells + 8 zooms from -100 to +133 ms, using original frames; 519 tokens. Crop fixed to the background.
- **Not 10 fps:** only 51-90 % of the arm swing stays visible in the 6 labelled punches, 83-99 % at 30 fps [M].
- **Answer = values only, fixed order, one line per punch, always 7 values:** `A,6,L,jab,head,landed,3`
  (fighter, cell of contact, hand, type, target, outcome, confidence 1-3). `?` = can't tell, `0` = no punch. Wrong number of
  values -> ask again. The cell number gives the frame, so no invented times.

| Stage (batch prices) | Tokens in | Cost |
|---|---|---|
| Luna scans the whole fight, 480 sheets | 0.55M | $0.08 |
| Astra reads exchanges, 810 sheets (30 % active, guess) | 1.08M | $9.17 (Sol $2.29) |
| Astra, 500 unclear hits (guess) | 0.31M | $4.24 |
| Astra, spot checks | 0.10M | $0.86 |
| **Total** | | **about $14 (with Sol $7.50)** |

This assumes 300 answer tokens per sheet INCLUDING hidden thinking. At 1,000 it is $34, at 2,000 $62. Five test sheets settle it.
Batch means waiting up to 24 h; immediate answers cost double.

**Astra does not replace SAM:** one small unconfirmed test gives Astra 6.3 about 2.5x the 3D error of a specialist and weak results for
overlapping people [S]. 3D may veto a "landed" (glove clearly far away), not confirm one. Free test first: give SAM the
fighters' outlines, not only boxes (SAM paper: 76 -> 47 mm for people in contact); `ma/pose3d_sam.py:67` does not do this yet.

## 5. Precision
- **Fights beat rounds:** 10 fights x 4 rounds find a 7.6-point difference in connect rate, 10 x 8 rounds 7.0 [simulated, partly guessed inputs].
- **The unit is the fight, not the punch:** pooling punches gives 43 % false differences, fights 5 % [simulated].
- Patterns: search in half of the fights, confirm in the other half.
- Label mostly the punches where two readers disagree: 200 of them give +-1.3 points instead of +-2.8 [simulated].
- Landed or not is hard for everyone: a trained boxing system (BoxMind) reaches F1 0.65 on effective / ineffective [S].
- Today's stance output looks wrong (Tyson 46 % southpaw, Ali 41 %): do not use it.

**Aim for first:** reply profile (what a fighter does against each punch and what it costs him), range and ring zone where he
wins, who starts and who ends exchanges. **Give up for now:** step statistics, punch speed on old film, long combinations, tells.

## 6. Steps, each with a stop rule
| Step | What | Needs | Go on only if |
|---|---|---|---|
| 1 | Speed changes from section 2 | nothing | benchmark unchanged, time measured again |
| 2 | New ring calculation, one full round with cuts | about 30 frames clicked by the user | 80 % of wide shots re-found, median foot error under 35 cm |
| 3 | Reading test: Astra sheets / Sol sheets / Astra video / our rules; also Astra vs SAM on 40 frames | **user's yes, own OpenAI key, one round labelled with outcomes**; about $12, cap $20 | clearly better than our 3 of 6, cost near the table |
| 4 | One whole fight end to end | step 3 passed | miss rate known, about 1 h of computing |
| 5 | One fighter, 10 fights x 4 rounds | - | the profile shows something true and not obvious |

Paused: hand-tuned punch detection, foot fixes for single clips.

## 7. Risks
- No model has been shown to judge boxing hits well. Step 3 is there for that.
- A model trained on OpenAI's answers may be used privately, but not distributed or sold without clearing it.
- Rights to the fight footage must be settled before anything goes public.
- Jabbr's DeepStrike already sells punch counts; our edge is patterns across many fights.
- `apply_review` in `ma/llm.py` moves bodies after leg IK and after the benchmark numbers: remove or move earlier.

Sources: [image tokens](https://developers.openai.com/api/docs/guides/images-vision), [video guide](https://developers.openai.com/api/docs/guides/tools-video-understanding),
[Astra pose test](https://github.com/omgxu/gpt63-astra-pose-benchmark), [SAM 3D Body](https://arxiv.org/html/2602.15989v1), [BoxMind](https://arxiv.org/html/2601.11492),
[InstantHMR](https://github.com/Naturalpad-studio/InstantHMR), [Fast SAM 3D Body](https://arxiv.org/html/2603.15603), [PTZ-SLAM](https://arxiv.org/abs/1907.08816),
[OpenAI terms](https://openai.com/policies/services-agreement/), [punch statistics](https://dialnet.unirioja.es/descarga/articulo/9076885.pdf). Prototypes: `research/scale/`.
