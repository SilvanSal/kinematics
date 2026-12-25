# Ideas to test, in order (25 Dec 2026)

Rule from the user: **we have one camera. Do not propose filming with several.** Free multi-camera material from the internet is fine.
Nothing here is proven for boxing. Every idea is tested against the present system on clips that were never used for tuning.

| # | Idea | What it should fix | When | We keep it if |
|---|---|---|---|---|
| 1 | Masks ("these pixels are Tyson") for SAM, the fit and the self-check | elbows on the wrong man in overlaps | running | overlapped arms more than 12 cm off fall by at least a quarter |
| 2 | Human answers on real pictures (click tool) | glove finder knows only drawn pictures | tool ready | better on the exam frames, free arms not worse |
| 3 | Learned correction of the position in the ring | depth, 5-45 cm off today | after 1, and after the simple causes of the 45 cm clip are found | beats the fit on unseen clips, also with feet out of the picture |
| 4 | TV replay of the same punch as a second view | true depth for exam frames, later for the fit | after the HD clip runs | two solved cameras agree on points of the ring |
| 5 | Adapt SAM's last layers to boxing | body pose in fights | when there are enough human answers; probably a rented card | better than idea 1 + 2 alone |

## Notes
**3, Field Converter** ([paper](https://arxiv.org/html/2609.10498), [code, Apache 2.0](https://github.com/KhanSimon/field_converter)). Football, one calibrated TV camera,
SAM 3D Body per player. A small network (1.3 million parameters, 41 pictures) predicts only the *correction* of a player's position: 48.6 -> 10.1 cm.
Predicting the position directly: 63 cm. Body pose is not improved (7.7 cm before and after). Checked by reading the paper.
Cautions: its starting point is much rougher than our fit (ours: 4.5-13 cm on three rendered clips, 45 cm on one); it is not compared with a fit
over time like ours; with feet high off the ground it is about 37 cm off; it leans on the ground, and feet are often out of the picture in our HD clip.
Training: our renders with varied camera and canvas errors. Harmony4D only as a check.

**4, replays**: [SoccerNet-v3D](https://arxiv.org/pdf/2504.10106) does it for the ball only. For arms it is untested. Needs the same punch from another side,
matching in time and a second camera solve. Slow-motion replays also have a different frame rate.

**5**: [SMART](https://arxiv.org/abs/2605.31551) tuned a body model on football data (not read by us in detail).
