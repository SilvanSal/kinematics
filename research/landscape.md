# Landscape: similar tools, missing features, methods (research 2026-12-13)

Compiled from a web research pass; claims by companies are marked as such. Links are the sources.

## Closest existing work

- **BoxMind (arXiv 2601.11492, 2026)**: the closest system. Broadcast + 4-view studio footage, 4D-Humans pose,
  TCN punch localisation (F1 0.78). Punch attributes, each as F1: distance 0.67, technique 0.73, target 0.76,
  effective 0.65. 18 technical-tactical indicators, tactical advice, used at the Paris 2024 Olympics.
  https://arxiv.org/html/2601.11492
- **Jabbr / DeepStrike** (commercial). Punch detection and classification from video, ran live on 4 isolated TNT
  camera feeds at Fury-Usyk 2024. The 98-99 % accuracy is the company's claim. 2D stats, no 3D bodies.
  https://jabbr.ai/news/tnt-sports-box-office-ai-stats-premiere
  - Their MIT Sloan 2026 paper: committed "power" punches drive judges' scores, and judges disagree on about
    50 % of rounds. https://jabbr.ai/news/boxing-scoring-research-mit-sloan-sports-analytics-conference-2026
- **CompuBox**: human operators. Thrown/landed, jab/power, head/body. No effect or damage.
  https://en.wikipedia.org/wiki/CompuBox
- **Sensors** (Hykso, StrikeTec, Corner): validated poorly against motion capture (best r = 0.61 for velocity).
  https://pubmed.ncbi.nlm.nih.gov/37192502/
- **Markerless 3D biomechanics**: Theia3D (multi-camera, joint error < 3 cm, weak on trunk/pelvis rotation),
  KinaTrax (stadium rigs), Uplift Labs (1-2 iPhones, baseball). None of them does boxing or broadcast footage
  in 3D. https://pubmed.ncbi.nlm.nih.gov/41518893/ , https://www.uplift.ai/faqs
- **Sportlogiq**: registers a field template to every broadcast frame, the same idea as our ring registration.
  https://www.sportlogiq.com/2020/04/23/elementor-2593/
- **Datasets**:
  - BoxingVI (6,915 clips, 6 classes): https://arxiv.org/html/2511.16524v1
  - BoxMAC: https://arxiv.org/abs/2412.18204
  - ShadowPunch: https://openreview.net/forum?id=Jq8HYNZG9s

**Position of this project:** 3D bodies of both fighters from single broadcast footage, in ring metres, plus a
style/trainer knowledge base. None of the tools above combines these.

## Missing features, ranked

1. **Landed / blocked / missed.** Accuracy separates winners from losers more than punch volume.
   https://www.ncbi.nlm.nih.gov/pmc/articles/PMC5747423/
2. **Validation against ground truth**: CompuBox counts, own labels, motion capture.
3. **Broadcast edits**: cuts (TransNetV2), replays (logo transitions, slow motion), no double-counting.
   https://dl.acm.org/doi/10.1145/3793853.3799803
4. **Defence metrics**: hand / trunk / foot defences, defensive success rate.
5. **Distance / range, ring-centre control, pressure.** Cheap with our ring metres.
   https://pmc.ncbi.nlm.nih.gov/articles/PMC13618943
6. **Counters, leading vs countering, combinations.**
7. **Round-by-round output and fatigue.**
8. **Commitment / power proxy**: fist speed plus weight transfer (what judges reward).
9. **Guard-drop time, clinch time, rhythm.**
10. **Footage licensing**: EU text-and-data-mining only on lawfully accessed material that is not opted out.
    Keep copies private and minimal.

## Methods for the hard parts

- **Landed vs blocked**:
  - ST-GCN++ on skeletons, hit / no-hit (Watanabe & Kameda 2024).
    https://www.scitepress.org/Link.aspx?doi=10.5220%2F0013018400003828
  - Even BoxMind only reaches F1 0.65.
  - Our idea: at extension, distance glove -> target vs glove -> guard, plus the target head's reaction.
- **Punch classification**: ST-GCN++ / TCN. About 91 % on sparring clips, about 0.73 F1 on broadcast.
- **Close contact in 3D**:
  - Physics-based multi-person pose for combat sports (arXiv 2504.08175): quadratic collision penalty plus
    non-penetration, penetration 114.9 -> 18.7 on CHI3D. https://arxiv.org/html/2504.08175
  - Priors: BUDDI, CloseInt, MultiPhys.
  - Benchmark: Harmony4D (includes martial-arts sparring). https://arxiv.org/pdf/2410.20294
