# Coaching concepts extracted from instructor / analyst content (paraphrased)

Transcripts are kept locally (`research/transcripts/`, git-ignored); only paraphrased concepts + mappings here.

## Oliver Betts Boxing: "If I Started Boxing Again, I'd Focus on This First" (youtube.com/watch?v=c0IW0s-T6E4)
Level: **fundamental**. Three foundations: **stance, shape, rotation**, all built on **weight distribution**.
| Concept (paraphrased) | Measurable signature (feature store) |
|---|---|
| Stance length ≈ length of the rear shin (slightly shorter is fine) | heel-to-heel distance along the stance axis / rear shin length ≈ 1.0 (0.8–1.1) |
| Stance width: heels at least on one line, slightly wider | lateral offset of the heel lines > 0 |
| Not too wide: wide stance slows rotation (like a figure skater opening up) and strains the hip flexor | width / leg length upper bound; rotation speed vs width |
| Feet ~90° to each other, toes turned in slightly; knees point where the toes point | foot yaw difference ≈ 70–90°; knee-direction vs toe-direction angle small |
| Front shin vertical (joints stacked → no thigh tension); rear heel slightly raised | front knee–ankle angle from vertical small; rear heel height > rear toe height |
| Hips hinged back (stand tall, push the hips back, catch with the knees) | `axis.hinge.*`, `axis.hips_back` |
| Hips stay **behind the midpoint between the feet** → ~60 % weight on the back leg, head further away and off the centre line | pelvis position along the stance axis relative to the feet midpoint < 0 (also during punches) |
| Lead shoulder dropped slightly (off the centre line) | shoulder line tilt (`axis.torso.lean_side`) toward the lead side |
| Shape: upper back rounded, stomach in, shoulders forward | acromion forward of C7 (protraction), chin–sternum short |
| Elbows tucked onto the body (friction on the ribs), forearms near vertical | elbow ↔ hip_lat / ribs distance small; forearm pitch near vertical |
| Rear hand under the cheekbone, lead hand about mouth height (can see over it); chin down, look through the eyebrows | fist ↔ chin distance, fist height vs mouth; `chin_above_shoulders` |
| Rotation: pivot the back foot, **spine / hips / head do not travel forward**; hips square at ~90°, shoulders turn further (hands ~180°); shoulder to chin | pelvis + head displacement along the forward axis during a punch ≈ 0; rear-foot pivot angle; pelvis yaw change ≈ 90° on full rotation; shoulder-to-chin distance at extension |
| Separate hips and shoulders (chain, "gears") | `axis.sep.yaw` before/at the punch, kinetic-chain order |
| Main fault: hips shooting forward → off balance, can't link punches | pelvis forward travel during a punch; COM margin |

## The Modern Martial Artist (shorts in the RSS feed; long breakdowns to collect next)
Level: **tactics / patterns (L3–L4)**, mostly needs the opponent tracked.
- **Purpose chains in a combination** (Bivol pads): a jab as an *invitation* to draw the opponent in → a *check hook* waiting;
  follow-up hook to *reset distance*; *double jab to angle* left → creates a *lane* for the cross; *loading the opposite
  side* then sitting down on the hook; planting feet *in the pocket* and *reloading the same side* for an uppercut;
  uppercut *brings the opponent's hands together* → hook *around the outside of the guard*. Signature: sequence of L1
  actions + opponent reactions + distance/angle changes between them (L2 exchanges, L3 pattern).
- **Broken rhythm / half beat** (Walcott vs Louis, vs Marciano): every fighter has a preferred tempo; breaking it by
  pausing or striking between beats. Signature: inter-action intervals → tempo model; actions landing off the fighter's
  own beat; direction changes of head movement mid-rhythm.
- **Turn shift** (Hagler): as the opponent crosses the centre line, turn to face them with a step and a switch of the
  lead hand; keeps them in front / on the ropes (pressure). Signature: stance switch coinciding with opponent lateral
  movement + facing angle change; ring position (ropes).
- **Dip down the middle** (Hagler): level change low, jabs/straights to the body to halt forward motion, legs loaded to
  spring up with either hand; non-committal. Signature: head height drop + torso lean + body-level straight; follow-up
  either hand.
- **Adaptation** (Leonard): changing approach to the opponent's style → per-round pattern frequencies vs opponent style.
- **Moving the head into punches / slips** and **head movement in open stance** (titles): defensive L1 + exchange L2.
