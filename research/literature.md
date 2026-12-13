# Literature notes (what each source means for this project)

## Lahkar, Muller, Dumas, Reveret, Robert (2022): Accuracy of a markerless motion capture system in estimating upper extremity kinematics during boxing
*Frontiers in Sports and Active Living 4:939980, doi:10.3389/fspor.2022.939980*

**Setup:** 3 elite boxers, shadowboxing without gloves in a boxing arena. Markerless: Theia3D (deep-learning pose estimation +
inverse kinematics) from **10 synchronized 60 Hz video cameras**, compared with 12-camera 300 Hz marker-based mocap (44 markers).
Joint angles with ISB Cardan sequences; 4th-order low-pass Butterworth filter at 8 Hz.

**Results (markerless vs. markers):**
| Quantity | Agreement |
|---|---|
| Joint-centre positions | shoulder 2.3 cm, elbow 3.1 cm (worst), wrist 1.8–2.2 cm (median) |
| Shoulder angles | best: bias −0.1°, RMSD 6.3° |
| Elbow flexion/extension (front arm) | R² 0.99, RMSD 7.4° |
| Elbow/wrist overall | bias up to 13°, RMSD up to 23° |
| Internal/external rotation (all joints) | weakest axis: RMSD 8–23° |
| **Segment linear velocities** | **R² 0.96–0.98, bias ≈ 0, max RMSD 0.17 m/s** |
| Peak velocities (markers vs markerless) | hand 7.5 vs 7.0 m/s · forearm 5.5 vs 5.5 · upper arm 3.2 vs 3.5 · thorax 1.6 vs 1.6 m/s |

**What it means for us:**
1. **Trust levels for parameters.** Segment velocities and shoulder/elbow flexion-extension + ab/adduction can be trusted
   from video; **wrist angles and internal/external (twist) rotations should not be scored**, or only with a low-confidence flag.
   (With gloves, wrist angles are moot anyway.) → add `trust` per parameter in the parameter catalog.
2. **Upper bound on accuracy.** That is 10 synchronized cameras with a commercial system. Our single iPhone + SAM 3D Body
   will be worse, especially along the depth axis. Their numbers are the target to validate against, not what we'll get.
3. **Robust kinetic-chain measure:** peak linear velocities of thorax → upper arm → forearm → hand (they increase proximal to
   distal: 1.6 → 3.2 → 5.5 → 7.5 m/s). Timing and ratios of these peaks are a more robust chain metric than joint angular
   velocities. → add `segment_peak_velocity_{thorax,upperarm,forearm,hand}` and their peak-time order to the catalog.
4. **Reference values / sanity checks:** elite hand peak ≈ 7–7.5 m/s in shadowboxing; values far outside → measurement problem.
5. **60 Hz was enough** for segment velocities (agreement with 300 Hz). Supports recording at ≥ 60 fps as the minimum;
   240 fps still helps with motion blur on a single camera.
6. **Conventions:** report joint angles in ISB Cardan sequences; their filter (Butterworth 4th order, 8 Hz) is a sensible
   default for boxing kinematics (our Savitzky-Golay smoothing should be compared against it).
7. **Elbow joint centre was the least accurate**, so be careful with elbow-based virtual markers (olecranon) and elbow angles
   near full extension.
8. **Test protocol to copy** for our own labelled validation set: jab to face, jab to body, double jab, rear straight + lead hook,
   lead uppercut to body + hook to body + hook to face (4–5 reps each).
9. Limits: 3 athletes, no gloves, no opponent, no camera-angle/resolution sensitivity study, which is exactly the gap our
   monocular use case falls into.
