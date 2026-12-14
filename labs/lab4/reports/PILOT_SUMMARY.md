# Pilot annotation experiment — summary

Sample: 26 images = 2 video frames from each of the 12 backgrounds (the frame with the largest and the
smallest visible cloak), plus 2 still photos from risky backgrounds (bg02, bg08). The sample is deterministic (seed 42).
Visual results: `reports/pilot/pilot_sheet_*.jpg` (original | HSV | GrabCut | SAM2 + prompts | SAM2 mask).
Earlier iterations: `reports/pilot_v1/` (original thresholds), `reports/pilot_v2/`.

## Methods compared (24 video frames)

| method | mean IoU vs SAM2 | time / image (CPU) | notes |
|---|---|---|---|
| HSV threshold + morphology | 0.948 | 0.02 s | fails on projector-lit (cyan) regions; fragmented in dark scenes |
| HSV + GrabCut | 0.956 | 3.8 s | smoother than HSV, but still limited to what the colour prior sees |
| **SAM 2.1 small + HSV-derived prompts** | — | 2.7–4.3 s | smooth boundaries, includes the projector-lit strip and the dark edge binding, excludes hands/face/body |

**Choice: SAM 2.1 small.** HSV only proposes the box and the positive/negative points. SAM decides the boundary,
so the trained U-Net does not simply learn to copy HSV errors.

## Changes made because of the pilot

1. HSV H lower bound 33 → 38. The bg02 yellow-green ceiling (H 29–36) was becoming the prompt box. The cloak's hue
   p2 is ≥ 39 in all 12 backgrounds, so no cloak pixels are lost.
2. HSV V lower bound 35 → 20. The cloak in shadow in bg08 (backlit) and bg12 (dark) has V 20–60.
3. min_component 0.3% → 0.12%. The part of the cloak draped over the shoulder was being thrown away as a small blob.
4. Added a refinement pass (re-run SAM when large colour regions are left out) and a `small_mask` QA flag.

## Remaining weaknesses (handled by human review)

- Cloak wrapped around the neck in the backlit scene (bg08_frame00822): part of it is missed. It is caught by
  `small_mask` + `sam_hsv_disagree`.
- The lowest part of a cloak hanging in the dark (bg12_frame00837) is partly missed and flagged.
- Under the current QA thresholds, 4 of the 24 pilot frames (17%) are flagged → about 15–20% of the full set is expected to need review.
