# Invisibility Cloak — dataset report

*This report is generated automatically (`scripts/make_report.py`); all numbers come from `metadata/*.csv`.*

## 1. Raw data
- Videos: **12**, total **360.8 s (6.01 min)**, 10778 frames; all 4K portrait 2160×3840 at ~30 fps, H.264; all decoded without errors.
- Still photos: 12 (3000×4000), cloak-free, taken 5–13 s before each video.
- Cloak: bright green fleece blanket with dark green edge binding and a small logo patch.
- Two people: person A in bg01–bg10, person B in bg11–bg12 (classrooms).

| bg | video | duration (s) | frames | split | final images |
|---|---|---|---|---|---|
| bg01 | 20261214_172404.mp4 | 21.05 | 626 | test | 75 |
| bg02 | 20261214_172654.mp4 | 21.34 | 636 | train | 76 |
| bg03 | 20261214_172814.mp4 | 25.76 | 769 | val | 82 |
| bg04 | 20261214_172905.mp4 | 23.33 | 694 | train | 79 |
| bg05 | 20261214_173002.mp4 | 24.41 | 728 | train | 80 |
| bg06 | 20261214_173125.mp4 | 27.02 | 808 | test | 84 |
| bg07 | 20261214_173219.mp4 | 23.92 | 713 | train | 79 |
| bg08 | 20261214_173335.mp4 | 27.8 | 831 | train | 85 |
| bg09 | 20261214_173516.mp4 | 42.17 | 1261 | train | 106 |
| bg10 | 20261214_173833.mp4 | 22.31 | 665 | val | 77 |
| bg11 | 20261214_180334.mp4 | 65.78 | 1971 | train | 140 |
| bg12 | 20261214_180643.mp4 | 35.93 | 1076 | train | 97 |

## 2. Frame extraction and filtering
- Candidates: every 3rd frame → **3597** (~10 fps).
- Rejection and unused reasons:

| reason | count | meaning |
|---|---|---|
| temporal_redundancy | 1645 | < 5 frames from a selected frame |
| spare_not_selected | 893 | good frame, but the background's quota was full (spare pool) |
| near_duplicate | 9 | SSIM ≥ 0.975 with a selected frame |
| blurry | 2 | Laplacian variance < 30% of the video median (camera shake/defocus) |

![funnel](figures/frame_funnel.png)

## 3. Final dataset
- Images: **1060**, masks: **1060** (1:1, same file name).
- Positive (cloak visible): **1048**, negative (empty mask): **12**.

| split | images | % | backgrounds |
|---|---|---|---|
| train | 742 | 70.0% | bg02, bg04, bg05, bg07, bg08, bg09, bg11, bg12 |
| val | 159 | 15.0% | bg03, bg10 |
| test | 159 | 15.0% | bg01, bg06 |

![per bg](figures/images_per_background.png)

**Demo classroom:** bg11 (the classroom with the projector) is the demo room, confirmed by the user, so it is in **train**. bg12 is a classroom recorded 3 minutes later with the same person and could be the same room, so it is also in train to avoid leakage. The test set is 2 corridor/hall environments never seen in training, so the test result measures **generalisation to an unseen environment**, not accuracy in the demo room. Person B appears only in train.

## 4. Annotation
- Method: **SAM 2.1 (hiera-small, CPU)**. HSV colour (H 38–92, S≥70, V≥20) is used ONLY for the prompts (box + 4 positive + 3 negative points); SAM decides the boundary. If large green regions are left outside the mask, positive points are added and SAM is re-run once. Post-processing removes tiny islands and fills holes < 0.04%; larger gaps are kept as real gaps.
- Negatives: the still photos → all-black mask (cloak-free by capture). Green distractors (bg02 ceiling) are kept as hard negatives.
- Comparison (pilot, 24 frames): HSV vs SAM IoU 0.948, GrabCut vs SAM IoU 0.956; see `reports/pilot/PILOT_SUMMARY.md`.

| status (dataset) | count |
|---|---|
| auto_generated | 0 |
| needs_review | 0 |
| human_approved | 1060 |
| corrected | 0 |
| rejected | 0 |

| QA flag | count |
|---|---|
| possible_drift | 167 |
| area_jump | 108 |
| sam_hsv_disagree | 14 |
| verify_empty | 12 |
| small_mask | 3 |
| green_distractor_present | 2 |
| disconnected_regions | 2 |

![status](figures/annotation_status.png)

- Cloak area: median 15.4%, p5 3.5%, p95 40.9% of the image.

![fg](figures/foreground_fraction.png)

## 5. Background references
| bg | still reference | video background |
|---|---|---|
| bg01 | bg01_still_reference.jpg (NOT pixel-aligned with video (3:4 photo vs 9:16 video, different viewpoint/zoom)) | MISSING: no verified empty frame in video |
| bg02 | bg02_still_reference.jpg (NOT pixel-aligned with video (3:4 photo vs 9:16 video, different viewpoint/zoom)) | MISSING: no verified empty frame in video |
| bg03 | bg03_still_reference.jpg (NOT pixel-aligned with video (3:4 photo vs 9:16 video, different viewpoint/zoom)) | MISSING: no verified empty frame in video |
| bg04 | bg04_still_reference.jpg (NOT pixel-aligned with video (3:4 photo vs 9:16 video, different viewpoint/zoom)) | MISSING: no verified empty frame in video |
| bg05 | bg05_still_reference.jpg (NOT pixel-aligned with video (3:4 photo vs 9:16 video, different viewpoint/zoom)) | MISSING: no verified empty frame in video |
| bg06 | bg06_still_reference.jpg (NOT pixel-aligned with video (3:4 photo vs 9:16 video, different viewpoint/zoom)) | MISSING: no verified empty frame in video |
| bg07 | bg07_still_reference.jpg (NOT pixel-aligned with video (3:4 photo vs 9:16 video, different viewpoint/zoom)) | MISSING: no verified empty frame in video |
| bg08 | bg08_still_reference.jpg (NOT pixel-aligned with video (3:4 photo vs 9:16 video, different viewpoint/zoom)) | MISSING: no verified empty frame in video |
| bg09 | bg09_still_reference.jpg (NOT pixel-aligned with video (3:4 photo vs 9:16 video, different viewpoint/zoom)) | MISSING: no verified empty frame in video |
| bg10 | bg10_still_reference.jpg (NOT pixel-aligned with video (3:4 photo vs 9:16 video, different viewpoint/zoom)) | MISSING: no verified empty frame in video |
| bg11 | bg11_still_reference.jpg (NOT pixel-aligned with video (3:4 photo vs 9:16 video, different viewpoint/zoom)) | MISSING: no verified empty frame in video |
| bg12 | bg12_still_reference.jpg (NOT pixel-aligned with video (3:4 photo vs 9:16 video, different viewpoint/zoom)) | MISSING: no verified empty frame in video |

## 6. Validation
**Verdict:** VALID and fully human-verified

| check | result | detail |
|---|---|---|
| pairing | PASS | 0 problems  |
| readable | PASS | 0 unreadable [] |
| dims | PASS | 0 mismatches [] |
| mask_format | PASS | 0 not single-channel PNG [] |
| mask_values | PASS | 0 masks with values outside {0,255} [] |
| leakage_bg | PASS | 0 leaking background_ids {} |
| leakage_video | PASS | 0 leaking video_ids {} |
| dup_across | PASS | 0 cross-split near-duplicates [] |
| negatives | PASS | 12 negatives, 0 with non-empty mask; 12/12 human-verified |
| status_sync | PASS | 0 problems [] |
| review_coverage | PASS | all: 1060/1060 human-reviewed; train: 742/742 human-reviewed; val: 159/159 human-reviewed; test: 159/159 human-reviewed |

Previews (image | mask | overlay): `reports/contact_sheets/split_train.jpg`, `split_val.jpg`, `split_test.jpg`.

## 7. Known limitations
- Only **6 minutes** of footage: consecutive frames are similar, so the 1,060 images are not 1,060 independent scenes. Real diversity ≈ 12 environments × the different poses.
- **Few negatives (12)**: there are almost no cloak-free frames in the videos; only the still photos are negatives.
- One cloak, 2 people, all indoors, evening light. Other green objects (green clothing, plants) are rare.
- Masks come from SAM: hairline-thin boundary errors (fleece fibres) and motion blur are inherent.
- The still photos differ in viewpoint from the videos → no pixel-aligned clean background.
- Until human review is complete, the dataset may NOT be called "fully verified".

## 8. Recommended additional recordings (genuinely needed)
1. **10–20 s of empty background** in each environment, with the camera fixed and no person or cloak → negative samples + a real background plate.
2. **5–10 s in the demo room with the webcam that will actually be used**, without the cloak, and with only a person (no cloak) → negatives with a person and no cloak.
3. **Green distractors** (green clothing/objects, no cloak) → so the model does not learn "every green thing is the cloak".
