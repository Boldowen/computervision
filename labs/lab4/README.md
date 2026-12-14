# Real-Time AI Invisibility Cloak — Dataset pipeline

A reproducible pipeline that builds a U-Net binary segmentation dataset (cloak = 1, background = 0) from self-recorded video.
Training is **not** part of this stage; it only produces a training-ready dataset.

## Structure

```
invisibility-cloak/
├── raw_videos/        symlinks to ../Dataset/*.mp4 (originals are never modified or copied)
├── backgrounds/       clean background references (still photos, original resolution)
├── candidates/        previews/ (540px), features/, selected/ (selected 4K frames)
├── rejected/          rejected/unused frames by reason (hardlinks) + rejected_frames.csv
├── review/            masks/ (current), masks_auto/ (automatic), prompts/, masks_history/, review_log.csv
├── dataset/{train,val,test}/{images,masks}/   bgXX_videoXX_frameNNNNN.jpg ↔ .png
├── metadata/          video_inventory, candidates, selected_frames, annotation_status, dataset_manifest, backgrounds .csv
├── reports/           audit_report.md, pilot/, dataset_report.md, validation_report.md, figures/, contact_sheets/
├── scripts/           code for every stage
├── models/            sam2.1_hiera_small.pt (not committed to git)
├── config.yaml        every threshold and parameter
└── run_pipeline.py
```

## Installation (Ubuntu, Python 3.14, CPU)

```bash
cd invisibility-cloak
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
SAM2_BUILD_CUDA=0 .venv/bin/pip install --no-deps --no-build-isolation sam2==1.1.0
mkdir -p models && curl -L -o models/sam2.1_hiera_small.pt \
  https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_small.pt   # 184 MB
```

## Usage

```bash
.venv/bin/python run_pipeline.py                       # audit → … → report (every stage can resume)
.venv/bin/streamlit run scripts/review_annotations.py   # manual review: http://localhost:8501
.venv/bin/python run_pipeline.py --from split          # after review: split → validate → report
.venv/bin/python run_pipeline.py --only pilot          # pilot comparison only
```

To run a single stage: `.venv/bin/python scripts/<stage>.py` (each one has `--help`).

## Technical decisions (Техникийн шийдвэрүүд)

**1. Бичлэгийг хуулахгүй, symlink ашиглах.** Диск дүүрэх шахсан байсан тул 2.1 GB бичлэгийг хуулахгүйгээр
`raw_videos/`-т symlink үүсгэсэн. Эх файлуудыг зөвхөн уншдаг, хэзээ ч өөрчилдөггүй.

**2. Кадрыг хоёр шаттай гаргах.** Эхлээд 3 кадр тутмаас нэгийг (~10 fps, 3,597 кадр) жижиг preview болгон
хадгалж, чанарын болон олон янз байдлын үзүүлэлтийг тооцоолсон. Дараа нь зөвхөн сонгогдсон 1,048 кадрыг
анхны 4K нягтаршлаар нь дахин гаргасан. Бүх candidate-ийг 4K-аар хадгалбал ~9 GB болох байсан.
Дахин гаргасан кадр бүрийг preview-тэй нь тулгаж шалгасан, зөрсөн нь 0.

**3. Тэнцвэртэй, олон янз сонголт.** Background бүрийн квот = 50% тэнцүү хувь + 50% бичлэгийн уртын хувь.
Ингэснээр 66 секундын bg11 dataset-ийг дангаараа давамгайлахгүй. Квот дотроо *farthest-point sampling*
ашиглан нөмрөгийн хэлбэр, байрлал, ерөнхий дүр төрх хамгийн их ялгаатай кадруудыг сонгосон. Дараалсан
кадрууд хоорондоо хамгийн багадаа 5 кадрын зайтай байх ёстой бөгөөд SSIM ≥ 0.975 бол near-duplicate гэж үзнэ.

**4. Чанарын шүүлтүүр харьцангуй босготой.** Blur-ийг Laplacian variance-аар хэмжиж, *тухайн бичлэгийн
медианы* 30%-иас доош бол хасна. Учир нь хээтэй хана болон цэвэр хана хоёрын үзүүлэлт угаасаа их зөрүүтэй.
Гэрэлтүүлэг муу боловч нөмрөг харагдаж байгаа кадрыг хаяхгүй, зөвхөн `challenging_exposure` гэж тэмдэглэнэ.
Хурдан хөдөлгөөнтэй нөмрөгийн кадрыг ч үлдээсэн, учир нь бодит webcam дээр ийм нөхцөл гарна.

**5. Annotation: SAM 2.1 + HSV prompt.** HSV-ийн mask-ийг шууд label болгоогүй. Тэгвэл U-Net HSV-ийн
алдааг (проекторын гэрэлд цэнхэр болсон хэсэг, сүүдэр) тэр чигээр нь давтаж сурна. HSV нь зөвхөн
"нөмрөг хаана байж магадгүй" гэдгийг санал болгодог: box, 4 positive цэг, 3 negative цэг (хүрэм, нүүр).
Харин хил хязгаарыг SAM 2.1 тогтооно. CPU дээр нэг зураг ~2.6 секунд зарцуулна.
Pilot-ийн үр дүнгээр HSV-ийн босгыг тохируулсан:
- H ≥ 38: bg02-ийн шар-ногоон таазыг хасахын тулд. Нөмрөгийн hue p2 ≥ 39 тул нөмрөг хасагдахгүй.
- V ≥ 20: сүүдэрт байгаа нөмрөгийг илрүүлэхийн тулд.
- Хамгийн бага component 0.12%: мөрөн дээр ороосон нөмрөгийн жижиг хэсгүүдийг хадгалахын тулд.

**6. Post-processing нь жинхэнэ завсрыг дүүргэхгүй.** Зөвхөн 0.04%-иас жижиг нүхийг дүүргэнэ. Гар болон
нөмрөгийн хоорондох зэрэг жинхэнэ завсрыг хэвээр нь үлдээнэ.

**7. QA flag ба хүний хяналт.** `sam_hsv_disagree`, `low_sam_score`, `small_mask`, `very_large_mask`,
`disconnected_regions`, `area_jump`, `possible_drift` гэсэн flag-тай зураг `needs_review` статус авна.
`human_approved`/`corrected` статусыг зөвхөн review tool дээр нэрээ оруулсан хүн тавьж чадна. Автомат
дахин ажиллуулалт хүний засварыг хэзээ ч дарж бичихгүй. Хүний засвар бүрийн өмнөх mask `masks_history/`-д хадгалагдана.

**8. Negative sample.** Бичлэгт нөмрөггүй кадр огт байхгүй. Тиймээс бичлэг бүрийн өмнө авсан
нөмрөггүй still зураг (12 ширхэг) хар mask-тай negative sample болсон. bg02-ийн ногоон тааз зэрэг
"hard negative" нь загварт "ногоон бүхэн нөмрөг биш" гэдгийг сургана.

**9. Split-ийг орчноор нь хуваах (leakage-гүй).** Нэг background-ын бүх зураг, түүний дотор still зураг
нь ч, нэг л split-д орно. Ингэснээр хөрш кадрууд болон near-duplicate-ууд split хооронд тархахгүй.
bg11 буюу demo хийх ангийг хэрэглэгч баталгаажуулсан тул train-д оруулсан. bg12 нь ижил анги байж
магадгүй тул мөн train-д орсон. Val болон test нь тус бүр 2 шинэ коридор/танхимын орчноос бүрдэнэ.
Тиймээс test-ийн үр дүн нь шинэ орчинд ерөнхийлөх чадварыг хэмжинэ, demo ангийн нарийвчлалыг биш.
Augmentation-ийг split хийсний дараа, зөвхөн train дээр, сургалтын үед хийнэ.

**10. Background reference.** Still зургууд нь 3:4 харьцаатай, өнцөг болон zoom нь өөр тул бичлэгтэй
pixel-ээр давхцахгүй. Бичлэгт хоосон кадр байхгүй тул "видеотой давхцах background" **MISSING** гэж
тэмдэглэгдсэн, зохиомол background үүсгээгүй. Бодит demo-д background-ийг webcam-аас шууд авна.

## Reproducibility

`seed: 42`, deterministic frame IDs, and every threshold lives in `config.yaml`. Every stage resumes:
- extraction uses per-video `.done` markers,
- full-res extraction skips files that already exist,
- annotation skips masks that already exist, plus rows with a human status.

## Training (Colab)

1. Rebuild the export after review: `.venv/bin/python scripts/export_for_training.py --width 720` → `exports/cloak_dataset_720.zip`
2. Upload `cloak_dataset_720.zip` to `MyDrive/cloak/` in Google Drive.
3. Open `notebooks/train_unet_colab.ipynb` in Colab (File → Upload notebook), choose Runtime → T4 GPU, then **Run all**.
4. Download `best_model.pt`, `cloak_unet.onnx`, `metrics.json` and the images from `MyDrive/cloak/outputs/`.

Local check without Colab (tiny data, 2 epochs, code check only):
`CLOAK_ZIP=exports/cloak_dataset_720.zip .venv/bin/python notebooks/train_unet_colab.py`

## Webcam demo

```bash
.venv/bin/python demo/invisibility_cloak.py --model outputs/cloak_unet.onnx
```
`preprocessing.json` must sit next to the model (it holds the threshold chosen on val). When it starts, step out of the frame for 3 seconds so the background can be captured. Keep the camera still.
Keys: Q quit · B re-capture background · M effect/mask/side-by-side · H U-Net ↔ HSV comparison · E edge recovery · +/- threshold · S screenshot.
Edge recovery: HSV-green pixels in a thin band (3% of width) around the U-Net mask are added, which removes the green fringe at the edges. `--grow` enlarges the mask a little (default 1.2%).
Speed (this laptop's CPU, 1280×720 webcam, trained model): `--infer-width 384` (default) ≈ 16 FPS, `--infer-width 512` ≈ 11 FPS. `--threads 4` is faster than 8.
