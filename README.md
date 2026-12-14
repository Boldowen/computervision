# Computer Vision — ICSI265 лабораторийн ажлууд

PowerPoint-ын оронд ашиглах танилцуулгын вэб сайт. Лабораторийн ажлаа сонгоод ороход ашигласан арга, хийсэн алхам, гарсан үр дүнг слайдаар нэг нэгээр нь харуулна.

**Сайт:** https://boldowen.github.io/computervision/

| Лаб | Сэдэв | Гол аргууд |
|---|---|---|
| [Lab 3](https://boldowen.github.io/computervision/lab3.html) | Зураг дээрх мөнгөн дүнг тоолох (Монгол зоос, дэвсгэрт) | Otsu, морфологи, SIFT, Lowe ratio test, RANSAC homography, Lab өнгөний корреляци |
| [Lab 4](https://boldowen.github.io/computervision/lab4.html) | Бодит цагийн AI үл үзэгдэх нөмрөг | Өөрсдийн dataset (1,060 зураг), SAM 2.1 annotation, хүний хяналт, U-Net (MobileNetV2), ONNX webcam demo |

## Слайд удирдах

- `←` / `→`, `Space`, эсвэл дэлгэцийн хоёр талын товчоор шилжинэ. Утсан дээр хуруугаараа шудрана.
- `F` дарвал бүтэн дэлгэц, `O` дарвал бүх слайдын жагсаалт гарна.
- Зураг дээр дарахад томорно.
- Холбоосонд слайдын дугаар ордог тул шууд тухайн слайд руу орох боломжтой. Жишээ нь: `lab4.html#12`.

## Бүтэц

```
index.html, lab3.html, lab4.html   вэб сайт (build хэрэггүй, зөвхөн HTML/CSS/JS)
assets/                            слайдын загвар (deck.css, deck.js) болон зургууд
labs/lab3/                         money.py + жишиг зургууд + тестийн зургууд
labs/lab4/                         dataset pipeline, review хэрэгсэл, Colab notebook, webcam demo, сургасан ONNX загвар
```

## Кодыг ажиллуулах

```bash
# Lab 3
pip install opencv-python numpy
python labs/lab3/money.py labs/lab3/examples/holimog_turshilt.jpg --out result.jpg

# Lab 4: webcam demo
pip install opencv-python numpy onnxruntime
python labs/lab4/demo/invisibility_cloak.py --model labs/lab4/outputs/cloak_unet.onnx
```

Lab 4-ийн бүрэн pipeline-ийг `labs/lab4/README.md`-ээс үзнэ үү. Түүхий бичлэг, dataset-ийн зургууд болон SAM жингийн файл хэт том тул repo-д оруулаагүй.

Сайтыг өөрийн компьютер дээр үзэх: `python -m http.server`, дараа нь http://localhost:8000.
