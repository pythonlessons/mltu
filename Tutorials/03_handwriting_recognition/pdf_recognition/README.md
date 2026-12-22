# Handwriting recognition in scanned PDF documents

This folder extends the [handwriting word recognition tutorial](../README.md) of MLTU from
single, pre-cut word images to whole scanned pages in PDF files.

```
PDF page ──render (300 dpi)──> grey page ──segmentation.py──> lines and words ──recognizer.py (CRNN)──> text
```

* `export_onnx.py` – exports a trained word recogniser (the network in `../model.py`) to ONNX,
  with its vocabulary stored in the model metadata and in `configs.yaml`.
* `segmentation.py` – classical page segmentation with OpenCV: background normalisation and Otsu
  binarisation, optional cut to the ruled band of a form, text lines from a smeared projection
  profile, words from horizontal gaps between connected components. No trained detector is used.
* `recognizer.py` – runs the word recogniser with onnxruntime, with the training preprocessing
  (resize to 32 × 128 without keeping the aspect ratio) and greedy CTC decoding.
* `pdf_inference.py` – command-line tool: PDF or page image in, text (`.txt`), word boxes and
  confidences (`.json`) and optional overlay images out.
* `evaluate_iam_forms.py` – page-level evaluation on IAM form scans, selected by the official
  writer-independent partition, with segmentation and perfect-segmentation (oracle) results reported
  separately.

## Usage

```bash
pip install -r requirements.txt
# 1. export a trained model (weights from ../train.py or a .npz of Keras weights)
python export_onnx.py --weights Models/03_handwriting_recognition/<run>/model.h5 \
                      --configs Models/03_handwriting_recognition/<run>/configs.yaml --out Models/pdf_htr
# 2. recognise
python pdf_inference.py --model Models/pdf_htr scan.pdf --out results --overlay
# 3. evaluate on IAM forms (formsA-D, E-H, I-Z unpacked into DIR)
python evaluate_iam_forms.py --forms DIR --ascii ascii/ --partition largeWriterIndependentTextLineRecognitionTask/ \
                             --model Models/pdf_htr --subset test --out eval_test
```

## Results on IAM form pages

Model: the original network of `../model.py`, trained on the writer-independent IAM partition
(46,956 training words, 283 writers; test CER on single words 10.2%). Segmentation setting: word gap
of 0.40 text heights, chosen on 30 training forms (`results/iam_forms/train30_tuning.csv`) before
any test form was run; deskewing searches rotations up to ±5° in these results (±15° is now the default,
which gives identical results on unrotated pages). Test: all 131 forms of the official writer-independent test set, each saved
as a one-page PDF at 300 dpi (`results/iam_forms/test_summary.json`, per page `test_pages.csv`).

| | CER, % | WER, % |
|---|---|---|
| Whole page through the PDF pipeline | 24.30 | 62.99 |
| Same model on IAM's own word boxes (perfect segmentation) | 10.11 | 24.50 |

Word boxes found: precision 79.3%, recall 64.9% (IoU ≥ 0.5 with IAM's word boxes). The median page
CER was 20.3% (interquartile range 15.0–30.0%); 95% interval of page CER from a bootstrap over pages
22.2–26.7% (`results/iam_forms/test_page_statistics.json`). A page took a median of 0.39 s to render,
segment and recognise on two CPU cores. More than half of the page-level character error thus
comes from segmentation, not from recognition. Page WER is high because a word split in two or two
words merged into one count as errors even when every letter is read correctly.

### Simulated scanning conditions

`results/iam_forms/test_scan_conditions.csv`: the same 131 test forms, degraded before they were
stored as PDFs (deskewing on). Page CER stayed between 24.2% and 24.9% for every condition:
resolution down to 150 dpi, JPEG quality down to 25, rotation by 2° and 4°, Gaussian noise
(SD 15 grey levels), uneven illumination (down to 60% brightness) and blur (sigma 1.5 px).
Deskewing is what keeps rotated pages usable: on 30 training forms rotated by 2°, page CER was
123.3% without it and 14.2% with it (`results/iam_forms/train30_deskew.csv`). These conditions are
simulated and mild; segmentation, not image quality, limits the result.

`results/iam_forms/test_scan_conditions_v2.csv` and `test_scan_conditions_bootstrap.csv` add a second
random draw of rotation and noise, rotations of 6° and 10°, and paired bootstrap intervals of the change
in page CER. Only blur changed page CER significantly (+0.56 points, 95% interval 0.15–0.98). Rotations
of 6° and 10° broke the pipeline with a ±5° deskew search (page CER 121–133%) and were fully corrected
with `--max-skew 15` (24.32% and 24.44%).

### Baselines on the same 131 test pages

`results/iam_forms/test_baselines.csv`: our word segmentation and recogniser inside IAM's own line boxes
(`--line-source iam`, 25.28% page CER) and inside the lines found by Kraken's learned segmenter
(`kraken_lines.py`, then `--line-source <folder>`, 24.96%) did no better than the pipeline's own line finding
(24.30%), and Tesseract 5.3.4 (`tesseract_baseline.py`) reached 47.02%. Line finding is therefore not where
the pipeline loses accuracy; word segmentation within lines and the recogniser are. The pipeline missed no
IAM line; line-level CER was 24.64%.

`results/iam_forms/val_all_gap_grid.csv`: word-gap thresholds 0.30-0.60 on all 138 validation forms; 0.40,
the value used for the test pages, gave the lowest page CER (23.19%).

`check_onnx.py` confirms that the exported ONNX model gives the same greedy output as the Keras model
(1,346 of 1,346 word images; `results/iam_forms/test_timing_and_onnx_check.json`, which also holds the
processing time per page and per step). `results/word_lists/` holds the IAM word identifiers of the three
subsets of the writer-independent partition and of the 21,706 words found by the original training script.

### Checks on validation forms

`results/iam_forms/val30_tuning.csv`: the word-gap threshold and deskewing re-checked on 30 forms of the
validation partition (`val30_forms.txt`), whose writers the recogniser never saw. Deskewing was again
essential (2° rotation: 139.2% CER without, 23.7% with). The gap threshold 0.48 was marginally better
than 0.40 there (23.38% against 23.61%, not a significant difference), but gave 26.48% on the test
pages, so the threshold is the most sensitive setting of the front end.

### Real rescanned pages

`print_iam_test_forms_20.pdf` holds 20 forms from the test set, one per page. Print it at 100% scale,
scan it to a single PDF in the same page order (300 dpi, greyscale), and evaluate with

```bash
python evaluate_iam_forms.py --forms DIR --ascii ascii/ --partition largeWriterIndependentTextLineRecognitionTask/ \
    --model Models/pdf_htr --subset test --scanned rescan.pdf --order print_order.txt --out eval_rescan
```

Word-box precision and recall are not reported for real scans, because the page geometry differs
from IAM's; page CER and WER and the oracle are.

Apart from the rescanned pages, evaluation uses IAM form scans converted to PDF, not scanned documents from other sources;
the reference text is the IAM transcription with punctuation attached to the preceding word.

## Scope and limits

The recogniser reads English handwriting of the kind found in IAM. Printed text, tables,
images, other scripts and strongly skewed or degraded scans are outside what it was trained on
and what the segmentation handles. Pages are expected to be scans or photos without a text layer;
an existing text layer is ignored. Accuracy on whole pages is lower than on single words, because
segmentation errors (split or merged words, lost punctuation) add to recognition errors:
`evaluate_iam_forms.py` reports both, so the two sources can be told apart.

Original tutorial and library: Rokas Liuberskis, MLTU (MIT licence).
