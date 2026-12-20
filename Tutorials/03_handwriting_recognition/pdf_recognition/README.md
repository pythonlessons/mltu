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
any test form was run. Test: all 131 forms of the official writer-independent test set, each saved
as a one-page PDF at 300 dpi (`results/iam_forms/test_summary.json`, per page `test_pages.csv`).

| | CER, % | WER, % |
|---|---|---|
| Whole page through the PDF pipeline | 24.28 | 62.83 |
| Same model on IAM's own word boxes (perfect segmentation) | 10.11 | 24.50 |

Word boxes found: precision 79.6%, recall 65.0% (IoU ≥ 0.5 with IAM's word boxes). The median page
CER was 20.1% (interquartile range 14.8–30.0%). More than half of the page-level character error thus
comes from segmentation, not from recognition. Page WER is high because a word split in two or two
words merged into one count as errors even when every letter is read correctly.

Evaluation uses IAM form scans converted to PDF, not scanned PDF documents from other sources;
the reference text is the IAM transcription with punctuation attached to the preceding word.

## Scope and limits

The recogniser reads English handwriting of the kind found in IAM. Printed text, tables,
images, other scripts and strongly skewed or degraded scans are outside what it was trained on
and what the segmentation handles. Pages are expected to be scans or photos without a text layer;
an existing text layer is ignored. Accuracy on whole pages is lower than on single words, because
segmentation errors (split or merged words, lost punctuation) add to recognition errors:
`evaluate_iam_forms.py` reports both, so the two sources can be told apart.

Original tutorial and library: Rokas Liuberskis, MLTU (MIT licence).
