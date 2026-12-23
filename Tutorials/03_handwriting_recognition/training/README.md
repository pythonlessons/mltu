# Training runs of the word recogniser

`train_htr.py` trains the CRNN of `../model.py` on the IAM words with the official writer-independent
partition (or a random split), and `vast_run.sh` runs several trainings on one rented GPU.
Configurations: `tutorial` (original model), `column` (column-wise layout), `erode` (3 x 3 erosion/dilation),
`corrected` (both), `pad` (original model, aspect ratio kept and images padded instead of stretched).

`runs/<split>_<config>_seed<n>/result.json` holds the settings, test and validation error rates, epochs and
software versions of each run; `logs/` the training logs; `test_results_per_run.csv` the test CER and WER of
each writer-independent run, also by word length. Word predictions are not included because they contain
IAM transcriptions; the word identifiers of the subsets are in `../pdf_recognition/results/word_lists/`.
Seeds 1-3 of every configuration finished on 16-18 December 2026; seeds 4-8 of `tutorial` and `column`,
trained afterwards to test the word-length effect, finished on 21-22 December 2026; seeds 1-3 of `pad`
on 23 December 2026.
