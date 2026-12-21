"""Export a trained word recogniser to ONNX for the PDF pipeline.

The network is the one in ../model.py. Weights can come from
  * a Keras model file saved by ../train.py (model.h5 or model.keras), or
  * a NumPy archive of weights in Keras order (best-<epoch>.npz, as written by train_htr.py).

The vocabulary (the characters in the order used during training) is stored in the ONNX
metadata and in configs.yaml next to the model, so the pipeline needs only the output folder.

  python export_onnx.py --weights best-213.npz --vocab-file vocab.txt --out Models/pdf_htr
  python export_onnx.py --weights Models/03_handwriting_recognition/<run>/model.h5 \
                        --configs Models/03_handwriting_recognition/<run>/configs.yaml --out Models/pdf_htr
"""
import argparse
import os
import sys

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))                      # ../model.py
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "../../..")))   # repository root (mltu)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", required=True, help="model.h5 / model.keras or best-<epoch>.npz")
    p.add_argument("--vocab-file", help="text file holding the vocabulary on one line")
    p.add_argument("--configs", help="configs.yaml of the training run (takes the vocabulary from it)")
    p.add_argument("--height", type=int, default=32)
    p.add_argument("--width", type=int, default=128)
    p.add_argument("--out", required=True, help="output folder")
    a = p.parse_args()

    if a.configs:
        with open(a.configs, encoding="utf-8") as f:
            vocab = yaml.safe_load(f)["vocab"]
    elif a.vocab_file:
        with open(a.vocab_file, encoding="utf-8") as f:
            vocab = f.read().rstrip("\n")
    else:
        sys.exit("give --vocab-file or --configs: the character order cannot be recovered from the weights")
    vocab = "".join(vocab)

    import keras
    import tensorflow as tf
    from model import train_model

    model = train_model((a.height, a.width, 3), len(vocab))
    if a.weights.endswith(".npz"):
        with np.load(a.weights) as z:
            model.set_weights([z[k] for k in z.files])
    else:
        model.load_weights(a.weights)
    n_out = model.output_shape[-1]
    if n_out != len(vocab) + 1:
        sys.exit(f"model has {n_out} outputs but the vocabulary has {len(vocab)} characters (+1 blank expected)")

    os.makedirs(a.out, exist_ok=True)
    onnx_path = os.path.join(a.out, "model.onnx")
    model.export(onnx_path, format="onnx",
                 input_signature=[tf.TensorSpec([None, a.height, a.width, 3], tf.float32, name="input")])

    import onnx
    m = onnx.load(onnx_path)
    for k, v in {"vocab": vocab, "height": str(a.height), "width": str(a.width)}.items():
        e = m.metadata_props.add(); e.key, e.value = k, v
    onnx.save(m, onnx_path)
    with open(os.path.join(a.out, "configs.yaml"), "w", encoding="utf-8") as f:
        yaml.safe_dump({"model_path": a.out, "vocab": vocab, "height": a.height, "width": a.width},
                       f, allow_unicode=True)
    print(f"saved {onnx_path} ({model.count_params():,} parameters, {len(vocab)} characters)")


if __name__ == "__main__":
    main()
