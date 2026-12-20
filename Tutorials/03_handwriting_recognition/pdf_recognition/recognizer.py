"""Word recogniser: the CRNN of ../model.py, run with onnxruntime.

Preprocessing is the one used in training: the word image is resized to 32 x 128 pixels
without keeping its aspect ratio and given three identical channels; the network divides
by 255 itself. Output is decoded greedily (best path, repeats merged, blanks removed).
"""
import os
import typing

import cv2
import numpy as np
import onnxruntime as ort
import yaml


class WordRecognizer:
    def __init__(self, model_dir: str, providers: typing.Optional[list] = None):
        path = os.path.join(model_dir, "model.onnx") if os.path.isdir(model_dir) else model_dir
        self.session = ort.InferenceSession(path, providers=providers or ["CPUExecutionProvider"])
        meta = self.session.get_modelmeta().custom_metadata_map
        if "vocab" in meta:
            self.vocab = meta["vocab"]
            self.height, self.width = int(meta.get("height", 32)), int(meta.get("width", 128))
        else:   # model exported by the tutorial's Model2onnx callback: vocabulary is in configs.yaml
            with open(os.path.join(os.path.dirname(path), "configs.yaml"), encoding="utf-8") as f:
                c = yaml.safe_load(f)
            self.vocab, self.height, self.width = "".join(c["vocab"]), c["height"], c["width"]
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        self.blank = len(self.vocab)

    def preprocess(self, image: np.ndarray) -> np.ndarray:
        if image.ndim == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        image = cv2.resize(image, (self.width, self.height))
        return np.repeat(image[..., None], 3, -1).astype(np.float32)

    def decode(self, probs: np.ndarray) -> typing.Tuple[str, float]:
        best = probs.argmax(-1)
        keep = np.r_[True, best[1:] != best[:-1]] & (best != self.blank)
        text = "".join(self.vocab[i] for i in best[keep])
        confidence = float(np.exp(np.log(probs.max(-1) + 1e-12).mean()))   # geometric mean of path probabilities
        return text, confidence

    def __call__(self, images: typing.List[np.ndarray], batch_size: int = 64) -> typing.List[typing.Tuple[str, float]]:
        out = []
        for i in range(0, len(images), batch_size):
            x = np.stack([self.preprocess(im) for im in images[i:i + batch_size]])
            probs = self.session.run(None, {self.input_name: x})[0]
            out.extend(self.decode(p) for p in probs)
        return out
