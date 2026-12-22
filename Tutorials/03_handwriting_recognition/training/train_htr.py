"""Train the MLTU tutorial word recogniser and corrected versions of it on IAM words.

Protocol (Sect. 5.1 of the paper): official writer-independent IAM partition, separate
validation and test sets, several seeds, CER/WER over the whole set (Eqs. 1 and 2).

  check the data     python train_htr.py run --data DATA --mltu MLTU --out OUT --check-only
  quick trial        python train_htr.py run --data DATA --mltu MLTU --out OUT --smoke
  main experiment    python train_htr.py run --data DATA --mltu MLTU --out OUT
  results table      python train_htr.py summary --out OUT
  same-size control  python train_htr.py run ... --split random_small --configs tutorial

DATA must contain, at any depth: the unpacked words.tgz, words.txt and forms.txt (ascii.tgz),
and trainset.txt, validationset1.txt, validationset2.txt, testset.txt (official partition).
An interrupted experiment continues from the last saved epoch (every fifth) when the command is repeated.
"""
import argparse, csv, json, os, platform, queue, random, sys, threading, time
from pathlib import Path

import numpy as np

H, W = 32, 128                      # input size, as in the tutorial
BATCH, LR, MAX_EPOCHS = 16, 5e-4, 1000   # tutorial settings
STOP_PATIENCE, LR_PATIENCE, LR_FACTOR = 20, 10, 0.9
SAVE_EVERY = 5                      # epochs between saved states; an interruption costs at most this many
PARTITION = {"train": ["trainset.txt"], "val": ["validationset1.txt", "validationset2.txt"], "test": ["testset.txt"]}
PARTITION_LINES = {"train": 6161, "val": 1840, "test": 1861}   # sizes stated on the IAM website

# layout: how the feature map becomes a sequence; kernel: erosion/dilation kernel size
CONFIGS = {
    "tutorial":      dict(layout="row",    kernel=1),   # original model, erosion/dilation inactive
    "column":        dict(layout="pool",   kernel=1),   # only the sequence layout changed
    "erode":         dict(layout="row",    kernel=3),   # only the augmentation changed
    "corrected":     dict(layout="pool",   kernel=3),   # both changed
    "column_concat": dict(layout="concat", kernel=1),   # optional: rows concatenated, more parameters
    "pad":           dict(layout="row",    kernel=1, resize="pad"),   # original model, aspect ratio kept, padded with white
}
RESIZE = {"mode": "stretch"}        # set per run from CONFIGS[name]; "stretch" is the original behaviour


# ------------------------------------------------------------------ data
def find(root, name):
    hits = sorted(Path(root).rglob(name))
    if not hits:
        sys.exit(f"ERROR: {name} not found under {root}")
    return hits[0]


def load_words(data):
    """Same filter and label rule as the tutorial; also keeps line, form and writer ids."""
    import cv2
    writer = {}
    for l in open(find(data, "forms.txt"), encoding="utf-8"):
        if l.strip() and not l.startswith("#"):
            form, who = l.split()[:2]; writer[form] = who
    entries, faulty = [], 0
    for l in open(find(data, "words.txt"), encoding="utf-8"):
        if not l.strip() or l.startswith("#"):
            continue
        s = l.rstrip("\n").split(" ")
        if s[1] == "err":
            faulty += 1; continue
        p = s[0].split("-")
        entries.append(dict(id=s[0], form="-".join(p[:2]), line="-".join(p[:3]), label=s[-1]))
    e = entries[0]
    root = find(data, e["id"] + ".png").parents[2]
    items, unreadable, t = [], [], time.time()
    for k, e in enumerate(entries):
        path = root / e["id"][:3] / e["form"] / (e["id"] + ".png")
        raw = np.fromfile(path, np.uint8) if path.exists() else np.empty(0, np.uint8)
        img = cv2.imdecode(raw, cv2.IMREAD_GRAYSCALE) if raw.size else None
        if img is None or not e["label"]:
            unreadable.append(e["id"]); continue
        e["img"], e["writer"] = img, writer.get(e["form"])
        items.append(e)
        if (k + 1) % 20000 == 0:
            print(f"  read {k + 1:,} of {len(entries):,} images ({time.time() - t:.0f} s)", flush=True)
    no_writer = sum(e["writer"] is None for e in items)
    print(f"Words usable: {len(items):,}; marked faulty in IAM: {faulty:,}; missing or unreadable images: "
          f"{len(unreadable)} {unreadable[:5]}")
    if no_writer:
        sys.exit(f"ERROR: {no_writer} words have no writer in forms.txt")
    if len(unreadable) > 0.01 * len(entries):
        sys.exit("ERROR: more than 1% of the images are missing. Was words.tgz unpacked completely?")
    return items, len(unreadable)


def make_split(items, data, kind, seed, report=True):
    """writer: official partition. random: the tutorial's 90/10 split of words, without a test set.
    random_small: the same random split, with training words cut to the size of the official training set."""
    if kind in ("random", "random_small"):
        order = np.random.default_rng(seed).permutation(len(items)); n = int(0.9 * len(items))
        parts = {"train": [items[i] for i in order[:n]], "val": [items[i] for i in order[n:]]}
        if kind == "random_small":    # same validation words as "random" with this seed; training words a random subset
            size = len(make_split(items, data, "writer", seed, report=False)[0]["train"])
            keep = np.sort(np.random.default_rng(seed + 1000).choice(n, size, replace=False))
            parts["train"] = [parts["train"][i] for i in keep]
    else:
        parts, seen = {}, {}
        for part, files in PARTITION.items():
            ids = {l.split()[0] for f in files for l in open(find(data, f), encoding="utf-8") if l.strip()}
            for i in ids:
                if i in seen: sys.exit(f"ERROR: line {i} is in both {seen[i]} and {part}")
                seen[i] = part
            if report and len(ids) != PARTITION_LINES[part]:
                print(f"WARNING: {part} lists {len(ids):,} lines, the IAM website states {PARTITION_LINES[part]:,}")
            parts[part] = [e for e in items if e["line"] in ids]
            if not parts[part]: sys.exit(f"ERROR: no words match the {part} line list")
    writers = {p: {e["writer"] for e in v} for p, v in parts.items()}
    if report:
        for p, v in parts.items(): print(f"  {p}: {len(v):,} words, {len(writers[p])} writers")
    shared = {f"{a}/{b}": len(writers[a] & writers[b]) for a, b in [("train", "val"), ("train", "test"), ("val", "test")]
              if a in writers and b in writers}
    if report: print("  writers shared between sets:", shared)
    if kind == "writer" and any(shared.values()):
        sys.exit("ERROR: the partition is not writer-independent. Check that the partition files are the official ones.")
    return parts, shared


# ------------------------------------------------------------------ metrics
def distance(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[-1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def scores(refs, hyps):
    d = [distance(r, h) for r, h in zip(refs, hyps)]
    return dict(cer=100 * sum(d) / sum(map(len, refs)),                       # Eq. (1)
                wer=100 * sum(x > 0 for x in d) / len(d),                     # Eq. (2) for single words
                cer_word_mean=100 * float(np.mean([x / len(r) for x, r in zip(d, refs)])))   # tutorial's average


# ------------------------------------------------------------------ model
def build(layout, n_chars, mltu):
    import importlib.util, keras
    from keras import layers
    from mltu.tensorflow.model_utils import residual_block
    if layout == "row":             # the tutorial's own, unmodified model
        spec = importlib.util.spec_from_file_location("tutorial_model", Path(mltu) / "Tutorials/03_handwriting_recognition/model.py")
        m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
        return m.train_model((H, W, 3), n_chars)
    inp = layers.Input((H, W, 3)); x = layers.Lambda(lambda t: t / 255)(inp)
    for f, s, skip in [(16, 1, True), (16, 2, True), (16, 1, False), (32, 2, True), (32, 1, False),
                       (64, [2, 1], True), (64, 1, True), (64, 1, False), (64, 1, False)]:
        x = residual_block(x, f, activation="leaky_relu", skip_conv=skip, strides=s, dropout=0.2)
    h, w, c = x.shape[1:]
    if layout == "pool":
        x = layers.Reshape((w, c))(layers.MaxPooling2D((h, 1))(x))
    else:
        x = layers.Reshape((w, h * c))(layers.Permute((2, 1, 3))(x))
    x = layers.Dropout(0.2)(layers.Bidirectional(layers.LSTM(128, return_sequences=True))(x))
    return keras.Model(inp, layers.Dense(n_chars + 1, activation="softmax")(x))


def ctc_loss(labels, lengths, probs):
    """Same computation as the tutorial's loss (Keras ctc_batch_cost)."""
    import tensorflow as tf
    sparse = tf.RaggedTensor.from_tensor(labels, lengths=lengths).to_sparse()
    steps = tf.fill([tf.shape(probs)[0]], tf.shape(probs)[1])
    return tf.compat.v1.nn.ctc_loss(tf.cast(sparse, tf.int32), tf.math.log(tf.transpose(probs, [1, 0, 2]) + 1e-7), steps)


# ------------------------------------------------------------------ training
def resize(img):
    import cv2
    if RESIZE["mode"] == "pad":       # keep the aspect ratio: scale to fit W x H, centre on a white canvas
        h, w = img.shape[:2]
        s = min(W / max(w, 1), H / max(h, 1))
        nw, nh = max(1, min(W, round(w * s))), max(1, min(H, round(h * s)))
        small = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
        canvas = np.full((H, W) + img.shape[2:], 255, dtype=img.dtype)
        y0, x0 = (H - nh) // 2, (W - nw) // 2
        canvas[y0:y0 + nh, x0:x0 + nw] = small
        img = canvas
    else:
        img = cv2.resize(img, (W, H))
    return np.repeat(img[..., None], 3, -1) if img.ndim == 2 else img


def batches(items, enc, kernel, seed, epoch):
    """Shuffled, augmented batches, prepared in one background thread so that seeds control them."""
    from mltu.annotations.images import CVImage
    from mltu.augmentors import RandomBrightness, RandomErodeDilate, RandomRotate, RandomSharpen
    aug = [RandomBrightness(), RandomErodeDilate(kernel_size=(kernel, kernel)), RandomSharpen(), RandomRotate(angle=10)]
    q, stop = queue.Queue(64), threading.Event()

    def put(v):
        while not stop.is_set():
            try: q.put(v, timeout=1); return
            except queue.Full: pass

    def work():
        try:
            s = seed * 100003 + epoch
            random.seed(s); np.random.seed(s)
            order = np.random.default_rng(s).permutation(len(items))
            for i in range(0, len(order), BATCH):
                xs, idx = [], order[i:i + BATCH]
                for k in idx:
                    im = CVImage(np.repeat(items[k]["img"][..., None], 3, -1))
                    for a in aug: im, _ = a(im, "")
                    xs.append(resize(im.numpy()))
                put((np.stack(xs).astype("float32"), enc[0][idx], enc[1][idx]))
            put(None)
        except Exception as e:      # shown in the main thread
            put(e)

    threading.Thread(target=work, daemon=True).start()
    try:
        while (b := q.get()) is not None:
            if isinstance(b, Exception): raise b
            yield b
    finally:
        stop.set()


def predict(forward, items, chars):
    out, blank = [], len(chars)
    for i in range(0, len(items), 256):
        x = np.stack([resize(e["img"]) for e in items[i:i + 256]]).astype("float32")
        for path in np.argmax(forward(x).numpy(), -1):       # greedy decoding
            keep = np.r_[True, path[1:] != path[:-1]] & (path != blank)
            out.append("".join(chars[c] for c in path[keep]))
    return out


def save_json(path, obj):
    tmp = path.with_suffix(".tmp"); tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False), encoding="utf-8"); os.replace(tmp, path)


def train_one(name, seed, parts, shared, chars, skipped, a, run_dir):
    import keras, tensorflow as tf
    run_dir.mkdir(parents=True, exist_ok=True)
    result_file, state_file = run_dir / "result.json", run_dir / "state.json"
    settings = dict(config=name, seed=seed, split=a.split, max_epochs=a.epochs, smoke=a.smoke, chars=len(chars),
                    words={p: len(v) for p, v in parts.items()}, **CONFIGS[name])
    for f in (result_file, state_file):
        if f.exists() and json.loads(f.read_text(encoding="utf-8"))["settings"] != settings:
            sys.exit(f"ERROR: {run_dir} holds a run with other settings or data. Use a new --out folder.")
    if result_file.exists():
        print(f"{run_dir.name}: already finished, skipped"); return
    RESIZE["mode"] = CONFIGS[name].get("resize", "stretch")
    keras.backend.clear_session(); keras.utils.set_random_seed(seed)
    model = build(CONFIGS[name]["layout"], len(chars), a.mltu)
    opt = keras.optimizers.Adam(LR); opt.build(model.trainable_variables)
    steps = model.output.shape[1]
    need = lambda t: len(t) + sum(x == y for x, y in zip(t, t[1:]))   # time steps CTC needs
    train = [e for e in parts["train"] if need(e["label"]) <= steps]
    if len(train) < len(parts["train"]): print(f"  {len(parts['train']) - len(train)} training words too long for {steps} steps, left out")
    code = {c: i for i, c in enumerate(chars)}; longest = max(len(e["label"]) for e in train)
    enc = (np.array([[code[c] for c in e["label"]] + [len(chars)] * (longest - len(e["label"])) for e in train], "int32"),
           np.array([len(e["label"]) for e in train], "int32"))

    @tf.function(input_signature=[tf.TensorSpec([None, H, W, 3]), tf.TensorSpec([None, None], tf.int32), tf.TensorSpec([None], tf.int32)])
    def step(x, y, n):
        with tf.GradientTape() as tape:
            loss = tf.reduce_mean(ctc_loss(y, n, model(x, training=True)))
        opt.apply_gradients(zip(tape.gradient(loss, model.trainable_variables), model.trainable_variables))
        return loss
    forward = tf.function(lambda x: model(x, training=False), input_signature=[tf.TensorSpec([None, H, W, 3])])

    ckpt = tf.train.Checkpoint(model=model, optimizer=opt)
    st = dict(settings=settings, epoch=0, best=None, best_epoch=0, lr_wait=0, seconds=0.0, history=[])
    if state_file.exists():
        st = json.loads(state_file.read_text(encoding="utf-8"))
        ckpt.read(str(run_dir / f"last-{st['epoch']}")).assert_existing_objects_matched()
        print(f"{run_dir.name}: continuing after epoch {st['epoch']}")
    val_refs, best_weights = [e["label"] for e in parts["val"]], None

    def save():
        ep = st["epoch"]
        if best_weights is not None: np.savez(run_dir / f"best-{st['best_epoch']}.npz", *best_weights)
        ckpt.write(str(run_dir / f"last-{ep}")); save_json(state_file, st)
        for f in [*run_dir.glob("last-*"), *run_dir.glob("best-*")]:          # older states
            if f.name.split(".")[0] not in (f"last-{ep}", f"best-{st['best_epoch']}"): f.unlink()

    while st["epoch"] < a.epochs and st["epoch"] - st["best_epoch"] < STOP_PATIENCE:
        ep, t0, losses = st["epoch"] + 1, time.time(), []
        for b in batches(train, enc, CONFIGS[name]["kernel"], seed, ep): losses.append(step(*b))
        loss = float(np.mean([float(l) for l in losses]))
        if not np.isfinite(loss): sys.exit(f"ERROR: loss became {loss} in epoch {ep}")
        v = scores(val_refs, predict(forward, parts["val"], chars))
        if st["best"] is None or v["cer"] < st["best"]["cer"]:
            st.update(best=v, best_epoch=ep, lr_wait=0); best_weights = model.get_weights()
        else:
            st["lr_wait"] += 1
            if st["lr_wait"] >= LR_PATIENCE:
                opt.learning_rate.assign(float(opt.learning_rate.numpy()) * LR_FACTOR); st["lr_wait"] = 0
        sec = time.time() - t0; st["seconds"] += sec; st["epoch"] = ep
        st["history"].append(dict(epoch=ep, loss=loss, lr=float(opt.learning_rate.numpy()), seconds=round(sec, 1), **v))
        if ep % SAVE_EVERY == 0: save()
        print(f"{run_dir.name} epoch {ep}: loss {loss:.3f}, validation CER {v['cer']:.2f}%, WER {v['wer']:.2f}%, "
              f"best CER {st['best']['cer']:.2f}% (epoch {st['best_epoch']}), {sec:.0f} s", flush=True)

    if not (run_dir / f"last-{st['epoch']}.index").exists(): save()
    with np.load(run_dir / f"best-{st['best_epoch']}.npz") as z: model.set_weights([z[k] for k in z.files])
    part = "test" if "test" in parts else "val"              # the test set is used only here, once
    hyps = predict(forward, parts[part], chars); refs = [e["label"] for e in parts[part]]
    with open(run_dir / "predictions.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["word_id", "writer", "reference", "prediction"])
        w.writerows([e["id"], e["writer"], e["label"], h] for e, h in zip(parts[part], hyps))
    save_json(result_file, dict(settings=settings, evaluated_on=part, scores=scores(refs, hyps), validation=st["best"],
              best_epoch=st["best_epoch"], epochs=st["epoch"], hours=round(st["seconds"] / 3600, 2), parameters=model.count_params(),
              shared_writers=shared, unreadable_images=skipped,
              versions=dict(python=platform.python_version(), tensorflow=tf.__version__, keras=keras.__version__,
                            gpu=[tf.config.experimental.get_device_details(g).get("device_name") for g in tf.config.list_physical_devices("GPU")])))
    print(f"{run_dir.name}: finished, {part} {scores(refs, hyps)}")


# ------------------------------------------------------------------ commands
def run(a):
    if a.smoke: a.epochs, a.seeds = min(a.epochs, 2), a.seeds[:1]
    items, skipped = load_words(a.data)
    chars = sorted({c for e in items for c in e["label"]})
    print(f"Alphabet: {len(chars)} characters; longest word: {max(len(e['label']) for e in items)}")
    print(f"Split: {a.split}"); parts, shared = make_split(items, a.data, a.split, a.seeds[0])
    if a.check_only: print("Data check passed."); return
    import tensorflow as tf
    gpus = tf.config.list_physical_devices("GPU")
    for g in gpus: tf.config.experimental.set_memory_growth(g, True)
    print("GPU:", gpus or "none found. Training on a processor will be very slow.")
    sys.path.insert(0, str(Path(a.mltu).resolve()))
    out = Path(a.out) / ("smoke" if a.smoke else "runs")
    for seed in a.seeds:                                      # one seed of every model first
        if a.split != "writer": parts, shared = make_split(items, a.data, a.split, seed, report=False)
        use = {p: v[:n] for (p, v), n in zip(parts.items(), (1600, 400, 400))} if a.smoke else parts
        for name in a.configs:
            train_one(name, seed, use, shared, chars, skipped, a, out / f"{a.split}_{name}_seed{seed}")
    if a.smoke: print("\nTrial finished without errors. Error rates near 100% are normal after two epochs."); return
    summary(a)


def summary(a):
    rows = {}
    for f in sorted((Path(a.out) / "runs").glob("*/result.json")):
        r = json.loads(f.read_text(encoding="utf-8")); s = r["settings"]
        rows.setdefault((s["split"], s["config"], r["evaluated_on"], r["parameters"]), []).append(r["scores"])
    if not rows: print("No finished runs yet (quick trials are not counted)."); return
    table = []
    for (split, name, part, n), v in rows.items():
        cell = lambda k: f"{np.mean([x[k] for x in v]):.2f} ± {np.std([x[k] for x in v], ddof=1):.2f}" if len(v) > 1 else f"{v[0][k]:.2f}"
        table.append([split, name, part, len(v), f"{n:,}", cell("cer"), cell("wer"), cell("cer_word_mean")])
    head = ["Split", "Model", "Evaluated on", "Runs", "Parameters", "CER, %", "WER, %", "CER as in tutorial (mean per word), %"]
    with open(Path(a.out) / "results.csv", "w", newline="", encoding="utf-8-sig") as f: csv.writer(f).writerows([head] + table)
    width = [max(len(str(r[i])) for r in [head] + table) for i in range(len(head))]
    print("\nMean ± standard deviation over runs")
    for r in [head] + table: print("  ".join(str(c).ljust(w) for c, w in zip(r, width)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run"); s = sub.add_parser("summary")
    for q_ in (r, s): q_.add_argument("--out", required=True)
    r.add_argument("--data", required=True); r.add_argument("--mltu", required=True)
    r.add_argument("--configs", nargs="+", default=["tutorial", "corrected"], choices=list(CONFIGS))
    r.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    r.add_argument("--split", choices=["writer", "random", "random_small"], default="writer")
    r.add_argument("--epochs", type=int, default=MAX_EPOCHS)
    r.add_argument("--check-only", action="store_true"); r.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    run(args) if args.cmd == "run" else summary(args)
