#!/usr/bin/env bash
# Trains all models on a rented GPU machine (Vast.ai or similar) without supervision.
#   bash vast_run.sh setup    install software, unpack IAM, check data and GPU (once)
#   bash vast_run.sh start    train in the background; continues unfinished runs
#   bash vast_run.sh status   show progress
#   bash vast_run.sh stop     stop training; "start" continues from the last saved epoch
#   bash vast_run.sh pack     collect the results in results.tgz
# Options:  JOBS=2 bash vast_run.sh start    number of models trained at once (default: chosen from the hardware)
#           WHAT=main bash vast_run.sh start only the original and corrected model (6 runs instead of 15)
#           WHAT=small bash vast_run.sh start  only the same-size random-split control (3 runs)
#           WHAT=pad bash vast_run.sh start    aspect-preserving padding instead of stretching, original model,
#                                              seeds 1-3 (3 runs; needs the train_htr.py that defines "pad")
#           WHAT=seeds bash vast_run.sh start  extra seeds of the original and column-wise model on the
#                                              writer-independent split (seeds 4 and 5: 4 runs); SEEDS="4 5 6 7 8" for 10 runs
set -uo pipefail
HTR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; SELF="$HTR/$(basename "${BASH_SOURCE[0]}")"
ENV="$HTR/env"; DATA="$HTR/iam"; MLTU="$HTR/mltu"; OUT="$HTR/results"; LOGS="$OUT/logs"; PY="$ENV/bin/python"
TF_PACKAGE="${TF_PACKAGE:-tensorflow[and-cuda]==2.22.0}"; NEED_GPU="${NEED_GPU:-1}"; EXTRA="${EXTRA:-}"
die() { echo "ERROR: $*" >&2; exit 1; }
running() {    # true only if the saved process number still belongs to this script (it may not after a reboot)
  local p; p=$(cat "$HTR/worker.pid" 2>/dev/null) && grep -q "_worker" "/proc/$p/cmdline" 2>/dev/null
}

jobs_list() {   # split config seed
  local s c
  if [ "${WHAT:-all}" = pad ]; then for s in ${SEEDS:-$(cat "$HTR/seeds" 2>/dev/null || echo 1 2 3)}; do echo "writer pad $s"; done; return 0; fi
  if [ "${WHAT:-all}" = seeds ]; then for s in ${SEEDS:-$(cat "$HTR/seeds" 2>/dev/null || echo 4 5)}; do for c in tutorial column; do echo "writer $c $s"; done; done; return 0; fi
  if [ "${WHAT:-all}" = small ]; then for s in 1 2 3; do echo "random_small tutorial $s"; done; return 0; fi
  for s in 1 2 3; do for c in tutorial corrected; do echo "writer $c $s"; done; done
  [ "${WHAT:-all}" = main ] && return 0
  for s in 1 2 3; do for c in column erode; do echo "writer $c $s"; done; done
  for s in 1 2 3; do echo "random tutorial $s"; done
}

cores() {       # containers often see all processors of the host, so the container limit is read too
  local n q p; n=$(nproc)
  if [ -r /sys/fs/cgroup/cpu.max ]; then read -r q p < /sys/fs/cgroup/cpu.max; [ "$q" != max ] && [ $((q / p)) -lt "$n" ] && n=$((q / p)); fi
  [ "$n" -lt 1 ] && n=1; echo "$n"
}
ram_gb() {
  local m l; m=$(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo)
  if [ -r /sys/fs/cgroup/memory.max ]; then l=$(cat /sys/fs/cgroup/memory.max); [ "$l" != max ] && l=$((l / 1073741824)) && [ "$l" -lt "$m" ] && m=$l; fi
  echo "$m"
}
auto_jobs() {   # per model: 3 cores, 6 GB memory, 4 GB GPU memory; never more than 5
  local n=5 g c r; c=$(( $(cores) / 3 )); r=$(( $(ram_gb) / 6 )); g=5
  command -v nvidia-smi >/dev/null && g=$(( $(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1) / 4000 ))
  for x in $c $r $g; do [ "$x" -lt $n ] && n=$x; done
  [ $n -lt 1 ] && n=1; echo $n
}

setup() {
  set -e
  [ -f "$HTR/train_htr.py" ] || die "train_htr.py is not in $HTR"
  if [ "$NEED_GPU" = 1 ]; then nvidia-smi -L || die "no NVIDIA GPU on this machine"; fi
  local missing=""; for t in git unzip; do command -v $t >/dev/null || missing="$missing $t"; done
  python3 -c "import ensurepip, venv" 2>/dev/null || missing="$missing python3-venv"
  if [ -n "$missing" ]; then echo "Installing$missing"; apt-get update -qq; DEBIAN_FRONTEND=noninteractive apt-get install -y -qq $missing >/dev/null; fi
  python3 -c "import sys; sys.exit(not (3,10) <= sys.version_info[:2] <= (3,13))" || die "Python 3.10-3.13 is needed, found $(python3 -V). Choose another template."
  echo "1/4 Installing TensorFlow (several minutes)"
  [ -x "$PY" ] && "$PY" -m pip --version >/dev/null 2>&1 || python3 -m venv --clear "$ENV"
  "$PY" -m pip install -q --upgrade pip
  "$PY" -m pip install -q "$TF_PACKAGE" keras==3.16.0 opencv-python-headless pandas tqdm pyyaml pillow
  echo "2/4 Getting the tutorial code"
  [ -d "$MLTU/.git" ] || git clone -q "${MLTU_URL:-https://github.com/pythonlessons/mltu}" "$MLTU"
  git -C "$MLTU" checkout -q f303345
  echo "3/4 Unpacking and checking IAM"
  if [ ! -f "$DATA/unpacked" ]; then
    mkdir -p "$DATA/words" "$DATA/meta"; local a z t
    for a in words ascii; do
      z=$(ls "$HTR/$a".tgz "$HTR/$a".tar.gz "$HTR/$a".tar 2>/dev/null | head -1 || true); [ -n "$z" ] || die "$a.tgz is not in $HTR"
      tar --no-same-owner -xf "$z" -C "$DATA/$([ $a = words ] && echo words || echo meta)"
    done
    for z in "$HTR"/*.zip; do if [ -e "$z" ]; then unzip -qo "$z" -d "$DATA/meta"; fi; done
    for t in trainset validationset1 validationset2 testset; do if [ -e "$HTR/$t.txt" ]; then cp "$HTR/$t.txt" "$DATA/meta/"; fi; done
    touch "$DATA/unpacked"
  fi
  "$PY" "$HTR/train_htr.py" run --data "$DATA" --mltu "$MLTU" --out "$OUT" --check-only || { rm -f "$DATA/unpacked"; die "the data check failed"; }
  echo "4/4 Quick training trial"
  if [ "$NEED_GPU" = 1 ]; then
    TF_CPP_MIN_LOG_LEVEL=2 "$PY" -c "import tensorflow as tf, sys; g=tf.config.list_physical_devices('GPU'); print('TensorFlow GPU:', g); sys.exit(not g)" || die "TensorFlow does not see the GPU. Choose another machine or template."
  fi
  rm -rf "$OUT/smoke"; mkdir -p "$LOGS"
  "$PY" "$HTR/train_htr.py" run --data "$DATA" --mltu "$MLTU" --out "$OUT" --smoke > "$LOGS/trial.log" 2>&1 || { tail -15 "$LOGS/trial.log"; die "the trial failed"; }
  touch "$HTR/ready"
  echo; echo "Setup finished. $(cores) cores, $(ram_gb) GB memory: $(auto_jobs) model(s) will be trained at once."
  echo "Next: bash $SELF start"
}

one() {         # one training run, with its own log
  local name="$1_$2_seed$3"
  [ -f "$OUT/runs/$name/result.json" ] && return 0
  echo "$(date '+%F %T') start $name" >> "$LOGS/worker.log"
  # shellcheck disable=SC2086
  if "$PY" "$HTR/train_htr.py" run --data "$DATA" --mltu "$MLTU" --out "$OUT" --split "$1" --configs "$2" --seeds "$3" $EXTRA >> "$LOGS/$name.log" 2>&1
  then echo "$(date '+%F %T') finished $name" >> "$LOGS/worker.log"
  else echo "$(date '+%F %T') FAILED $name" >> "$LOGS/worker.log"; return 1; fi
}

worker() {
  export OMP_NUM_THREADS=2 TF_NUM_INTRAOP_THREADS=2 TF_NUM_INTEROP_THREADS=2 OPENCV_FOR_THREADS_NUM=1 TF_CPP_MIN_LOG_LEVEL=1 PYTHONUNBUFFERED=1
  local pass
  for pass in 1 2 3; do     # a failed run is tried again, from its last saved epoch
    jobs_list | xargs -P "$JOBS" -L 1 bash "$SELF" _one && break
    sleep 10
  done
  "$PY" "$HTR/train_htr.py" summary --out "$OUT" > "$OUT/results.txt" 2>&1
  echo "$(date '+%F %T') worker ended" >> "$LOGS/worker.log"
}

start() {
  [ -f "$HTR/ready" ] || die "run this first: bash $SELF setup"
  running && die "training is already running. See: bash $SELF status"
  export JOBS="${JOBS:-$(auto_jobs)}" WHAT="${WHAT:-all}" SEEDS="${SEEDS:-$([ "${WHAT:-all}" = pad ] && echo 1 2 3 || echo 4 5)}" EXTRA; mkdir -p "$LOGS"
  echo "$(date '+%F %T') worker started, $JOBS at once, $WHAT" >> "$LOGS/worker.log"
  setsid nohup bash "$SELF" _worker </dev/null >> "$LOGS/worker.log" 2>&1 &
  echo $! > "$HTR/worker.pid"; echo "$WHAT" > "$HTR/what"; echo "${SEEDS:-$([ "$WHAT" = pad ] && echo 1 2 3 || echo 4 5)}" > "$HTR/seeds"; sleep 1
  running || die "training did not start. See $LOGS/worker.log"
  echo "Training $(jobs_list | wc -l) runs, $JOBS at once. You can disconnect now. Progress: bash $SELF status"
}

status() {
  [ -f "$HTR/what" ] && WHAT=$(cat "$HTR/what")
  local a b c n total=0 done_=0 line
  running && echo "Training is RUNNING." || echo "Training is NOT running."
  while read -r a b c; do
    n="${a}_${b}_seed$c"; total=$((total + 1))
    if [ -f "$OUT/runs/$n/result.json" ]; then done_=$((done_ + 1)); echo "  done     $n"
    elif [ -f "$LOGS/$n.log" ]; then
      line=$(grep -E "^$n epoch|^ERROR|Error" "$LOGS/$n.log" | tail -1); echo "  started  ${line:-$n: preparing}"
    else echo "  waiting  $n"; fi
  done < <(jobs_list)
  echo "$done_ of $total runs finished."
  [ "$done_" = "$total" ] || grep "FAILED" "$LOGS/worker.log" 2>/dev/null | tail -3
  command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total --format=csv,noheader
  if [ "$done_" = "$total" ]; then echo "ALL FINISHED. Copy the results folder to your computer, then delete the machine."; cat "$OUT/results.txt" 2>/dev/null; fi
}

case "${1:-}" in
  setup) setup ;;
  start) start ;;
  status) status ;;
  stop) if running; then p=$(cat "$HTR/worker.pid"); kill -TERM -- "-$p"; sleep 3; kill -KILL -- "-$p" 2>/dev/null; echo "Stopped."; else echo "Nothing is running."; fi ;;
  pack) tar -czf "$HTR/results.tgz" --exclude='last-*' --exclude=smoke -C "$HTR" results && echo "Created $HTR/results.tgz" ;;
  _one) one "$2" "$3" "$4" ;;
  _worker) worker ;;
  *) sed -n '2,10p' "$SELF" ;;
esac
