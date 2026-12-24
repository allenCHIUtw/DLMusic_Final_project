#!/usr/bin/env bash
# 【V5A3】背景排隊訓練：關掉終端機也會繼續；GPU 顯存足夠才開始；一個跑完再跑下一個。
#
#   bash run_v5a3.sh v5a1 v5a2                            # 依序訓練（--arch）
#   bash run_v5a3.sh v5a1 v5a2 -- --chord-path bar         # -- 後面的選項會傳給每一個 train_v5a3.py
#   bash run_v5a3.sh jobs runs/queue_v5a3.txt             # 讀工作清單：每行「arch 選項…」，# 是註解；執行中可再往後加行
#   bash run_v5a3.sh status                               # 看進度
#   bash run_v5a3.sh stop                                 # 停止（只停這個腳本啟動的訓練）
#
# 重下同一個指令會從上次的 epoch 接著跑；已經跑完的會直接跳過。
# 可調（寫在指令前面）：NEED_MB=8000 需要的空閒顯存（實測峰值約 6 GB）；CHECK_SEC=60 多久檢查一次；PY=python 路徑
cd "$(dirname "$(readlink -f "$0")")" || exit 1
PY=${PY:-/home/r14942135/miniconda3/envs/env01/bin/python}
NEED_MB=${NEED_MB:-8000}
CHECK_SEC=${CHECK_SEC:-60}
THETA=runs/hum_fit_v3/fit.json
LOGS=runs/logs_v5a3
PIDF=$LOGS/queue.pid
QLOG=$LOGS/queue.log
mkdir -p "$LOGS"

running() {     # pid 檔裡的程序還在，而且真的是這個腳本
  [[ -s $PIDF ]] && ps -o args= -p "$(<"$PIDF")" 2>/dev/null | grep -q 'run_v5a3.sh __queue'
}
say() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
wait_gpu() {
  local free told=
  while :; do
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 0 2>/dev/null)
    [[ $free =~ ^[0-9]+$ ]] || { say "讀不到 GPU 狀態，停止"; exit 1; }
    ((free >= NEED_MB)) && { say "GPU 空閒 ${free} MB，開始"; return; }
    [[ $told ]] || say "GPU 只剩 ${free} MB，等到有 ${NEED_MB} MB…"
    told=1
    sleep "$CHECK_SEC"
  done
}

case ${1:-} in
  status)
    running && echo "執行中（PID $(<"$PIDF")）" || echo "沒有在執行"
    [[ -f $QLOG ]] && { echo "--- $QLOG"; tail -n 8 "$QLOG"; }
    last=$(ls -t "$LOGS"/train_*.log 2>/dev/null | head -1)
    [[ $last ]] && { echo "--- $last"; tail -n 5 "$last"; }
    exit 0 ;;
  stop)
    running || { echo "沒有在執行"; exit 0; }
    kill -TERM -- "-$(<"$PIDF")" && rm -f "$PIDF" && echo "已停止。重下同一個指令會從最後一個完成的 epoch 接著跑"
    exit ;;
  __queue) shift ;;
  ''|-h|--help) sed -n '2,11p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
  *)
    if [[ $1 == jobs ]]; then
      [[ -s ${2:-} ]] || { echo "找不到工作清單：${2:-（沒給）}"; exit 1; }
      bad=$(grep -vE '^[[:space:]]*(#|$)' "$2" | grep -vE '^(v5a1|v5a2)( |$)') && { echo "看不懂的行：$bad"; exit 1; }
    else
    for a in "$@"; do
      [[ $a == -- ]] && break
      [[ $a =~ ^(v5a1|v5a2)$ ]] || { echo "不認得的 arch：$a（可用 v5a1 v5a2；其他選項放在 -- 後面）"; exit 1; }
    done
    [[ $1 == -- ]] && { echo "至少要給一個 arch"; exit 1; }
    fi
    running && { echo "已經有一個排程在跑（PID $(<"$PIDF")）；先用 status 查看或 stop 停止"; exit 1; }
    export PY NEED_MB CHECK_SEC
    # setsid：自成一個程序群組，stop 時才能連訓練和 dataloader 一起停
    nohup setsid bash run_v5a3.sh __queue "$@" >> "$QLOG" 2>&1 < /dev/null &
    sleep 1
    running || { echo "啟動失敗："; tail -n 5 "$QLOG"; exit 1; }
    echo "已在背景開始（PID $(<"$PIDF")），可以關掉終端機"
    echo "看進度：bash run_v5a3.sh status    紀錄：$LOGS/"
    exit 0 ;;
esac

# ---------------- 以下在背景執行
echo $$ > "$PIDF"
bad=0
run_one() {     # run_one <arch> [選項…]
  local s=$1 log try mark code; shift
  log=$LOGS/train_${s}_$(date +%m%d_%H%M%S).log
  for try in 1 2 3 4 5; do
    wait_gpu
    say "$s $* 開始（第 $try 次），紀錄 $log"
    mark=$(wc -c 2>/dev/null < "$log" || echo 0)
    "$PY" -u src/train_v5a3.py --arch "$s" --theta "$THETA" --aug --resume "$@" >> "$log" 2>&1 < /dev/null
    code=$?
    ((code == 0)) && { say "$s $* 完成"; return; }
    if tail -c +$((mark + 1)) "$log" | grep -qi 'out of memory' && ((try < 5)); then
      say "$s 顯存不足（別人的程式可能變大了），稍後從上次的 epoch 重試"
      sleep "$CHECK_SEC"
    else
      say "$s $* 失敗（代碼 $code），看 $log；繼續下一個"; bad=1; return
    fi
  done
}
if [[ $1 == jobs ]]; then
  say "工作清單：$2"
  i=0
  while :; do   # 每做完一個就重讀清單，所以執行中可以往後加行
    mapfile -t jobs < <(grep -vE '^[[:space:]]*(#|$)' "$2")
    ((i < ${#jobs[@]})) || break
    read -ra job <<< "${jobs[i]}"
    run_one "${job[@]}"
    i=$((i + 1))
  done
else
  stages=()
  while (($#)); do
    [[ $1 == -- ]] && { shift; break; }
    stages+=("$1"); shift
  done
  say "排程：${stages[*]}；額外選項：${*:-無}"
  for s in "${stages[@]}"; do run_one "$s" "$@"; done
fi
say "排程結束$( ((bad)) && echo '，有訓練失敗')"
rm -f "$PIDF"
