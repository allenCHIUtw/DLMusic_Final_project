#!/usr/bin/env bash
# Source this file to configure the current shell for Hum2Edit.
if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  printf '%s\n' '請使用 source env.sh，以便設定目前的 shell。' >&2
  exit 1
fi

_hum2edit_setup() {
  local project_root node_bin python_bin model_source model_kind model_checkpoint
  project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)" || return 1
  node_bin="$project_root/.tools/node-v26.14.0-linux-x64/bin"
  python_bin="$project_root/backend/.venv/bin"
  model_kind="${HUMTRANS_MODEL:-harmonic_cqt}"
  model_source="${HUMTRANS_SOURCE:-$project_root/backend/vendor/humming_transcription}"
  if [[ "$model_kind" == cqt_1d ]]; then
    model_checkpoint="${HUMTRANS_CHECKPOINT:-$model_source/cqt_1d.pt}"
  elif [[ "$model_kind" == harmonic_cqt ]]; then
    model_checkpoint="${HUMTRANS_CHECKPOINT:-$model_source/harmonic_cqt.pt}"
  else
    printf '不支援的 HUMTRANS_MODEL：%s（請使用 cqt_1d 或 harmonic_cqt）\n' "$model_kind" >&2
    return 1
  fi
  if [[ ! -x "$node_bin/node" || ! -x "$python_bin/python" ]]; then
    printf '%s\n' '找不到專案的 Node.js 或 Python 環境；請依 README 先安裝依賴。' >&2
    return 1
  fi

  # Avoid adding duplicate PATH entries when the script is sourced repeatedly.
  case ":$PATH:" in *":$node_bin:"*) ;; *) PATH="$node_bin:$PATH" ;; esac
  case ":$PATH:" in *":$python_bin:"*) ;; *) PATH="$python_bin:$PATH" ;; esac
  export PATH
  export HUMTRANS_MODEL="$model_kind" HUMTRANS_SOURCE="$model_source" HUMTRANS_CHECKPOINT="$model_checkpoint"
  export VITE_HUMTRANS_MODE="${VITE_HUMTRANS_MODE:-remote}"

  if [[ ! -f "$model_source/model.py" || ! -f "$model_checkpoint" ]]; then
    printf '%s\n' '注意：找不到轉譜模型程式或權重，後端會回報模型未就緒。' >&2
  fi
  if ! command -v ffmpeg >/dev/null 2>&1; then
    printf '%s\n' '注意：找不到 ffmpeg，音訊轉譜需要先安裝 ffmpeg。' >&2
  fi
  printf 'Hum2Edit 環境已設定（轉譜：%s；前端模式：%s）。\n' "$HUMTRANS_MODEL" "$VITE_HUMTRANS_MODE"
}

_hum2edit_setup
_hum2edit_status=$?
unset -f _hum2edit_setup
if (( _hum2edit_status != 0 )); then
  unset _hum2edit_status
  return 1
fi
unset _hum2edit_status
