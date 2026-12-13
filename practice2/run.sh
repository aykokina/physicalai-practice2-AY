#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
mkdir -p logs
exec 9>logs/practice2.lock
flock -n 9 || { echo 'Другой запуск Практики 2 уже работает.' >&2; exit 1; }
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export PYTHONDONTWRITEBYTECODE=1

if (( $# == 0 )); then
    set -- baseline num_envs_2048 box_target_strong qpos_strong gripper_box_half
fi

for experiment in "$@"; do
    num_envs=4096
    reward=()
    case "$experiment" in
        baseline) ;;
        num_envs_2048) num_envs=2048 ;;
        box_target_strong) reward=(--reward-scale box_target 40.0) ;;
        qpos_strong) reward=(--reward-scale robot_target_qpos 30.0) ;;
        gripper_box_half) reward=(--reward-scale gripper_box 2.0) ;;
        *) echo "Неизвестный эксперимент: $experiment" >&2; exit 2 ;;
    esac

    run_dir="logs/$experiment"
    mkdir -p "$run_dir"
    train=(python3 -u train.py --exp_name "$experiment" --device cuda:0 --num_envs "$num_envs" --max_iters 1001 --seed 42 "${reward[@]}")
    inference=(python3 -u inference.py --checkpoint "$run_dir/model_1000.pt" --device cuda:0 --episodes 10 --seed 42 --record "$run_dir/video.mp4")
    if [[ -f "$run_dir/inference.ok" ]]; then
        echo "$experiment: проверка уже завершена."
        continue
    fi

    if [[ ! -f "$run_dir/train.ok" ]]; then
        if [[ -e "$run_dir/train.log" ]]; then
            echo "$experiment: обнаружен незавершённый train.log. Проверьте его перед повтором." >&2
            exit 1
        fi
        printf '%s %s\n' "$(date -Is)" "$experiment: обучение"
        printf '%q ' "${train[@]}" >"$run_dir/train-command.txt"
        printf '\n' >>"$run_dir/train-command.txt"
        "${train[@]}" >"$run_dir/train.log" 2>&1
        test -s "$run_dir/model_1000.pt"
        touch "$run_dir/train.ok"
    fi

    printf '%s %s\n' "$(date -Is)" "$experiment: инференс"
    printf '%q ' "${inference[@]}" >"$run_dir/inference-command.txt"
    printf '\n' >>"$run_dir/inference-command.txt"
    "${inference[@]}" >"$run_dir/inference.log" 2>&1
    grep -q 'success rate = [0-9]\+/10' "$run_dir/inference.log"
    ffmpeg_bin=$(python3 -c 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())')
    "$ffmpeg_bin" -hide_banner -v error -xerror -i "$run_dir/video.mp4" -f null -
    touch "$run_dir/inference.ok"
    printf '%s %s\n' "$(date -Is)" "$experiment: обучение, инференс и декодирование видео завершены"
done
