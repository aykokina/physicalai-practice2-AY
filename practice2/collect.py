"""Collect completed AY runs into Git-friendly tables and a learning-curve figure."""

import argparse
import csv
import json
import re
import time
from pathlib import Path
from statistics import median

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


ROOT = Path(__file__).resolve().parents[1]
LOGS = ROOT / "logs"
RESULTS = ROOT / "practice2" / "results"
RUNS = ("baseline", "num_envs_2048", "box_target_strong", "qpos_strong", "gripper_box_half")
EPISODE = re.compile(
    r"Эпизод (\d+)/10: reward = ([\d.-]+), захват: ([✔✘]), успех: ([✔✘]) "
    r"\(расстояние до цели = ([\d.]+) м, threshold = 0\.05 м\)"
)


def read_curve(run_dir):
    events = EventAccumulator(str(run_dir), size_guidance={"scalars": 0})
    events.Reload()
    return events.Scalars("Train/mean_reward")


def read_run(run):
    run_dir = LOGS / run
    train_log = (run_dir / "train.log").read_text(encoding="utf-8")
    elapsed = re.search(r"Обучение завершено за (\d+) с", train_log)
    inference_log = (run_dir / "inference.log").read_text(encoding="utf-8")
    episodes = [
        {"run": run, "episode": int(ep), "evaluation_reward": float(reward),
         "grasp": int(grasp == "✔"), "success": int(success == "✔"),
         "final_distance_m": float(distance)}
        for ep, reward, grasp, success, distance in EPISODE.findall(inference_log)
    ]
    if elapsed is None or [ep["episode"] for ep in episodes] != list(range(1, 11)):
        raise ValueError(f"{run}: missing training time or one of the ten episodes")
    curve = read_curve(run_dir)
    if curve[-1].step != 1000:
        raise ValueError(f"{run}: final TensorBoard step is {curve[-1].step}, expected 1000")
    settings = json.loads((run_dir / "run-settings.json").read_text(encoding="utf-8"))
    metrics = {"run": run, "training_command": (run_dir / "train-command.txt").read_text().strip(),
               "num_envs": settings["num_envs"], "mean_reward": curve[-1].value,
               "grasps": sum(ep["grasp"] for ep in episodes),
               "successes": sum(ep["success"] for ep in episodes),
               "training_seconds": int(elapsed[1])}
    return metrics, episodes, curve


def save_csv(name, fields, rows):
    with (RESULTS / name).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def save_plot(curves):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, (combined, unchanged) = plt.subplots(2, 1, figsize=(10, 8), layout="constrained")
    for (run, curve), color in zip(curves.items(), plt.rcParams["axes.prop_cycle"].by_key()["color"]):
        steps = [point.step for point in curve]
        rewards = [point.value for point in curve]
        combined.plot(steps, rewards, color=color, label=run, linewidth=1.5)
        if run in ("baseline", "num_envs_2048"):
            unchanged.plot(steps, rewards, color=color, label=run, linewidth=1.5)
    combined.set_title("Все запуски · разные шкалы награды")
    unchanged.set_title("Масштаб обучения · одна шкала награды")
    for axes in (combined, unchanged):
        axes.set(xlabel="Итерация PPO", ylabel="Средняя награда")
        axes.grid(alpha=0.25)
        if axes.lines:
            axes.legend(loc="best")
    figure.savefig(RESULTS / "learning-curves.png", dpi=140)
    plt.close(figure)


def collect(completed):
    RESULTS.mkdir(parents=True, exist_ok=True)
    runs = {}
    episodes = []
    curves = {}
    for run in completed:
        metrics, run_episodes, curve = read_run(run)
        runs[run] = metrics
        episodes.extend(run_episodes)
        curves[run] = curve

    lines = ["# Результаты · Практика 2 · AY", "",
             "SR — число успешных эпизодов из десяти. Время — обучение без инференса.", "",
             "| Запуск | mean_reward | Δ награды | Захваты | SR | Δ успехов | Время, мин |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    baseline = runs.get("baseline")
    for run in RUNS:
        metrics = runs.get(run)
        if metrics is None:
            lines.append(f"| `{run}` | — | — | — | — | — | — |")
            continue
        reward_delta = 100 * (metrics["mean_reward"] / baseline["mean_reward"] - 1)
        sr_delta = metrics["successes"] - baseline["successes"]
        metrics.update(reward_delta_pct=reward_delta, successes_delta=sr_delta)
        minutes = metrics["training_seconds"] / 60
        lines.append(f"| `{run}` | {metrics['mean_reward']:.2f} | {reward_delta:+.1f}% | "
                     f"{metrics['grasps']}/10 | {metrics['successes']}/10 | {sr_delta:+d} | {minutes:.1f} |")

    if runs:
        lines.extend(["", "## Поведение по метрикам инференса", ""])
        for run in completed:
            observed = [episode for episode in episodes if episode["run"] == run]
            no_grasp = sum(not ep["grasp"] for ep in observed)
            held_without_success = sum(ep["grasp"] and not ep["success"] for ep in observed)
            distance_cm = 100 * median(ep["final_distance_m"] for ep in observed)
            lines.append(f"- `{run}`. Без зафиксированного подъёма куба {no_grasp}/10, "
                         f"с подъёмом без успешного переноса {held_without_success}/10. "
                         f"Медиана конечного расстояния до цели {distance_cm:.1f} см.")

    if all(run in runs for run in RUNS[:4]):
        variants = [runs[run] for run in RUNS[1:4]]
        largest_change = max(abs(run["successes_delta"]) for run in variants)
        most_affected = ", ".join(f"`{run['run']}`" for run in variants
                                  if abs(run["successes_delta"]) == largest_change)
        fastest = min((runs[run] for run in RUNS[:4]), key=lambda run: run["training_seconds"])
        lines.extend(["", "## Сравнение обязательных экспериментов", "",
                      f"Наибольшая разница с baseline по SR составила {largest_change}/10 ({most_affected}). "
                      f"Наименьшее время обучения у `{fastest['run']}` "
                      f"({fastest['training_seconds'] / 60:.1f} мин). "
                      "В вариантах с изменёнными весами `mean_reward` измерен по собственной "
                      "функции награды. Для вывода о качестве переносов используется SR."])

    if "gripper_box_half" in runs:
        experiment = runs["gripper_box_half"]
        reward_confirmed = "подтвердился" if experiment["reward_delta_pct"] <= -5 else "не подтвердился"
        sr_confirmed = "подтвердился" if experiment["successes_delta"] <= -2 else "не подтвердился"
        lines.extend(["", "## Проверка гипотезы `gripper_box_half`", "",
                      f"- Прогноз по `mean_reward` {reward_confirmed}. Изменение составило "
                      f"{experiment['reward_delta_pct']:+.1f}% при пороге −5%.",
                      f"- Прогноз по SR {sr_confirmed}. Изменение составило "
                      f"{experiment['successes_delta']:+d} успешных эпизодов при пороге −2.",
                      f"- Захваты изменились с {baseline['grasps']}/10 до {experiment['grasps']}/10.",
                      "- Оценка относится к одному seed обучения и десяти начальным состояниям."])

    (RESULTS / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if runs:
        save_csv("runs.csv", list(next(iter(runs.values()))), runs.values())
        save_csv("episodes.csv", list(episodes[0]), episodes)
        save_plot(curves)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--watch", action="store_true", help="Update the report after each experiment")
    args = parser.parse_args()
    previous = None
    while True:
        completed = tuple(run for run in RUNS if (LOGS / run / "inference.ok").is_file())
        if completed != previous:
            collect(completed)
            previous = completed
            print(f"Отчёт обновлён. Завершено {len(completed)}/{len(RUNS)}", flush=True)
        if not args.watch or (LOGS / "practice2-run.exit").is_file():
            break
        time.sleep(20)


if __name__ == "__main__":
    main()
