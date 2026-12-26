from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd


def summarize(root, dirs):
    table = pd.read_csv(root / "summary.csv")
    fig, ax = plt.subplots(figsize=(10, 5))
    for folder, name in zip(dirs, table.experiment):
        data = pd.read_csv(folder / "curve.csv")
        ax.plot(data.iteration, data.mean_reward.rolling(10, min_periods=1).mean(),
                label=name)
    ax.set(xlabel="Итерация", ylabel="Средняя награда за 10 итераций")
    ax.grid(alpha=0.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(root / "learning_curves.png", dpi=150)
    plt.close(fig)

    lines = [
        "# PandaPickCube · результаты обучения",
        "",
        "Успех засчитывается, если в конце эпизода куб находится менее чем в 5 см от цели.",
        "Для всех моделей использованы одинаковые начальные состояния (seed 42–51).",
        "",
        "| Опыт | Изменение | Награда | Δ награды | SR | Δ SR, п. п. | Захваты | Время, мин |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in table.itertuples():
        lines.append(f"| {row.experiment} | {row.change} | {row.mean_reward:.2f} | "
                     f"{row.delta_reward:+.2f} | {row.SR} | {row.delta_SR_pp:+.0f} | "
                     f"{row.grasps}/10 | {row.seconds / 60:.1f} |")
    lines += ["", "![Кривые обучения](learning_curves.png)", ""]
    if len(table) == 5:
        base, test = table.iloc[0], table.iloc[-1]
        lower = [test.grasps < base.grasps, test.SR_percent < base.SR_percent]
        verdict = ["не подтвердилась", "подтвердилась частично", "подтвердилась"][sum(lower)]
        lines += ["## Проверка гипотезы", "",
                  f"При увеличении веса no_floor_collision до 2.5 число захватов изменилось с {base.grasps} до {test.grasps}, SR с {base.SR} до {test.SR}.",
                  f"В этой серии гипотеза {verdict}. Один эпизод меняет SR на 10 п. п.",
                  "При разных весах награды успешность переноса сравниваю по SR."]
    (root / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    summarize(root, [root / "logs" / name for name in pd.read_csv(root / "summary.csv").experiment])
