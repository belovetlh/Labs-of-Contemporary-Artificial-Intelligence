"""在 Kaggle 新代码格中粘贴本文件，或从仓库运行 python notebooks/kaggle_final.py。"""
import json
from pathlib import Path
from shutil import make_archive
import subprocess
import sys


def main():
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("请先在 Kaggle Settings 中启用 GPU")
    work = Path("/kaggle/working")
    repo = work / "lab3"
    if not (repo / "train.py").is_file():
        subprocess.run([
            "git", "clone", "--depth", "1", "--branch", "lab3",
            "https://github.com/belovetlh/Labs-of-Contemporary-Artificial-Intelligence.git",
            str(repo),
        ], check=True)

    output = repo / "outputs"
    scores = {}
    for model in ("resnet18", "resnet18_se"):
        name = "final_" + model
        print(f"开始 {name}，设备 {torch.cuda.get_device_name(0)}", flush=True)
        args = [sys.executable, "-u", "train.py", "--name", name, "--model", model,
                "--aug", "autoaugment", "--warmup-epochs", "5", "--epochs", "200", "--resume"]
        # 训练入口保留全部原始指标；选模前只在屏幕展示训练和验证进度。
        with subprocess.Popen(args, cwd=repo, stdout=subprocess.PIPE, text=True) as proc:
            for line in proc.stdout:
                if " | epoch " in line or "跳过" in line:
                    print(line.rstrip(), flush=True)
            if proc.wait() != 0:
                raise RuntimeError(f"{name} 训练中断，请查看错误信息及 outputs/{name}/train.log")

        history = json.loads((output / name / "history.json").read_text(encoding="utf-8"))
        if [row["epoch"] for row in history] != list(range(1, 201)):
            raise ValueError(f"{name} 的日志未包含完整的 200 轮")
        best = max(history, key=lambda row: row["val_acc"])
        scores[name] = {"best_epoch": best["epoch"], "best_val_acc": best["val_acc"]}
        archive = make_archive(str(work / (name + "_full")), "zip", output, name)
        print(f"{name} 最佳验证准确率 {best['val_acc']:.2%}。可以下载：{archive}", flush=True)

    # max 遇到同分时保留先登记的普通 ResNet-18。
    winner = max(scores, key=lambda name: scores[name]["best_val_acc"])
    choice = {"criterion": "best_val_acc", "tie_break": "final_resnet18",
              "candidates": scores, "selected": winner}
    record = work / "final_selection.json"
    record.write_text(json.dumps(choice, indent=2), encoding="utf-8")
    result = json.loads((output / winner / "results.json").read_text(encoding="utf-8"))
    print(f"验证集选定 {winner}，选择记录已保存：{record}")
    print(f"所选模型测试准确率 {result['test_acc']:.2%}")


if __name__ == "__main__":
    main()
