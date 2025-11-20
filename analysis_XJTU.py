import os
import numpy as np
import matplotlib.pyplot as plt

# ===============================
# 全局配置
# ===============================
RESULT_ROOT = "results"   # 你的结果根目录
DATASET = "XJTU"          # 'XJTU' or 'MIT'



# 三种输入类型
INPUT_TYPES = ["charge", "partial_charge", "handcraft_features"]

# 训练过的模型
MODELS = ["CNN", "LSTM", "GRU", "MLP", "Attention"]

# 先分析 batch6，之后可以改成 [1,2,3,4,5,6,...]
BATCHES = [4]

# XJTU 数据集：test_battery_id 范围 1-8
TEST_BATTERY_IDS = list(range(1, 8 + 1))

# 每个 (model, batch, battery, input_type) 训练的重复实验次数
N_EXPERIMENTS = 5

# 如果你知道 test_errors 中每个指标的含义，可以在这里写出来
# 顺序要和 eval_metrix 返回的顺序一致
METRIC_NAMES = ["MAE", "MAPE", "MSE", "RMSE", "R2"]  

# ===============================
# 辅助函数
# ===============================

def get_npz_path_xjtu(input_type, model, batch, test_id, exp_id):
    """
    根据 main.py 中 save_folder 的写法，构造结果文件路径：
    results/{DATASET}-{input_type}/{model}/batch{batch}-testbattery{test_id}/experiment{exp_id}/{model}_{input_type}_results.npz
    """
    # folder = os.path.join(
    #     RESULT_ROOT,
    #     f"{DATASET}-{input_type}",
    #     model,
    #     f"batch{batch}-testbattery{test_id}",
    #     f"experiment{exp_id}"
    # )
    # prefix = f"{model}_{input_type}"
    # npz_path = os.path.join(folder, f"{prefix}_results.npz")
    # return npz_path

    """
    新结构：
    results/{DATASET}-{input_type}/{model}/batch{batch}/batch{batch}-testbattery{test_id}/experiment{exp_id}/{model}_{input_type}_results.npz
    """
    folder = os.path.join(
        RESULT_ROOT,
        f"{DATASET}-{input_type}",
        model,
        f"batch{batch}",
        f"batch{batch}-testbattery{test_id}",
        f"experiment{exp_id}"
    )
    prefix = f"{model}_{input_type}"
    npz_path = os.path.join(folder, f"{prefix}_results.npz")
    return npz_path


def load_metric_from_npz(npz_path, metric_idx=0):
    """
    从一个 *_results.npz 文件中读取 test_errors[metric_idx]
    没有文件或读取异常时返回 None
    """
    if not os.path.exists(npz_path):
        return None
    try:
        data = np.load(npz_path, allow_pickle=True)
        errors = data["test_errors"]
        return float(errors[metric_idx])
    except Exception as e:
        print(f"[WARN] Failed to load {npz_path}: {e}")
        return None


def collect_stats_one_batch(input_type, batch, metric_idx=0):
    """
    统计：在固定 batch & input_type 下，各个模型的性能（单个指标）
    返回：
        summary = {
            'CNN': {'values': [...], 'mean': x, 'std': y, 'n': z},
            ...
        }
    """
    summary = {}

    for model in MODELS:
        values = []
        for test_id in TEST_BATTERY_IDS:
            for exp_id in range(1, N_EXPERIMENTS + 1):
                npz_path = get_npz_path_xjtu(input_type, model, batch, test_id, exp_id)
                metric_value = load_metric_from_npz(npz_path, metric_idx=metric_idx)
                if metric_value is not None:
                    values.append(metric_value)

        if len(values) > 0:
            values = np.array(values)
            summary[model] = {
                "values": values,
                "mean": values.mean(),
                "std": values.std(),
                "n": len(values)
            }
        else:
            print(f"[INFO] No valid results for {model}, {input_type}, batch{batch}")

    return summary


def plot_models_bar(summary, input_type, batch, metric_name="Metric"):
    """
    固定 input_type & batch，对不同模型画柱状图（平均值 + std 误差棒）
    """
    if not summary:
        print(f"[INFO] No data to plot for {input_type}, batch{batch}")
        return

    models = list(summary.keys())
    means = [summary[m]["mean"] for m in models]
    stds = [summary[m]["std"] for m in models]

    x = np.arange(len(models))

    plt.figure(figsize=(8, 5))
    plt.bar(x, means, yerr=stds, capsize=5)
    plt.xticks(x, models)
    plt.ylabel(metric_name)
    plt.title(f"{DATASET} - {input_type} - batch{batch} - {metric_name}")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    # save_dir = os.path.join(
    #     RESULT_ROOT,
    #     "analysis",
    #     f"{DATASET}-{input_type}"
    # )

    # 修改保存路径：保存在analysis文件夹下的对应数据类型的batch文件夹下
    save_dir = os.path.join(
        RESULT_ROOT,
        "analysis",
        f"{DATASET}-{input_type}",
        f"batch{batch}"
    )


    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, f"batch{batch}_{metric_name}_models_bar.png")
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    print(f"[FIG] Saved: {save_path}")
    plt.close()


def compare_input_types_one_batch(batch, metric_idx=0):
    """
    在同一个 batch 下，比较不同输入类型 (charge, partial_charge, handcraft_features)
    画法：对每个模型，在 x 轴上有一个位置，位置上画多根柱子（不同 input_type）
    """
    metric_name = METRIC_NAMES[metric_idx] if metric_idx < len(METRIC_NAMES) else f"metric{metric_idx}"

    # 收集每个 input_type 对应的 summary
    summaries = {}
    for input_type in INPUT_TYPES:
        summaries[input_type] = collect_stats_one_batch(input_type, batch, metric_idx=metric_idx)

    models = MODELS
    x = np.arange(len(models))

    n_types = len(INPUT_TYPES)
    width = 0.8 / n_types  # 一组柱子的总宽度控制在 0.8 以内

    plt.figure(figsize=(10, 5))

    for i, input_type in enumerate(INPUT_TYPES):
        summary = summaries[input_type]
        # 为了保证对齐，遇到缺失的模型用 np.nan 填
        means = [summary.get(m, {}).get("mean", np.nan) for m in models]
        # x 位置：中心为 x，左右平移
        offset = (i - (n_types - 1) / 2) * width
        plt.bar(x + offset, means, width, label=input_type)

    plt.xticks(x, models)
    plt.ylabel(metric_name)
    plt.title(f"{DATASET} - batch{batch} - {metric_name} (different input types)")
    plt.legend(title="input_type")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    # save_dir = os.path.join(RESULT_ROOT, "analysis", f"{DATASET}-input_types_compare")
    # os.makedirs(save_dir, exist_ok=True)
    # save_path = os.path.join(save_dir, f"batch{batch}_{metric_name}_input_types.png")
    # plt.savefig(save_path, dpi=300, bbox_inches="tight")
    # print(f"[FIG] Saved: {save_path}")
    # plt.close()


    # # 修改保存路径：保存在analysis文件夹下的数据类型比较文件夹下
    # save_dir = os.path.join(RESULT_ROOT, "analysis", f"{DATASET}-input_types_compare")
    # os.makedirs(save_dir, exist_ok=True)
    # save_path = os.path.join(save_dir, f"batch{batch}_{metric_name}_input_types.png")
    # plt.savefig(save_path, dpi=300, bbox_inches="tight")
    # print(f"[FIG] Saved: {save_path}")
    # plt.close()


        # 修改保存路径：在input_types_compare下创建batch子文件夹
    save_dir = os.path.join(
        RESULT_ROOT, 
        "analysis", 
        f"{DATASET}-input_types_compare",
        f"batch{batch}"
    )
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, f"batch{batch}_{metric_name}_input_types.png")
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    print(f"[FIG] Saved: {save_path}")
    plt.close()

# ===============================
# 主流程
# ===============================

def main():
    # 选择用 test_errors 的第几个指标来做对比
    metric_idx = 4  # 0: MAE 1: MAPE, 2: MSE, 3: RMSE, 4: R2
    metric_name = METRIC_NAMES[metric_idx] if metric_idx < len(METRIC_NAMES) else f"metric{metric_idx}"

    for batch in BATCHES:
        # 1）先在每个 input_type 内部比较不同模型
        for input_type in INPUT_TYPES:
            summary = collect_stats_one_batch(input_type, batch, metric_idx=metric_idx)
            print(f"\n=== {DATASET} | {input_type} | batch{batch} | {metric_name} ===")
            if not summary:
                print("  (no valid results)")
            else:
                for m, info in summary.items():
                    print(f"{m:15s}  n={info['n']:3d}  mean={info['mean']:.4f}  std={info['std']:.4f}")
            plot_models_bar(summary, input_type, batch, metric_name)

        # 2）同一 batch 下，不同 input_type 之间的整体对比
        compare_input_types_one_batch(batch, metric_idx=metric_idx)


if __name__ == "__main__":
    main()