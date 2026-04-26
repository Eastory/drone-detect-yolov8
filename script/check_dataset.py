# script/check_dataset.py
from datasets import load_dataset
import json
import os

# 适配你的项目路径：PythonProject8/script -> PythonProject8/data/raw
os.makedirs("../data/raw", exist_ok=True)


def analyze_drone_dataset():
    """加载数据集并分析其格式、结构、标注方式（补充objects字段解析）"""
    # 1. 加载数据集（huggingface datasets库）
    print("正在加载无人机检测数据集...")
    ds = load_dataset("pathikg/drone-detection-dataset")

    # 2. 查看数据集的划分（如train/val/test）
    print("\n===== 数据集划分 =====")
    for split in ds.keys():
        print(f"- 划分：{split}，样本数量：{len(ds[split])}")

    # 3. 查看单条样本的结构（核心：确定图片和标注的存储方式）
    print("\n===== 单条样本结构 =====")
    sample = ds["train"][0]  # 取第一条训练集样本
    for key in sample.keys():
        print(f"- 字段：{key}，类型：{type(sample[key])}")

    # 4. 重点分析objects字段（标注信息核心）
    print("\n===== Objects字段（标注）详细分析 =====")
    if "objects" in sample:
        objects = sample["objects"]
        # 打印objects的所有键，看标注结构
        print(f"objects字段的键：{objects.keys()}")

        # 解析标注的核心内容：类别、边界框
        if "category" in objects:
            print(f"类别列表：{objects['category']}")  # 查看类别值
        if "bbox" in objects:
            bboxes = objects["bbox"]
            print(f"边界框列表示例：{bboxes}")  # 查看bbox格式
            if len(bboxes) > 0:
                print(f"单个边界框格式：{bboxes[0]}，长度：{len(bboxes[0])}")

    # 5. 查看类别信息（无人机检测通常只有1类：drone）
    print("\n===== 类别信息 =====")
    try:
        # 尝试从objects中提取类别
        category = sample["objects"]["category"]
        print(f"实际类别值：{category}")
        # 统计唯一类别（确认是否只有drone）
        unique_categories = set()
        # 抽样100条样本确认类别（避免全量遍历耗时）
        for i in range(min(100, len(ds["train"]))):
            cat = ds["train"][i]["objects"]["category"]
            unique_categories.update(cat)
        print(f"数据集唯一类别：{unique_categories}")
    except Exception as e:
        print(f"提取类别失败：{e}")
        print("提示：无人机检测数据集通常仅包含1个类别：drone（无人机）")

    # 6. 保存原始数据集元信息（便于后续核对）
    meta_info = {
        "splits": {split: len(ds[split]) for split in ds.keys()},
        "sample_keys": list(sample.keys()),
        "objects_keys": list(sample["objects"].keys()) if "objects" in sample else [],
        "category": "drone (推测)"
    }
    with open("../data/raw/dataset_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta_info, f, indent=4)
    print("\n✅ 数据集元信息已保存至 data/raw/dataset_meta.json")


if __name__ == "__main__":
    analyze_drone_dataset()