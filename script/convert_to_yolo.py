# script/convert_to_yolo.py
import os
import json
import random
from datasets import load_dataset
from PIL import Image
import shutil

# 配置参数
DATASET_NAME = "pathikg/drone-detection-dataset"
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))  # script目录
RAW_DATA_DIR = os.path.join(ROOT_DIR, "../data/raw")
PROCESSED_DATA_DIR = os.path.join(ROOT_DIR, "../data/processed")
VAL_SPLIT_RATIO = 0.1  # 从train拆分10%作为val
CLASS_MAPPING = {"drone": 0}  # 无人机对应类别ID 0（根据实际分析结果调整）


# 创建目标目录结构
def create_dir_structure():
    """创建YOLOv8所需的图片/标签目录"""
    dirs = [
        os.path.join(PROCESSED_DATA_DIR, "images/train"),
        os.path.join(PROCESSED_DATA_DIR, "images/val"),
        os.path.join(PROCESSED_DATA_DIR, "images/test"),
        os.path.join(PROCESSED_DATA_DIR, "labels/train"),
        os.path.join(PROCESSED_DATA_DIR, "labels/val"),
        os.path.join(PROCESSED_DATA_DIR, "labels/test"),
    ]
    for dir_path in dirs:
        os.makedirs(dir_path, exist_ok=True)
    print("✅ 目录结构创建完成")


# 转换边界框：VOC(xmin,ymin,xmax,ymax) -> YOLO(xc,yc,w,h)（归一化）
def convert_bbox(size, bbox):
    """
    size: (width, height) 图片尺寸
    bbox: [xmin, ymin, xmax, ymax] 像素值
    return: [x_center, y_center, width, height] 归一化值
    """
    dw = 1.0 / size[0]
    dh = 1.0 / size[1]
    x = (bbox[0] + bbox[2]) / 2.0  # x_center
    y = (bbox[1] + bbox[3]) / 2.0  # y_center
    w = bbox[2] - bbox[0]  # width
    h = bbox[3] - bbox[1]  # height
    x = x * dw
    y = y * dh
    w = w * dw
    h = h * dh
    return (x, y, w, h)


# 处理单条样本
def process_sample(sample, split, image_id):
    """
    处理单条样本：保存图片 + 生成YOLO格式标签
    sample: 数据集单条样本
    split: 目标划分（train/val/test）
    image_id: 图片唯一ID（避免重名）
    """
    # 1. 保存图片
    img = sample["image"]
    img_path = os.path.join(PROCESSED_DATA_DIR, f"images/{split}/{image_id}.jpg")
    img.save(img_path, "JPEG")

    # 2. 生成标签文件
    label_path = os.path.join(PROCESSED_DATA_DIR, f"labels/{split}/{image_id}.txt")
    img_size = (sample["width"], sample["height"])
    bboxes = sample["objects"]["bbox"]
    categories = sample["objects"]["category"]

    with open(label_path, "w") as f:
        for bbox, cat in zip(bboxes, categories):
            # 转换bbox格式
            yolo_bbox = convert_bbox(img_size, bbox)
            # 获取类别ID（兼容字符串/数字类别）
            cat_id = CLASS_MAPPING.get(cat, 0) if isinstance(cat, str) else cat
            # 写入标签：类别ID xc yc w h
            f.write(f"{cat_id} {yolo_bbox[0]:.6f} {yolo_bbox[1]:.6f} {yolo_bbox[2]:.6f} {yolo_bbox[3]:.6f}\n")


# 主转换逻辑
def convert_dataset():
    # 1. 创建目录
    create_dir_structure()

    # 2. 加载数据集
    print("📥 加载原始数据集...")
    ds = load_dataset(DATASET_NAME)

    # 3. 处理train集（拆分train/val）
    print("🔄 处理训练集（拆分train/val）...")
    train_samples = ds["train"]
    random.seed(42)  # 固定随机种子，保证拆分可复现
    val_indices = random.sample(range(len(train_samples)), int(len(train_samples) * VAL_SPLIT_RATIO))
    train_indices = [i for i in range(len(train_samples)) if i not in val_indices]

    # 处理train子集
    for idx, sample_idx in enumerate(train_indices):
        sample = train_samples[sample_idx]
        process_sample(sample, "train", f"train_{sample['image_id']}")
        if idx % 1000 == 0:
            print(f"已处理train样本：{idx}/{len(train_indices)}")

    # 处理val子集
    for idx, sample_idx in enumerate(val_indices):
        sample = train_samples[sample_idx]
        process_sample(sample, "val", f"val_{sample['image_id']}")
        if idx % 100 == 0:
            print(f"已处理val样本：{idx}/{len(val_indices)}")

    # 4. 处理test集
    print("🔄 处理测试集...")
    test_samples = ds["test"]
    for idx, sample in enumerate(test_samples):
        process_sample(sample, "test", f"test_{sample['image_id']}")
        if idx % 100 == 0:
            print(f"已处理test样本：{idx}/{len(test_samples)}")

    # 5. 生成数据集配置文件
    create_yolo_config()

    print("\n🎉 数据集转换完成！")
    print(f"📁 转换后数据路径：{PROCESSED_DATA_DIR}")


# 生成YOLOv8配置文件
def create_yolo_config():
    config_path = os.path.join(ROOT_DIR, "../config/drone.yaml")
    os.makedirs(os.path.dirname(config_path), exist_ok=True)

    # 配置文件内容：指定数据集路径、类别数、类别名
    config_content = f"""# 无人机检测数据集YOLOv8配置文件
path: {PROCESSED_DATA_DIR}  # 数据集根目录（绝对路径/相对路径均可）
train: images/train  # 训练集图片路径
val: images/val      # 验证集图片路径
test: images/test    # 测试集图片路径

# 类别
nc: 1  # 类别数（无人机仅1类）
names: ['drone']  # 类别名称
"""
    with open(config_path, "w", encoding="utf-8") as f:
        f.write(config_content)
    print(f"✅ YOLO配置文件已生成：{config_path}")


if __name__ == "__main__":
    convert_dataset()