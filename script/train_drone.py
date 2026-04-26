# script/train_drone.py
import os
import cv2
import yaml
from ultralytics import YOLO
from ultralytics.utils.plotting import save_one_box
import matplotlib.pyplot as plt

# 解决matplotlib中文显示问题
plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False

# 配置路径（适配你的项目结构）
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.path.join(ROOT_DIR, "../config/drone.yaml")
# 模型保存路径（训练结果会存在这里）
RUNS_DIR = os.path.join(ROOT_DIR, "../runs/detect")
os.makedirs(RUNS_DIR, exist_ok=True)


def load_yolo_model(model_type="yolov8s.pt"):
    """
    加载YOLOv8预训练模型
    model_type: 模型规格（yolov8n.pt最小最快，yolov8x.pt最大最准）
                可选：yolov8n/yolov8s/yolov8m/yolov8l/yolov8x
    """
    print(f"📦 加载YOLOv8模型：{model_type}")
    model = YOLO(model_type)
    return model


def train_model(model):
    """
    训练无人机检测模型
    """
    print("\n🚀 开始训练无人机检测模型...")
    # 读取数据集配置文件（确认路径正确）
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    # 训练参数（新手友好版，关键参数已标注）
    results = model.train(
        data=CONFIG_PATH,  # 数据集配置文件路径
        epochs=50,  # 训练轮数（新手先跑10轮测试，再调100）
        batch=16,  # 批次大小（根据显卡显存调整：8/16/32）
        imgsz=640,  # 输入图片尺寸
        device=0,  # 使用GPU（0=第一张GPU，-1=CPU）
        lr0=0.01,  # 初始学习率
        weight_decay=0.0005,  # 权重衰减（防止过拟合）
        patience=50,  # 早停耐心值（50轮没提升就停止）
        save=True,  # 保存最佳模型
        project=RUNS_DIR,  # 训练结果保存目录
        name="drone_train",  # 训练任务名称
        exist_ok=True,  # 覆盖已有结果
        val=True,  # 训练时同步验证

        # ========== 续训 核心参数 ==========
        # resume = True,  # 开启续训（读取last.pt的训练进度）
        workers = 0,  # 保留内存优化
        single_cls = True,
        amp = True,

        # ========== 优化数据扩充策略 ==========
        mosaic=0.5,  # 部分开启马赛克（0.5概率），增强小目标检测
        hsv_h=0.02,  # 适度增加色调扰动（适应不同光线）
        hsv_s=0.8,   # 饱和度扰动（增强色彩鲁棒性）
        hsv_v=0.5,   # 亮度扰动（适应强光/阴影场景）
        degrees=15.0,# 旋转角度提升至15°（无人机常倾斜）
        translate=0.15,# 平移幅度增加（模拟不同拍摄距离）
        scale=0.6,   # 缩放范围扩大（适配大小无人机）
        shear=10.0,  # 新增剪切变换（增强姿态鲁棒性）
        flipud=0.3,  # 上下翻转概率提升（适应倒飞场景）
        fliplr=0.5,  # 左右翻转保持（平衡数据分布）
        mixup=0.2,   # 混合样本概率提升（增强泛化）
        copy_paste=0.1,  # 新增复制粘贴（增加小目标密度）

    )
    print("\n✅ 训练完成！训练结果保存在：", os.path.join(RUNS_DIR, "drone_train"))
    return results


def validate_model(model):
    """
    验证模型效果（计算mAP、精度、召回率）
    """
    print("\n📊 开始验证模型性能...")
    metrics = model.val(
        data=CONFIG_PATH,
        imgsz=640,
        batch=16,
        device=0
    )

    # ========== 核心新增：计算F1指标 ==========
    precision = metrics.box.mp  # 整体精度（P）
    recall = metrics.box.mr  # 整体召回率（R）
    # 计算F1，避免除零错误（如果P+R=0，F1=0）
    if precision + recall == 0:
        f1_score = 0.0
    else:
        f1_score = 2 * (precision * recall) / (precision + recall)

    # ========== 打印指标（包含F1） ==========
    print(f"\n核心验证指标：")
    print(f"- 精度(Precision): {precision:.4f} (预测为无人机的框中，真实是无人机的比例)")
    print(f"- 召回率(Recall): {recall:.4f} (真实无人机中，被检测到的比例)")
    print(f"- F1分数: {f1_score:.4f} ")
    print(f"- mAP@0.5: {metrics.box.map50:.4f} (IoU=0.5时的平均精度)")
    print(f"- mAP@0.5:0.95: {metrics.box.map:.4f} (IoU=0.5~0.95的平均精度)")

    # 返回指标（方便后续分析）
    metrics.f1 = f1_score
    return metrics

def test_single_image(model, img_path="../data/processed/images/test/test_100.jpg"):
    """
    测试单张图片（可视化检测效果）
    img_path: 测试图片路径（替换为你实际的测试图片）
    """
    if not os.path.exists(img_path):
        # 如果默认图片不存在，取测试集第一张图片
        test_img_dir = os.path.join(ROOT_DIR, "../data/processed/images/test")
        img_path = os.path.join(test_img_dir, os.listdir(test_img_dir)[0])
        print(f"⚠️ 默认测试图片不存在，使用测试集第一张：{img_path}")

    print(f"\n🔍 测试单张图片：{img_path}")
    # 执行检测
    results = model.predict(
        source=img_path,
        imgsz=640,
        conf=0.5,  # 置信度阈值（只显示>0.5的检测框）
        iou=0.45,  # NMS IoU阈值
        save=True,  # 保存检测结果图片
        project=RUNS_DIR,
        name="drone_test",
        exist_ok=True
    )

    # 可视化检测结果
    result = results[0]
    img = cv2.imread(result.save_dir + "/" + os.path.basename(img_path))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    plt.figure(figsize=(12, 8))
    plt.imshow(img)
    plt.title("无人机检测结果", fontsize=16)
    plt.axis("off")
    plt.show()

    print(f"\n✅ 单张图片检测完成！结果保存在：{result.save_dir}")
    return results


if __name__ == "__main__":
    # 1. 加载预训练模型（新手推荐先用yolov8s，显存小用yolov8n）
    # model = load_yolo_model(model_type="yolov8s.pt")

    # 继续训练
    # model = YOLO(os.path.join(RUNS_DIR, "drone_train/weights/last.pt"))

    # 2. 训练模型（第一次运行取消注释，训练完成后注释掉避免重复训练）
    # train_results = train_model(model)

    # 3. 加载训练好的最佳模型（训练完成后用这行替换上面的加载预训练模型）
    model = YOLO(os.path.join(RUNS_DIR, "drone_train/weights/best.pt"))

    # 4. 验证模型
    val_metrics = validate_model(model)

    # 5. 测试单张图片
    # test_results = test_single_image(model)