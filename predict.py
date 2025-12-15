from detectron2.engine import DefaultPredictor
from detectron2.config import get_cfg
from detectron2.utils.visualizer import Visualizer
from detectron2.data import MetadataCatalog, DatasetCatalog
from detectron2.data.datasets import register_coco_instances
import cv2
import os

# **确保测试数据集已注册**
dataset_name = "damage_coco_val0305"
json_file = "coco_0305bc/annotations/instances_val2017.json"
image_dir = "coco_0305bc/val2017"

# **检查 JSON 文件是否存在**
if not os.path.exists(json_file):
    raise FileNotFoundError(f"标注文件 {json_file} 不存在，请检查路径！")

if not os.path.exists(image_dir):
    raise FileNotFoundError(f"图片文件夹 {image_dir} 不存在，请检查路径！")

# **注册测试数据集**
register_coco_instances(dataset_name, {}, json_file, image_dir)
print(f"✅ 数据集 '{dataset_name}' 注册成功！")

# **初始化 cfg**
cfg = get_cfg()

# **加载 Mask R-CNN 训练时的相同配置**
from detectron2 import model_zoo
cfg.merge_from_file(model_zoo.get_config_file("COCO-InstanceSegmentation/mask_rcnn_R_101_FPN_3x.yaml"))

cfg.MODEL.ROI_HEADS.NUM_CLASSES = 3  # 你的数据集类别数

# **设置测试数据集**
cfg.DATASETS.TEST = (dataset_name, )  # 确保测试集已注册

# **确保 output 目录正确**
cfg.OUTPUT_DIR = "output_train_0307_2"  # 训练时的模型保存目录
cfg.MODEL.WEIGHTS = os.path.join(cfg.OUTPUT_DIR, "model_final.pth")  # 确保路径正确

# **设置测试阈值**
cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.5  # 设定检测置信度阈值

# **检查模型文件是否存在**
if not os.path.exists(cfg.MODEL.WEIGHTS):
    raise FileNotFoundError(f"模型文件 {cfg.MODEL.WEIGHTS} 不存在，请检查路径！")

print(f"模型类别数: {cfg.MODEL.ROI_HEADS.NUM_CLASSES}")


# **创建预测器**
predictor = DefaultPredictor(cfg)
print("✅ 模型加载成功！")

# **获取测试数据集**
dataset_dicts = DatasetCatalog.get(dataset_name)  # 确保测试集已注册
coco_test_metadata = MetadataCatalog.get(dataset_name)

# **创建可视化输出目录**
output_dir = "./prediction_0420"
os.makedirs(output_dir, exist_ok=True)

# **遍历测试集并进行预测**
for d in dataset_dicts:
    img = cv2.imread(d["file_name"])
    if img is None:
        print(f"Error: Failed to load image at {d['file_name']}")
        continue

    # **进行推理**
    outputs = predictor(img)

    # **可视化预测结果**
    visualizer = Visualizer(img[:, :, ::-1], metadata=coco_test_metadata, scale=0.5)
    vis = visualizer.draw_instance_predictions(outputs["instances"].to("cpu"))

    # **保存可视化结果**
    output_path = os.path.join(output_dir, f"predicted_{d['image_id']}.jpg")
    cv2.imwrite(output_path, vis.get_image()[:, :, ::-1])
    print(f"✅ 预测结果已保存至 {output_path}")
