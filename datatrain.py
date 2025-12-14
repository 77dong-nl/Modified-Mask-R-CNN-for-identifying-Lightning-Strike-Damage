from detectron2.data import MetadataCatalog, DatasetCatalog
import random
import cv2
from detectron2.utils.visualizer import Visualizer
from detectron2.data.datasets import register_coco_instances
import os
from detectron2.engine import DefaultTrainer
from detectron2.config import get_cfg
from detectron2 import model_zoo
import cbam_fpn_backbone  # noqa: F401



register_coco_instances('damage_coco_train0305', {}, 
                        'coco_0305bc/annotations/instances_train2017.json', 
                        'coco_0305bc/train2017')
register_coco_instances('damage_coco_val0305', {}, 
                        'coco_0305bc/annotations/instances_val2017.json', 
                        'coco_0305bc/val2017')

coco_val_metadata = MetadataCatalog.get("damage_coco_val0305")
dataset_dicts = DatasetCatalog.get("damage_coco_val0305")

print(coco_val_metadata)
for d in dataset_dicts:
    print(d["file_name"])


output_dir = "./visualized_images"
os.makedirs(output_dir, exist_ok=True)  


for d in random.sample(dataset_dicts, 1):
    img = cv2.imread(d["file_name"])
    if img is None: 
        print(f"Error: Failed to load image at {d['file_name']}")
        continue

    visualizer = Visualizer(img[:, :, ::-1], metadata=coco_val_metadata, scale=0.5)
    vis = visualizer.draw_dataset_dict(d)


    output_path = os.path.join(output_dir, f"visualized_{d['image_id']}.jpg")
    cv2.imwrite(output_path, vis.get_image()[:, :, ::-1])  
    #print(f"Saved visualized image to {output_path}")

dataset_names = DatasetCatalog.list()

#print("Registered datasets:")
#for name in dataset_names:
  #  print(name)
    

# 配置 Mask R-CNN
cfg = get_cfg()
#cfg.merge_from_file(model_zoo.get_config_file("COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml"))
cfg.merge_from_file(model_zoo.get_config_file("COCO-InstanceSegmentation/mask_rcnn_R_101_FPN_3x.yaml"))  # 加载 Mask R-CNN 配置
cfg.DATASETS.TRAIN = ("damage_coco_train0305",) 
cfg.DATASETS.TEST = ("damage_coco_val0305",)    
cfg.OUTPUT_DIR = "./output_train_0312_101" 


cfg.DATALOADER.NUM_WORKERS = 2


#cfg.MODEL.WEIGHTS = model_zoo.get_checkpoint_url("COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml")
cfg.MODEL.WEIGHTS = model_zoo.get_checkpoint_url("COCO-InstanceSegmentation/mask_rcnn_R_101_FPN_3x.yaml")

cfg.MODEL.BACKBONE.NAME = "build_resnet_fpn_backbone"
cfg.MODEL.RESNETS.DEPTH = 101
cfg.MODEL.RESNETS.NUM_GROUPS = 32
cfg.MODEL.RESNETS.WIDTH_PER_GROUP = 4 
cfg.MODEL.RESNETS.STRIDE_IN_1X1 = False
cfg.MODEL.RESNETS.RES5_DILATION = 1  

cfg.SOLVER.IMS_PER_BATCH = 4
cfg.SOLVER.BASE_LR = 0.0002 
cfg.SOLVER.MAX_ITER = 6000    
cfg.TEST.EVAL_PERIOD = 100    


cfg.SOLVER.LR_SCHEDULER_NAME = "WarmupMultiStepLR"
cfg.SOLVER.STEPS = (2000, 3000)
cfg.SOLVER.GAMMA = 0.1
cfg.SOLVER.WARMUP_FACTOR = 0.001
cfg.SOLVER.WARMUP_ITERS = 1000
cfg.SOLVER.WARMUP_METHOD = "linear"


cfg.MODEL.ROI_HEADS.BATCH_SIZE_PER_IMAGE = 128
cfg.MODEL.ROI_HEADS.NUM_CLASSES = 3

cfg.MODEL.RPN.ANCHOR_SIZES = [[16], [32], [64], [128], [256]] 
cfg.MODEL.RPN.ASPECT_RATIOS = [[0.5, 1.0, 2.0]]


os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)
cfg = get_cfg()
cfg.merge_from_file(model_zoo.get_config_file("COCO-InstanceSegmentation/mask_rcnn_R_101_FPN_3x.yaml"))

cfg.DATASETS.TRAIN = ("damage_coco_train0305",)
cfg.DATASETS.TEST  = ("damage_coco_val0305",)
cfg.OUTPUT_DIR = "./output_train_cbam_p2p5"

cfg.DATALOADER.NUM_WORKERS = 2


cfg.MODEL.WEIGHTS = model_zoo.get_checkpoint_url("COCO-InstanceSegmentation/mask_rcnn_R_101_FPN_3x.yaml")

cfg.MODEL.BACKBONE.NAME = "build_resnet_fpn_cbam_backbone"
cfg.MODEL.RESNETS.DEPTH = 101
cfg.MODEL.RESNETS.NUM_GROUPS = 32
cfg.MODEL.RESNETS.WIDTH_PER_GROUP = 4
cfg.MODEL.RESNETS.STRIDE_IN_1X1 = False
cfg.MODEL.RESNETS.RES5_DILATION = 1


cfg.MODEL.FPN.IN_FEATURES = ["res2", "res3", "res4", "res5"]
cfg.MODEL.FPN.OUT_CHANNELS = 256
cfg.MODEL.FPN.NORM = ""       
cfg.MODEL.FPN.FUSE_TYPE = "sum"

cfg.MODEL.RPN.IN_FEATURES = ["p2", "p3", "p4", "p5"]
cfg.MODEL.ROI_HEADS.IN_FEATURES = ["p2", "p3", "p4", "p5"]


cfg.MODEL.RPN.ANCHOR_SIZES = [[16], [32], [64], [128]]
cfg.MODEL.RPN.ASPECT_RATIOS = [[0.5, 1.0, 2.0]]


cfg.SOLVER.IMS_PER_BATCH = 4
cfg.SOLVER.BASE_LR = 0.0002
cfg.SOLVER.MAX_ITER = 6000
cfg.TEST.EVAL_PERIOD = 100

cfg.SOLVER.LR_SCHEDULER_NAME = "WarmupMultiStepLR"
cfg.SOLVER.STEPS = (2000, 3000)
cfg.SOLVER.GAMMA = 0.1
cfg.SOLVER.WARMUP_FACTOR = 0.001
cfg.SOLVER.WARMUP_ITERS = 1000
cfg.SOLVER.WARMUP_METHOD = "linear"

cfg.MODEL.ROI_HEADS.BATCH_SIZE_PER_IMAGE = 128
cfg.MODEL.ROI_HEADS.NUM_CLASSES = 3

os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)

trainer = DefaultTrainer(cfg)
trainer.resume_or_load(resume=False)

trainer.train()
