import json

with open("cocopart/annotations/instances_train2017.json", "r") as f:
    coco_data = json.load(f)

# 检查没有 `annotations` 的图片
empty_annotations = [img["file_name"] for img in coco_data["images"] if img["id"] not in [anno["image_id"] for anno in coco_data["annotations"]]]

print(f"🛑 发现 {len(empty_annotations)} 张图片没有 `annotations`！")
print(empty_annotations)
