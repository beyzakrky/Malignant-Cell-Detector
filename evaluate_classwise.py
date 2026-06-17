import xml.etree.ElementTree as ET
from skimage.measure import regionprops
import glob
from src.preprocessing import convert_to_lab_mask
from src.segmentation import segment_and_morphology


def parse_bccd_xml_detailed(xml_path):
    tree = ET.parse(xml_path)
    root = tree.getroot()
    objects = []
    for obj in root.findall('object'):
        name = obj.find('name').text  # 'RBC', 'WBC', 'Platelets'
        bnd = obj.find('bndbox')
        box = (int(bnd.find('xmin').text), int(bnd.find('ymin').text),
               int(bnd.find('xmax').text), int(bnd.find('ymax').text))
        objects.append({'class': name, 'box': box})
    return objects

def get_predicted_boxes(labels):
    boxes = []
    for region in regionprops(labels):
        minr, minc, maxr, maxc = region.bbox
        boxes.append((minc, minr, maxc, maxr))  # xmin, ymin, xmax, ymax
    return boxes

def iou(a, b):
    xA, yA = max(a[0], b[0]), max(a[1], b[1])
    xB, yB = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, xB - xA) * max(0, yB - yA)
    areaA = (a[2]-a[0]) * (a[3]-a[1])
    areaB = (b[2]-b[0]) * (b[3]-b[1])
    return inter / (areaA + areaB - inter + 1e-6)

IOU_THRESH = 0.3
image_paths = sorted(glob.glob("data/raw/*.jpg"))
xml_paths = sorted(glob.glob("data/ground_truth/*.xml"))

class_totals, class_matched, class_iou_sum = {}, {}, {}
total_pred, total_pred_matched = 0, 0

for img_path, xml_path in zip(image_paths, xml_paths):
    gt_objects = parse_bccd_xml_detailed(xml_path)
    try:
        img_rgb, clean_mask = convert_to_lab_mask(img_path)
        labels, _ = segment_and_morphology(clean_mask)
    except Exception:
        continue

    pred_boxes = get_predicted_boxes(labels)
    total_pred += len(pred_boxes)

    used_gt = set()
    for pb in pred_boxes:
        best_iou, best_idx = 0, -1
        for i, gt in enumerate(gt_objects):
            if i in used_gt:
                continue
            v = iou(pb, gt['box'])
            if v > best_iou:
                best_iou, best_idx = v, i
        if best_iou >= IOU_THRESH:
            used_gt.add(best_idx)
            total_pred_matched += 1
            cls = gt_objects[best_idx]['class']
            class_matched[cls] = class_matched.get(cls, 0) + 1
            class_iou_sum[cls] = class_iou_sum.get(cls, 0) + best_iou

    for gt in gt_objects:
        class_totals[gt['class']] = class_totals.get(gt['class'], 0) + 1

global_precision = total_pred_matched / total_pred
print(f"Global precision: {global_precision:.3f}")
for cls in class_totals:
    recall = class_matched.get(cls, 0) / class_totals[cls]
    mean_iou = class_iou_sum.get(cls, 0) / max(class_matched.get(cls, 1), 1)
    print(f"{cls}: recall={recall:.3f}, mean IoU={mean_iou:.3f}")