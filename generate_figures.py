import matplotlib.pyplot as plt
from skimage.color import label2rgb
from src.preprocessing import convert_to_lab_mask
from src.segmentation import segment_and_morphology
from src.feature_extraction import extract_glcm_features
from src.classification import classify_cells

img_path = "data/raw/BloodImage_00001.jpg"  # dolu/yoğun bir örnek seç
img_rgb, clean_mask = convert_to_lab_mask(img_path)
labels, morph_results = segment_and_morphology(clean_mask)
glcm_results = extract_glcm_features(img_rgb, labels, morph_results)
decisions = classify_cells(morph_results, glcm_results, 0.4, 0.3, 0.1, 5.0)

fig, axes = plt.subplots(1, 4, figsize=(16, 4))
axes[0].imshow(img_rgb); axes[0].set_title("(a) Original")
axes[1].imshow(clean_mask, cmap="gray"); axes[1].set_title("(b) Lab* a* mask")
axes[2].imshow(label2rgb(labels, bg_label=0)); axes[2].set_title("(c) Watershed labels")
# (d) için decisions sözlüğünü kullanarak her hücreyi kırmızı/yeşil konturla çiz
for ax in axes: ax.axis("off")
plt.tight_layout()
plt.savefig("pipeline_stages.png", dpi=300, bbox_inches="tight")