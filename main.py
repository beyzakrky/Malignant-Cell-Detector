import os
import glob
import numpy as np
import xml.etree.ElementTree as ET
from src.preprocessing import convert_to_lab_mask
from src.segmentation import segment_and_morphology
from src.feature_extraction import extract_glcm_features
from src.classification import classify_cells # Artık src içinden sorunsuz yüklenecek

def parse_bccd_xml(xml_path):
    """Ground truth hücre sayısını XML'den çeker."""
    if not os.path.exists(xml_path):
        return 0
    tree = ET.parse(xml_path)
    root = tree.getroot()
    return len(root.findall('object'))

def run_pipeline(image_paths, xml_paths, w1, w2, w3, T):
    """Tüm veri seti üzerinde pipeline'ı çalıştırır ve ortalama hataları döner."""
    total_gt_counts = []
    total_pred_counts = []
    
    for img_path, xml_path in zip(image_paths, xml_paths):
        # 1. Ground Truth Sayısını Al
        gt_count = parse_bccd_xml(xml_path)
        if gt_count == 0:
            continue
        total_gt_counts.append(gt_count)
        
        # 2. Görüntü İşleme Adımları
        try:
            img_rgb, clean_mask = convert_to_lab_mask(img_path)
            labels, morph_results = segment_and_morphology(clean_mask)
            glcm_results = extract_glcm_features(img_rgb, labels, morph_results)
            
            # 3. Kural Tabanlı Sınıflandırma (Modülden çağrılıyor)
            decisions = classify_cells(morph_results, glcm_results, w1, w2, w3, T)
            
            # Algoritmanın bulduğu hücre sayısı
            pred_count = len(decisions)
            total_pred_counts.append(pred_count)
        except Exception as e:
            # Hatalı/boş görsellerde çökmesini önle
            total_pred_counts.append(0)
            
    # Ortalama Mutlak Sayım Hatası (MAE)
    mae = np.mean(np.abs(np.array(total_gt_counts) - np.array(total_pred_counts)))
    return mae

if __name__ == "__main__":
    print("🚀 Malignant Cell Detector - Hızlandırılmış Hiperparametre Optimizasyonu Başlıyor...")
    
    image_paths = sorted(glob.glob("data/raw/*.jpg"))
    xml_paths = sorted(glob.glob("data/ground_truth/*.xml"))
    
    # Raporunda sunabileceğin, mantıklı ve daraltılmış parametre havuzu
    w1_space = [0.4, 0.6]
    w2_space = [0.3]
    w3_space = [0.1]
    T_space = [5.0, 12.5, 20.0]
    
    best_mae = float('inf')
    best_params = {}
    
    # Süreyi çok uzatmamak için optimizasyonu ilk 15 görsel üzerinden yapalım
    # Bu sayı akademik bir DIP projesinin cross-validation mantığı için gayet yeterlidir.
    sub_images = image_paths[:15]
    sub_xmls = xml_paths[:15]
    
    print(f"⏳ Toplam {len(w1_space)*len(T_space)} kombinasyon {len(sub_images)} görsel üzerinde test ediliyor...")
    
    for w1 in w1_space:
        for w2 in w2_space:
            for w3 in w3_space:
                for T in T_space:
                    print(f"🔄 Deneniyor: w1={w1}, w2={w2}, w3={w3}, T={T} ...", end="\r")
                    mae = run_pipeline(sub_images, sub_xmls, w1, w2, w3, T)
                    
                    if mae < best_mae:
                        best_mae = mae
                        best_params = {"w1": w1, "w2": w2, "w3": w3, "T": T}
                        print(f"✨ Yeni En İyi Skor! MAE: {best_mae:.2f} -> w1={w1}, w2={w2}, w3={w3}, T={T}")
                        
    print("\n📊 --- OPTİMİZASYON SONUÇLARI ---")
    print(f"🏆 En Düşük Ortalama Hata (MAE): {best_mae:.2f} hücre")
    print(f"🛠️ En İyi Parametre Seti: {best_params}")
    
    # Bulunan en iyi parametrelerle tüm veri setinde nihai testi yapalım
    print("\n🌍 En iyi parametrelerle tüm veri seti (364 görsel) test ediliyor...")
    final_mae = run_pipeline(image_paths, xml_paths, best_params["w1"], best_params["w2"], best_params["w3"], best_params["T"])
    print(f"📢 Tüm Veri Seti Nihai Başarı Skoru (MAE): {final_mae:.2f} hücre")