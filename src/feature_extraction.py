import cv2
import numpy as np  # <-- HATAYI ÇÖZEN EKSİK SATIR BUYDU!
from skimage.feature import graycomatrix, graycoprops

def extract_glcm_features(img_rgb, labels, cell_morphology_results, distances=[1], angles=[0, np.pi/4, np.pi/2, 3*np.pi/4]):
    """
    Her bir hücre maskesinin içindeki gri seviye doku özelliklerini (GLCM) hesaplar.
    """
    # Analiz için resmi gri seviyeye çevir
    img_gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    
    glcm_results = {}
    
    for label_idx, morph_data in cell_morphology_results.items():
        cell_mask = morph_data["mask"]
        
        # Sadece hücrenin olduğu bölgeyi kırp (Bounding Box)
        x, y, w, h = cv2.boundingRect(morph_data["contour"])
        roi_gray = img_gray[y:y+h, x:x+w]
        roi_mask = cell_mask[y:y+h, x:x+w]
        
        # Maske dışındaki alanları temizle (Doku analizini bozmamak için)
        roi_segmented = np.where(roi_mask == 255, roi_gray, 0)
        
        # GLCM Matrisini oluştur (Kuantizasyon seviyesi standart olarak 256)
        glcm = graycomatrix(roi_segmented, distances=distances, angles=angles, levels=256, symmetric=True, normed=True)
        
        # Özellikleri hesapla ve açılar arasında ortalamasını al
        contrast = np.mean(graycoprops(glcm, 'contrast'))
        energy = np.mean(graycoprops(glcm, 'energy'))
        homogeneity = np.mean(graycoprops(glcm, 'homogeneity'))
        
        glcm_results[label_idx] = {
            "contrast": contrast,
            "energy": energy,
            "homogeneity": homogeneity
        }
        
    return glcm_results