import cv2
import numpy as np
from scipy.ndimage import label as scipy_label
from skimage.segmentation import watershed
from skimage.feature import peak_local_max

def segment_and_morphology(clean_mask):
    """
    Distance Transform ve Watershed kullanarak bitişik hücreleri ayırır.
    Her bir hücre için Convexity Defect değerini hesaplar.
    """
    # 1. Distance Transform (Mesafe Dönüşümü)
    distance = cv2.distanceTransform(clean_mask, cv2.DIST_L2, 5)
    
    # 2. Hücre merkezlerini (Local Maxima) bul - Marker oluşturma
    # min_distance parametresi hücre boyutuna göre ayarlanabilir (BCCD için ~20 idealdir)
    local_max_coords = peak_local_max(distance, min_distance=20, labels=clean_mask)
    
    mask_peaks = np.zeros_like(distance, dtype=bool)
    mask_peaks[tuple(local_max_coords.T)] = True
    markers, _ = scipy_label(mask_peaks)
    
    # 3. Watershed Segmentasyonu
    labels = watershed(-distance, markers, mask=clean_mask)
    
    cell_morphology_results = {}
    
    # 4. Her bir segment (hücre) için Morfolojik Analiz
    for label_idx in np.unique(labels):
        if label_idx == 0: # Arka planı atla
            continue
            
        # Hücreye özel binary maske oluştur
        cell_mask = np.zeros_like(labels, dtype=np.uint8)
        cell_mask[labels == label_idx] = 255
        
        # Kontur bulma
        contours, _ = cv2.findContours(cell_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if len(contours) == 0:
            continue
        
        cnt = contours[0]
        
        # Convex Hull ve Convexity Defects Hesaplama
        hull = cv2.convexHull(cnt, returnPoints=False)
        
        # Eğer kontur noktası çok azsa defekt hesaplanamaz, kontrol koyuyoruz
        if len(cnt) > 3 and len(hull) > 3:
            defects = cv2.convexityDefects(cnt, hull)
            if defects is not None:
                # Maksimum defekt derinliğini (border irregularity) buluyoruz
                max_defect_depth = np.max(defects[:, 0, 3]) / 256.0
            else:
                max_defect_depth = 0.0
        else:
            max_defect_depth = 0.0
            
        cell_morphology_results[label_idx] = {
            "contour": cnt,
            "defect_score": max_defect_depth,
            "mask": cell_mask
        }
        
    return labels, cell_morphology_results