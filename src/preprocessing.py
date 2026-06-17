import cv2
import numpy as np

def convert_to_lab_mask(image_path):
    """
    RGB görseli Lab* uzayına çevirir ve renk kanalları üzerinden
    illumination-invariant (aydınlatmadan bağımsız) bir binary maske üretir.
    """
    # 1. Görseli oku ve RGB -> Lab dönüşümü yap
    img = cv2.imread(image_path)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_lab = cv2.cvtColor(img, cv2.COLOR_BGR2Lab)
    
    # 2. L*, a*, b* kanallarını ayır
    l_channel, a_channel, b_channel = cv2.split(img_lab)
    
    # BCCD veri setindeki boyalı hücreleri (WBC/RBC) yakalamak için 
    # a* (yeşil-kırmızı) ve b* (mavi-sarı) kanallarına Otsu Threshold uyguluyoruz
    _, mask_a = cv2.threshold(a_channel, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # Gürültüleri temizlemek için hafif bir Morfolojik Açma (Opening)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    clean_mask = cv2.morphologyEx(mask_a, cv2.MORPH_OPEN, kernel)
    
    return img_rgb, clean_mask