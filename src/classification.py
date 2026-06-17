def classify_cells(morph_results, glcm_results, w1=0.6, w2=0.3, w3=0.1, T=12.5):
    """
    Proposal formülüne göre hücreleri Sağlıklı (Healthy) veya Malignant olarak sınıflandırır.
    S = (w1 * ConvexityDefect) + (w2 * GLCM_Contrast) – (w3 * GLCM_Energy)
    """
    classifications = {}
    
    for label_idx in morph_results.keys():
        defect = morph_results[label_idx]["defect_score"]
        contrast = glcm_results[label_idx]["contrast"]
        energy = glcm_results[label_idx]["energy"]
        
        # Malignant Skor Formülü (Proposal Step 5)
        S = (w1 * defect) + (w2 * contrast) - (w3 * energy)
        
        # Eşik değerine (T) göre karar mekanizması
        decision = "Malignant" if S > T else "Healthy"
        
        classifications[label_idx] = {
            "score": S,
            "decision": decision
        }
        
    return classifications