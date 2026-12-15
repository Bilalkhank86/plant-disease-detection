"""Simple treatment tips matched by keyword in the class name (extend as needed)."""
TIPS = {
    "healthy": "The leaf looks healthy. Keep monitoring and maintain good irrigation and nutrition.",
    "early_blight": "Remove infected leaves, rotate crops, avoid overhead watering, and use a recommended fungicide (e.g. chlorothalonil or mancozeb).",
    "late_blight": "Remove and destroy infected plants quickly, improve air flow, and apply a suitable fungicide. Avoid wet foliage.",
    "bacterial_spot": "Use disease-free seed, avoid working in wet fields, and apply copper-based bactericide.",
    "leaf_mold": "Reduce humidity, improve ventilation, and apply a suitable fungicide.",
    "septoria": "Remove infected lower leaves, mulch to prevent soil splash, and apply fungicide.",
    "spider_mites": "Spray water or insecticidal soap; use miticide if severe.",
    "target_spot": "Improve airflow, remove debris, and apply a suitable fungicide.",
    "mosaic_virus": "No cure. Remove infected plants, control aphids and whiteflies, disinfect tools.",
    "yellow_leaf_curl": "No cure. Control whiteflies, use resistant varieties, remove infected plants.",
    "black_rot": "Prune infected parts, remove mummified fruit, and apply fungicide.",
    "esca": "Prune out infected wood and avoid pruning wounds in wet weather.",
    "leaf_blight": "Remove infected leaves and apply a suitable fungicide; improve drainage.",
    "common_rust": "Plant resistant hybrids and apply fungicide early if infection is heavy.",
    "northern_leaf_blight": "Use resistant hybrids, rotate crops, and apply fungicide if needed.",
    "gray_leaf_spot": "Rotate crops, till residue, and use resistant hybrids.",
}
DEFAULT = "Consult a local agricultural extension officer for confirmed diagnosis and treatment."


def get_tip(class_name):
    key = class_name.lower()
    for k, v in TIPS.items():
        if k in key:
            return v
    return DEFAULT
