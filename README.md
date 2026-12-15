# Plant Disease Detection (CNN + MobileNetV2)

## Folder layout
```
plant_disease_project/
  common.py  01_prepare_data.py  02_train.py  03_evaluate.py
  gradcam.py treatments.py       app.py      requirements.txt
  data/raw/...   (you download)   data/split/... (created)
  models/  outputs/              (created)
```

## Run order
1. `pip install -r requirements.txt`
2. Download PlantVillage from Kaggle ("abdallahalidev/plantvillage-dataset"), unzip so the
   class folders are in `data/raw/color/`. Use the ORIGINAL (non-augmented) images to avoid
   near-duplicate leakage between train and test.
3. `python 01_prepare_data.py --src data/raw/color --crops Tomato Potato Corn Grape`
4. `python 02_train.py`            (use Colab GPU; add --baseline_epochs 2 etc. for a quick test)
5. `python 03_evaluate.py`         -> metrics, confusion matrices, comparison CSV in outputs/
6. Real-world test: put 20-30 of your own leaf photos in `real_photos/<class_name>/` using the
   SAME class folder names, then `python 03_evaluate.py --data real_photos`
7. `streamlit run app.py`
