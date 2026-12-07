# Vegetable Classification (HOG + SVM vs CNN)

Folder layout (what GitHub should contain):

    app.py
    requirements.txt
    models/
        hog_svm_model.pkl
        cnn_model.keras
        metrics.json

Run locally:   pip install -r requirements.txt  &&  streamlit run app.py
Deploy:        push this folder to GitHub -> share.streamlit.io -> New app -> pick repo -> main file: app.py
