# Deepfake image detection with a CNN built from scratch

Web demo of my Deep Learning for Data Science (DS5006) course project, FAST-NUCES Karachi.
Arqam Javed (24k-8055).

The network looks at a face photo and says real or fake, with a score. It has 4 convolution blocks and
9.6 million parameters, and was trained from random weights in PyTorch (no pretrained model).
Test accuracy: 93.1% on 10,905 photos.

Run it on your own computer:

    pip install -r requirements.txt
    streamlit run streamlit_app.py

| File | What it does |
|---|---|
| `streamlit_app.py` | the web page |
| `predict.py` | prepares the photo and runs the network |
| `model.py` | the network |
| `deepfake_cnn_v1.pth` | the trained weights |

Limits: weak on blurred or very small photos, and trained on one dataset only.

Test photos: from the Kaggle set "Deepfake and Real Images", built from OpenForensics (Le et al., 2021), CC BY 4.0,
https://zenodo.org/records/5528418. The university logo belongs to FAST-NUCES. Parts of the code were made
with an AI assistant (Claude) and reviewed by me.
