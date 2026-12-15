![Figure1](<back.jpg>)





# 🎵 Music Genre Classification

A Machine Learning project that explores automatic music genre classification using audio signal processing and traditional Machine Learning algorithms.

The project extracts meaningful audio features, investigates their ability to distinguish musical genres, compares different classification models, and deploys the final prediction pipeline through an interactive Streamlit application.

**[🎧 Try the Live Demo](https://music-genre-classification-unbx.onrender.com/)** | **[📂 GitHub Repository](https://github.com/pouniq/music_genre_classification)**

---

## 🎯 Project Overview

Music genre classification is a multi-class classification problem in which the goal is to identify the genre of a musical recording based on its audio characteristics.

In this project, I explore how traditional Machine Learning models can learn patterns from extracted audio features and distinguish between different musical genres.

The main objectives are:

- Explore and understand the GTZAN music dataset.
- Extract numerical features from raw audio signals.
- Investigate the relationship between audio features and music genres.
- Compare different Machine Learning algorithms.
- Optimize model hyperparameters and evaluate generalization performance.
- Build an interactive application for making predictions on new audio files.

## 🎼 Dataset

The project uses the **[GTZAN Music Genre Dataset](https://www.kaggle.com/datasets/carlthome/gtzan-genre-collection)**.

The original dataset contains 1,000 audio tracks distributed across 10 different genres, with 100 tracks per genre.

The classification task covers the following genres:

| Genre | Genre | Genre |
|:---|:---|:---|
| Blues | Classical | Country |
| Disco | Hip-Hop | Jazz |
| Metal | Pop | Reggae |
| Rock | | |

Audio recordings are processed and transformed into numerical representations suitable for traditional Machine Learning algorithms.

## 🔬 Methodology

The project follows a structured Machine Learning workflow.

### 1. Exploratory Data Analysis (EDA)

Investigating the dataset to understand its structure, feature distributions, class balance, and relationships between audio characteristics and musical genres.

### 2. Audio Feature Extraction

Using **Librosa** to extract numerical representations from audio signals.

The extracted features include:

- *MFCC (Mel-Frequency Cepstral Coefficients):* Represents the timbral characteristics of audio.
- Chroma Features: Captures pitch class information.
- *Contrast:* Measures differences between spectral peaks and valleys.
- RMS Energy: Represents the signal's overall energy.
- Zero-Crossing Rate: Measures how frequently the audio signal changes sign.


Feature extraction is performed using fixed-length audio segments, allowing recordings to be represented as structured numerical observations.


_each 30 second audio file into 5 seconds segments._


### 3. Feature Selection and Experiments

Different feature combinations are investigated to understand their contribution to classification performance.

Experiments include:

- Comparing individual feature groups.
- Evaluating combinations of MFCC, Chroma, and Spectral Contrast.
- Investigating feature importance and feature selection.
- Analyzing the impact of feature selection on model performance.

### 4. Model Selection

Several classification algorithms are investigated and compared:

| Algorithm | Description |
|---|---|
| Logistic Regression | Linear classification baseline |
| Random Forest | Ensemble of decision trees |
| HistGradientBoosting | Gradient boosting with histogram-based decision trees |
| Support Vector Classifier (SVC) | Kernel-based classification |

### 5. Hyperparameter Optimization

Grid Search and cross-validation are used to explore different hyperparameter configurations.

The goal is to improve predictive performance while controlling overfitting and maintaining generalization to unseen recordings.

### 6. Model Evaluation

Models are evaluated using multiple classification metrics:

- Accuracy
- Precision
- Recall
- **Macro F1-score**
- Confusion Matrix

*GroupKFold cross-validation* is used to account for the relationship between audio segments originating from the same recording.

By grouping observations by their original audio file, segments from the same recording are kept within the same cross-validation fold. This helps reduce data leakage and provides a more realistic evaluation.

---

## 📊 Experimental Results

The following table summarizes an earlier five-fold model comparison using the evaluated feature set.

| Model | Mean Accuracy | Standard Deviation |
|---|---:|---:|
| HistGradientBoosting | 0.7466 | ± 0.0229 |
| SVC | 0.7363 | ± 0.0192 |
| Random Forest | 0.7032 | ± 0.0277 |
| Logistic Regression | 0.6846 | ± 0.0109 |

*Results are experiment-specific and may vary depending on the selected features and validation setup.*

The experiments suggest that non-linear models can capture useful patterns in audio features. However, achieving good generalization remains challenging.

---

## 🚀 Deployment

The project includes an interactive application built with **Streamlit**.

Users can upload an audio file and receive predictions from the trained classification model.

The application connects the audio preprocessing and feature extraction pipeline to the trained model, making the project usable without manually executing the notebooks.

**[Open the Streamlit Application →](https://music-genre-classification-unbx.onrender.com/)**

---

## 🛠️ Technologies & Libraries

| Category | Tools |
|---|---|
| Programming Language | Python |
| Data Manipulation | NumPy, Pandas |
| Audio Processing | Librosa, SoundFile |
| Machine Learning | Scikit-learn |
| Data Visualization | Matplotlib, Seaborn |
| Model Persistence | Joblib |
| Interactive Application | Streamlit |
| Development | Jupyter Notebook |

---

## 📁 Repository Structure

```text
music_genre_classification/
│
├── audio_features/           # Audio feature extraction
│
├── deployment/               # Application deployment files
│
├── explaination_of_features/ # Audio feature experiments
│
├── saved_models/              # Trained ML models
│
├── EDA.ipynb                  # Exploratory Data Analysis
├── model_selection.ipynb      # Model comparison
├── SVC.ipynb                  # SVC experiments
├── SVC_expriments.ipynb       # Additional SVC experiments
├── HGB.ipynb                  # HistGradientBoosting experiments
├── hgb_experiments.ipynb      # Additional HGB experiments
│
├── predict.py                 # Prediction pipeline
├── evaluate_model.py          # Model evaluation
├── hyper_parameter_tune.py    # Hyperparameter optimization
│
├── requirements.txt
└── README.md
```

---

## 💻 Installation & Usage

### 1. Clone the repository

```bash
git clone https://github.com/pouniq/music_genre_classification.git

cd music_genre_classification
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it:

**macOS / Linux**

```bash
source venv/bin/activate
```

**Windows**

```bash
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the application

```bash
streamlit run deployment/app.py
```

*Note: The Streamlit entry-point path may need to be adjusted depending on the deployment folder structure.*

---

## ⚠️ Limitations

This project is an experimental approach to music genre classification, and its predictions should not be considered definitive.

Some important limitations include:

- GTZAN is a relatively small and older dataset.
- Music genres can overlap significantly in their acoustic characteristics.
- Modern music may contain patterns that are not adequately represented in the training data.
- Audio quality, recording conditions, and production techniques can influence extracted features.
- A model trained on GTZAN may not generalize equally well to all real-world music.

A higher classification score does not necessarily mean that a model can reliably identify every musical genre in real-world recordings.

---

## 🔭 Future Improvements

Potential directions for further development:

- Expand the training dataset with more diverse and modern recordings.
- Investigate deep learning approaches for audio classification.
- Investigate more advanced audio representations.
- Improve model interpretability and error analysis.
- Evaluate generalization on independent music datasets.
- dig into more sub-genres in music.

---

## 👨‍💻 Author

**Amir Abdollahpour**

Statistics Student | Machine Learning & Data Science

[GitHub](https://github.com/pouniq)

---

*This project is an ongoing exploration of audio processing, statistical learning, and practical Machine Learning applications.*
