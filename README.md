# Spaceship Titanic: Passenger Transportation Prediction

A machine learning classification pipeline utilizing a **Random Forest Classifier** to predict whether passengers aboard the Spaceship Titanic were transported to an alternate dimension following a spacetime anomaly. This project implements end-to-end data exploration, missing-value imputation, feature transformation pipelines, and model evaluation, achieving an **F1-score of 0.79** on validation data and a **Kaggle competition score of 0.78816**.

---

## 📸 Visual Insights & Results

### Exploratory Data Analysis (Key Predictors)

| CryoSleep Impact | Luxury Amenities Expenditure | Cabin Deck Distribution |
| :---: | :---: | :---: |
| ![CryoSleep Status](assets/eda_cryosleep.png) | ![Amenities Expenditure](assets/eda_amenities.png) | ![Deck Distribution](assets/eda_deck.png) |

| Origin Planet Distribution | Passenger Age Distribution | Destination Distribution |
| :---: | :---: | :---: |
| ![HomePlanet Distribution](assets/eda_homeplanet.png) | ![Age Distribution](assets/eda_age.png) | ![Destination Distribution](assets/eda_destination.png) |

### Test Predictions

| Predicted Transportation Distribution | Passenger Index vs. Transported Status |
| :---: | :---: |
| ![Predictions Distribution](assets/predictions_distribution.png) | ![Predictions Scatter](assets/predictions_scatter.png) |

---

## 🚀 Features & Highlights

* **End-to-End Scikit-Learn Pipeline:** Encapsulates median and mode imputers, standard scalers, and one-hot encoders into unified `ColumnTransformer` and `Pipeline` objects to strictly prevent data leakage between train and test splits.
* **Targeted Missing Value Imputation:**
  * **Numerical Features:** Imputed using the median strategy to resist the skewness of luxury expenditure outliers.
  * **Categorical Features:** Imputed using the most frequent (mode) strategy to preserve category integrity.
* **Exploratory Data Analysis & Behavioral Findings:**
  * **CryoSleep:** Strongest single predictor—passengers placed in suspended animation had a significantly higher probability of being transported.
  * **Amenity Expenditures:** Non-transported passengers accumulated substantially higher bills in `RoomService`, `Spa`, and `VRDeck`, whereas transported passengers spent slightly more on `FoodCourt` and `ShoppingMall`.
  * **Demographics & Geography:** Europa passengers and younger individuals (under 25) had higher transportation rates, while Earth passengers had lower rates.
* **Random Forest Classification:** Employs an ensemble of decision trees to capture non-linear relationships across mixed continuous and high-cardinality categorical features without overfitting.
* **Automated Inference & Submission Export:** Preprocesses unlabelled test data (`test.csv`) and generates competition-compliant prediction output (`test_prediction_output.csv`).

---

## 🛠️ Tech Stack & Dependencies

* **Python 3**
* **Scikit-Learn (`scikit-learn`)** — Data transformation pipelines (`SimpleImputer`, `StandardScaler`, `OneHotEncoder`, `ColumnTransformer`), model selection, and `RandomForestClassifier`
* **Pandas (`pandas`)** — Tabular data manipulation, EDA transformations, and CSV file I/O
* **NumPy (`numpy`)** — Matrix and array operations
* **Matplotlib (`matplotlib.pyplot`)** & **Seaborn (`seaborn`)** — Statistical distribution plots and prediction visualizations

---

## 📂 Project Architecture

```plaintext
MachineLearning-Space_Transport/
├── assets/                                                            # Visualizations and EDA plots
│   ├── eda_age.png
│   ├── eda_amenities.png
│   ├── eda_cryosleep.png
│   ├── eda_deck.png
│   ├── eda_destination.png
│   ├── eda_homeplanet.png
│   ├── predictions_distribution.png
│   └── predictions_scatter.png
├── Predicting Passenger Transportation Using Random Forest Model (1).pdf # Academic research paper
├── spaceshiptitainic.ipynb                                            # Primary Jupyter notebook
├── train.csv                                                          # Training dataset (8,693 rows)
├── test.csv                                                           # Test dataset (4,277 rows)
├── test_prediction_output.csv                                         # Final model predictions
└── README.md                                                          # Project documentation
```

### Pipeline Overview ([`spaceshiptitainic.ipynb`](spaceshiptitainic.ipynb))

1. **Data Ingestion & Cleaning:**
   * Drops non-predictive passenger identifiers (`PassengerId`, `Name`).
   * Extracts deck metadata from cabin identifiers formatted as `deck/num/side`.
2. **Preprocessing Specification:**
   * **Numerical Pipeline:** `Age`, `RoomService`, `FoodCourt`, `ShoppingMall`, `Spa`, `VRDeck`
     $$\text{Imputation (Median)} \longrightarrow \text{StandardScaler}$$
   * **Categorical Pipeline:** `HomePlanet`, `CryoSleep`, `Cabin`, `Destination`, `VIP`
     $$\text{Imputation (Most Frequent)} \longrightarrow \text{OneHotEncoder (handle\_unknown='ignore')}$$
3. **Model Training:**
   * 80% train / 20% validation split via `train_test_split(..., test_size=0.2, random_state=42)`.
   * Fits `RandomForestClassifier(random_state=42)` across transformed features.
4. **Inference & Export:**
   * Passes `test.csv` through the trained pipeline.
   * Exports binary classifications (`True` / `False`) aligned with corresponding `PassengerId`s.

---

## 📊 Evaluation & Benchmark Results

### Validation Performance (20% Holdout Split)

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **False (Not Transported)** | 0.80 | 0.77 | 0.78 | 861 |
| **True (Transported)** | 0.78 | 0.81 | 0.79 | 878 |
| **Accuracy** | | | **0.79** | 1,739 |
| **Macro Average** | 0.79 | 0.79 | 0.79 | 1,739 |
| **Weighted Average** | 0.79 | 0.79 | 0.79 | 1,739 |

### Kaggle Competition Results

* **Kaggle Public Score:** `0.78816` (~78.82% accuracy)
* The public leaderboard score closely mirrors the validation F1-score (`0.79`), demonstrating model generalization and consistency without evidence of overfitting.

---

## 🚀 Getting Started

### Prerequisites

Install the required Python packages:

```bash
pip install numpy pandas scikit-learn matplotlib seaborn
```

### Running the Notebook

1. Clone or navigate to the repository:
   ```bash
   cd MachineLearning-Space_Transport
   ```
2. Open and run the notebook in Jupyter Notebook, JupyterLab, or VS Code:
   ```bash
   jupyter notebook spaceshiptitainic.ipynb
   ```
3. Executing all cells will re-run EDA, fit the model, display evaluation metrics, and generate `test_prediction_output.csv`.

---

## 👥 Authors

* **Kreshnayogi Dava Berliansyach** (22/496686/PA/21352)
* **Fathi Al Adha Hylmi** (22/492195/PA/21088)

