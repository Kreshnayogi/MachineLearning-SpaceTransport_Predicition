# Spaceship Titanic: Passenger Transportation Prediction

A machine learning classification pipeline utilizing a **Random Forest Classifier** to predict whether passengers aboard the Spaceship Titanic were transported to an alternate dimension following a spacetime collision. Based on the academic report *"Predicting Passenger Transportation Using Random Forest Model"*, this project implements end-to-end data exploration, targeted missing-value imputation, feature transformation pipelines, and model evaluation, achieving an **F1-score of 0.79** on validation data and a **Kaggle competition score of 0.78816**.

---

## 📸 Visual Insights & Results

### Exploratory Data Analysis (Key Predictors)

| CryoSleep Impact | Luxury Amenities Expenditure | Cabin Deck Distribution |
| :---: | :---: | :---: |
| ![CryoSleep Status](assets/eda_cryosleep.png) | ![Amenities Expenditure](assets/eda_amenities.png) | ![Deck Distribution](assets/eda_deck.png) |

| Origin Planet Distribution | Passenger Age Distribution | Destination Distribution |
| :---: | :---: | :---: |
| ![HomePlanet Distribution](assets/eda_homeplanet.png) | ![Age Distribution](assets/eda_age.png) | ![Destination Distribution](assets/eda_destination.png) |

### Final Submission Prediction Distribution

| Test Dataset Predicted Transportation Distribution (`test.csv`) |
| :---: |
| ![Predicted Transported Status](assets/predictions_distribution.png) |

---

## 🚀 Features & Highlights

* **End-to-End Scikit-Learn Pipeline:** Encapsulates median/mode imputers, standard scalers, and one-hot encoders into unified `ColumnTransformer` and `Pipeline` objects to ensure consistent preprocessing and eliminate data leakage.
* **Targeted Missing Value Imputation:**
  * **Numerical Features:** Imputed using the median strategy (`SimpleImputer(strategy='median')`) to prevent distortion from skewed luxury spending distributions.
  * **Categorical Features:** Imputed using the most frequent (mode) strategy (`SimpleImputer(strategy='most_frequent')`) to preserve category integrity.
* **Exploratory Data Analysis Findings:**
  * **CryoSleep:** Strongest individual predictor—passengers who elected suspended animation had a significantly higher likelihood of being transported.
  * **Amenity Expenditures:** Spending habits reveal strong contrasting patterns: passengers who were not transported spent considerably more on `RoomService`, `Spa`, and `VRDeck`, whereas transported passengers spent more on `FoodCourt` and `ShoppingMall`.
  * **Demographics & Geography:** Europa origin passengers and younger individuals (ages 25 and below) exhibited higher transportation rates, while Earth passengers had the lowest proportion.
* **Random Forest Classification:** Employs ensemble learning with randomized decision trees to model complex non-linear relationships and interactions among mixed data types while resisting overfitting.
* **Kaggle Submission Export:** Preprocesses unlabelled test data (`test.csv`) and generates competition-compliant prediction output (`test_prediction_output.csv`).

---

## 🛠️ Tech Stack & Dependencies

* **Python 3**
* **Scikit-Learn (`scikit-learn`)** — Preprocessing pipelines (`SimpleImputer`, `StandardScaler`, `OneHotEncoder`, `ColumnTransformer`), model evaluation metrics, and `RandomForestClassifier`
* **Pandas (`pandas`)** — Data ingestion, tabular manipulation, EDA structuring, and CSV output generation
* **NumPy (`numpy`)** — Array and matrix operations
* **Matplotlib (`matplotlib.pyplot`)** & **Seaborn (`seaborn`)** — Statistical distribution plots and prediction visualizations

---

## 📂 Project Architecture

```plaintext
MachineLearning-Space_Transport/
├── assets/                                                            # Visualizations used in report
│   ├── eda_age.png
│   ├── eda_amenities.png
│   ├── eda_cryosleep.png
│   ├── eda_deck.png
│   ├── eda_destination.png
│   ├── eda_homeplanet.png
│   └── predictions_distribution.png
├── Predicting Passenger Transportation Using Random Forest Model (1).pdf # Academic research report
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
   * **Numerical Features** (`Age`, `RoomService`, `FoodCourt`, `ShoppingMall`, `Spa`, `VRDeck`):
     `SimpleImputer(strategy='median')` → `StandardScaler()`
   * **Categorical Features** (`HomePlanet`, `CryoSleep`, `Cabin`, `Destination`, `VIP`):
     `SimpleImputer(strategy='most_frequent')` → `OneHotEncoder(handle_unknown='ignore')`
   * **Combined Transformation:** Built using `ColumnTransformer` to seamlessly route numerical and categorical features.
3. **Model Training:**
   * 80% train / 20% validation split via `train_test_split(..., test_size=0.2, random_state=42)`.
   * Fits `RandomForestClassifier(random_state=42)` across transformed features.
4. **Inference & Final Export:**
   * Passes `test.csv` through the trained pipeline.
   * Exports binary classifications (`True` / `False`) mapped to each `PassengerId` into `test_prediction_output.csv`.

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
* The public leaderboard score closely mirrors the validation F1-score (`0.79`), demonstrating the model's reliability and balanced predictive performance across both transported and non-transported passengers.

---

## 🚀 Getting Started

### Prerequisites

Install the required Python packages:

```bash
pip install numpy pandas scikit-learn matplotlib seaborn
```

### Running the Notebook

1. Navigate to the project directory:
   ```bash
   cd MachineLearning-Space_Transport
   ```
2. Open the notebook in Jupyter Notebook, JupyterLab, or VS Code:
   ```bash
   jupyter notebook spaceshiptitainic.ipynb
   ```
3. Run all cells to reproduce the exploratory analysis, train the pipeline, evaluate validation performance, and generate `test_prediction_output.csv`.

---

## 👥 Authors

* **Kreshnayogi Dava Berliansyach** (22/496686/PA/21352)
* **Fathi Al Adha Hylmi** (22/492195/PA/21088)
