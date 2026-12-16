# Spaceship Titanic: Passenger Transportation Prediction

An end-to-end Scikit-Learn classification pipeline for Kaggle's [**Spaceship Titanic**](https://www.kaggle.com/competitions/spaceship-titanic/data) competition, predicting whether passengers were transported to an alternate dimension using demographic, cabin, and onboard spending features (**8,693** training / **4,277** test passengers). Combining median/mode imputation, feature scaling, one-hot encoding, and a **Random Forest Classifier** inside a unified `Pipeline`, the model achieved **78.8% validation accuracy** (**0.79 macro F1**) and a closely matching **0.78816 Kaggle public leaderboard score**.

## Key Exploratory Insights

| CryoSleep vs. Transported Status | Average Onboard Spending by Status |
| :---: | :---: |
| ![CryoSleep Impact](assets/eda_cryosleep.png) | ![Amenities Expenditure](assets/eda_amenities.png) |

Exploratory analysis highlighted two dominant behavioral signals: passengers in **CryoSleep** were transported at a dramatically higher rate, while non-transported passengers spent far more on `RoomService`, `Spa`, and `VRDeck` (whereas transported passengers spent more on `FoodCourt`).

## Approach

- **Leakage-Free Scikit-Learn Pipeline:** Wrapped preprocessing and modeling in a `ColumnTransformer` + `Pipeline`, dropping non-predictive IDs (`PassengerId`, `Name`).
- **Feature Transformations:**
  - **Numerical (`Age`, `RoomService`, `FoodCourt`, `ShoppingMall`, `Spa`, `VRDeck`):** `SimpleImputer(strategy='median')` → `StandardScaler()`.
  - **Categorical (`HomePlanet`, `CryoSleep`, `Cabin`, `Destination`, `VIP`):** `SimpleImputer(strategy='most_frequent')` → `OneHotEncoder(handle_unknown='ignore')`.
- **Modeling & Submission:** Trained a `RandomForestClassifier(random_state=42)` on an 80/20 holdout split (`1,739` validation rows) and exported predictions for all `4,277` unlabeled test passengers to [`test_prediction_output.csv`](test_prediction_output.csv) (`2,220` True / `2,057` False).

## Results

### Validation Performance (20% Holdout Split, `n = 1,739`)

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **False (Not Transported)** | 0.80 | 0.77 | 0.78 | 861 |
| **True (Transported)** | 0.78 | 0.81 | 0.79 | 878 |
| **Overall / Macro Avg** | **0.79** | **0.79** | **0.79** | **1,739** |

- **Validation Accuracy:** **78.8%** (`0.7878`)
- **Kaggle Public Score:** **0.78816**

**Key takeaway:** Validation accuracy (`78.8%`) and the unseen Kaggle leaderboard score (`0.78816`) align to within 0.04 points, confirming balanced generalization across both classes without overfitting. Next logical gains would come from engineering structured features out of `Cabin` (`deck/num/side`) and `PassengerId` (travel group size) alongside hyperparameter tuning or gradient boosting.

## Tech Stack

`Python 3` · `scikit-learn` · `Pandas` · `Matplotlib` · `Seaborn`

## Quick Start

```bash
pip install pandas scikit-learn matplotlib seaborn
```

- **Run the notebook:** Update the local CSV paths in [`spaceshiptitainic.ipynb`](spaceshiptitainic.ipynb) to point to the included `'train.csv'`, `'test.csv'`, and `'test_prediction_output.csv'`, then run the cells to reproduce EDA, training, and submission export.
- **View report:** See [`Predicting Passenger Transportation Using Random Forest Model.pdf`](Predicting%20Passenger%20Transportation%20Using%20Random%20Forest%20Model.pdf) for the full write-up and additional EDA charts.

---

**Team:** Kreshnayogi Dava Berliansyach, Fathi Al Adha Hylmi
