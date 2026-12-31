# Mobile Phone Price Prediction Using Machine Learning

A machine learning project that predicts mobile phone prices (₹) from hardware specifications, to support pricing decisions by manufacturers, retailers and consumers.

## Dataset

- **Records:** 541
- **Features:** 11
- **Target:** Price (`Prize` in the dataset)
- **Numeric features:** RAM, Memory, Battery, Camera
- **Categorical features:** Model, Color, Processor

## Workflow

### 1. Exploratory Data Analysis

- RAM is concentrated in the 4–8 GB range, with some high-end 12 GB+ models.
- Storage ranges from 32 GB to 512 GB, dominated by mid-range values.
- Battery capacity clusters around 3000–4000 mAh, with outliers.
- Price is right-skewed (skewness 2.42): most phones are low-to-mid range.
- Phones with AI Lens had a lower mean price (₹9,828) than phones without it (₹16,657).

### 2. Data Preprocessing

- Removed the AI Lens feature
- Converted camera specifications to numeric values
- Extracted the processor brand
- One-hot encoded categorical variables

### 3. Feature Engineering

- Total camera megapixels (front + rear)
- Combined RAM + Memory
- Battery efficiency ratios

### 4. Feature Selection

Three filter methods were applied:

- Correlation filtering
- P-value statistical testing
- XGBoost importance ranking

Strongest correlations with price:

| Feature | Correlation |
|---|---|
| RAM + Memory | 0.57 |
| Memory | 0.56 |
| Front Camera | 0.53 |
| RAM | 0.53 |

### 5. Model Development

- **Algorithm:** XGBoost Regressor, chosen for its handling of nonlinear relationships and strong performance on tabular data
- **Split:** 80% training (433 records), 20% testing (108 records)
- **Tuning:** `GridSearchCV` over `n_estimators`, `max_depth`, `learning_rate`, `subsample` and `colsample_bytree`

## Results

| Metric | Value |
|---|---|
| Training R² | 99.3% |
| Testing R² | 84.5% |
| MAE | ₹1,622 |
| RMSE | ₹4,619 |

The model explains most of the price variation on test data. The gap between training and testing R² suggests some overfitting.

## Tech Stack

- Python
- pandas, NumPy
- scikit-learn
- XGBoost
- Matplotlib, Seaborn
- Jupyter Notebook

## Getting Started

```bash
git clone <repository-url>
cd <repository-folder>
pip install pandas numpy scikit-learn xgboost matplotlib seaborn jupyter
jupyter notebook
```

Then open the project notebook and run all cells.

## Future Improvements

- Add display specifications (size, resolution, refresh rate)
- Include brand popularity and market positioning metrics
- Expand the dataset for better robustness
- Experiment with deep learning architectures
- Reduce overfitting through stronger regularization and cross-validation

## Author

**Devanshu Singh**
