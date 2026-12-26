https://ai-jobs-salary-predictor-mi3y7x8bblthqgre6rukpy.streamlit.app/

# 💼 AI Jobs Salary Predictor
<img src="images/import.png" width="120" alt="My photo">
<img src="images/eda.png" width="120" alt="My photo">
<img src="images/plot.png" width="120" alt="My photo">
<img src="images/result.png" width="120" alt="My photo">

![Python](https://img.shields.io/badge/Python-3.11-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Pipeline-orange)
![CatBoost](https://img.shields.io/badge/Model-CatBoost-yellow)
![Streamlit](https://img.shields.io/badge/App-Streamlit-red)

A machine learning project that **predicts the annual salary (USD) of an AI job** from the job title, experience level, education, location, company size, industry and market-demand signals. The best model (CatBoost) is served through an interactive **Streamlit** web app.

---

## 📌 Table of Contents

1. [Project Overview](#-project-overview)
2. [Dataset](#-dataset)
3. [Workflow](#-workflow)
4. [Data Leakage: Found and Fixed](#-data-leakage-found-and-fixed)
5. [Model Comparison](#-model-comparison)
6. [Final Results](#-final-results)
7. [Key EDA Insights](#-key-eda-insights)
8. [Project Structure](#-project-structure)
9. [Installation and Usage](#-installation-and-usage)
10. [Streamlit App](#-streamlit-app)
11. [Limitations](#-limitations)
12. [Future Improvements](#-future-improvements)
13. [Author](#-author)

---

## 🎯 Project Overview

| | |
|---|---|
| **Problem type** | Supervised learning, regression |
| **Target** | `annual_salary_usd` |
| **Best model** | CatBoost Regressor inside a scikit-learn Pipeline |
| **Deployment** | Streamlit web app |

The goal is to give job seekers and recruiters a quick, data-driven estimate of what an AI role pays, based on realistic job attributes.

---

## 📊 Dataset

- **File:** `ai_jobs_market_2025_2026.csv`
- **Size:** 1,500 job postings, 25 columns
- **Quality:** no missing values, no duplicate rows
- **Salary range:** $90,000 to $384,000 (average about $195,000)

**Main columns**

| Type | Columns |
|---|---|
| Categorical | `job_title` (25), `job_category` (12), `experience_level` (4), `education_required` (5), `city` (20), `country` (14), `remote_work` (3), `company_size` (5), `industry` (12) |
| Numeric | `years_of_experience`, `ai_salary_premium_pct`, `demand_score`, `demand_growth_yoy_pct`, `benefits_score_10` |
| Binary | `is_senior`, `is_remote_friendly`, `is_llm_role` |

---

## 🔄 Workflow

1. **Data understanding:** shape, data types, missing values, duplicates, unique categories.
2. **EDA:** salary by country, city, job title, industry, experience level and work mode; top required skills; correlation heatmap.
3. **Cleaning:** dropped `job_id`, `salary_min_usd`, `salary_max_usd`, `required_skills`, `posting_year`, `posting_month` and `salary_tier`.
4. **Outlier check:** boxplots for all numeric columns.
5. **Preprocessing (ColumnTransformer + Pipeline):**
   - `OneHotEncoder(handle_unknown="ignore")` for categorical columns
   - `StandardScaler` for `ai_salary_premium_pct`, `demand_score`, `demand_growth_yoy_pct`, `benefits_score_10`
6. **Modelling:** 80/20 train-test split (`random_state=42`), 17 regression models compared.
7. **Evaluation:** MAE, MSE, RMSE, R² and MAPE.
8. **Deployment:** model saved with `pickle` and served in Streamlit.

---

## 🚨 Data Leakage: Found and Fixed

The first version of this project used a `salary_tier` column (for example *Elite (>$300k)*, *Entry (<$100k)*).

This column is **built from the target salary**, so each tier covers a fixed salary band with no overlap. Feature importance showed it carried about **90%** of the model's decision-making. That made the early score (R² about 0.93) look better than it really was.

**Fix:** `salary_tier` (together with `salary_min_usd` and `salary_max_usd`) was removed. The score is lower, but it now reflects how the model behaves on real, honest features.

---

## 🏆 Model Comparison

17 models were trained on the same pipeline and test split:

| Rank | Model | MAE | R² |
|---|---|---|---|
| 🥇 1 | **CatBoost** | 13,865 | **0.921** |
| 2 | XGBoost | 15,719 | 0.900 |
| 3 | LightGBM | 15,047 | 0.899 |
| 4 | Gradient Boosting | 16,720 | 0.886 |
| 5 | Random Forest | 19,842 | 0.831 |
| 6 | Ridge / Lasso / Linear / Huber / SGD | about 20,400 | about 0.81 |
| 7 | AdaBoost | 33,040 | 0.620 |
| 8 | Decision Tree | 30,149 | 0.544 |
| 9 | KNN | 35,066 | 0.520 |
| 10 | ElasticNet | 40,080 | 0.426 |
| 11 | SVR | 52,082 | -0.038 |
| 12 | MLP Regressor | 190,181 | -8.82 |

**Why boosting models win:** the data has many categories and non-linear interactions (for example experience level combined with country and company size), which boosting handles better than linear models.
**Why SVR and MLP fail:** the salary target is large and unscaled, and both models are sensitive to target scale.

---

## ✅ Final Results

**Model: CatBoost Regressor**

| Metric | Value |
|---|---|
| MAE | $13,865 |
| RMSE | $18,003 |
| R² | 0.921 |
| MAPE | 7.48% |

On average, the prediction is about **$14,000** away from the real salary.

---

## 🔍 Key EDA Insights

- **Country matters:** India and China have the lowest average salaries (about $133k to $134k); the USA and UAE are among the highest.
- **Seniority pays:** senior and lead roles earn clearly more than entry-level roles.
- **Company size:** Big Tech (FAANG+) roles pay more than startups.
- **Demand:** higher demand scores go with higher salaries.
- **Fastest-growing roles** include RAG Engineer, NLP Engineer, MLOps Engineer and LLM Engineer.

---

## 📁 Project Structure

```
AI-Jobs-Salary-Predictor/
│
├── ai_jobs_market_2025_2026.csv   # dataset
├── AI_jobs_pipeline.ipynb         # EDA, training, evaluation
├── app.py                         # Streamlit app
├── Ai_jobs_clean.pkl              # saved model, options and ranges
├── ai_jobs.png                    # app background image
├── requirements.txt               # dependencies
└── README.md
```

---

## ⚙️ Installation and Usage

**1. Clone the repository**

```bash
git clone https://github.com/<your-username>/AI-Jobs-Salary-Predictor.git
cd AI-Jobs-Salary-Predictor
```

**2. Create a virtual environment (recommended)**

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
```

**3. Install dependencies**

```bash
pip install -r requirements.txt
```

**4. (Optional) Retrain the model**

Open `AI_jobs_pipeline.ipynb` and run all cells. The last training cell saves `Ai_jobs_clean.pkl`.

**5. Run the app**

```bash
streamlit run app.py
```

**`requirements.txt`**

```
pandas
numpy
scikit-learn
catboost
xgboost
lightgbm
matplotlib
seaborn
streamlit
```

---

## 🖥️ Streamlit App

Choose the job details and click **Predict salary** to see the estimated annual salary in USD.

**Inputs:** job title, job category, experience level, education, industry, company size, work mode, country, city, AI salary premium, demand score, demand growth and benefits score.

> 📸 *Add a screenshot of the app here:* `![App Screenshot](screenshot.png)`

---

## ⚠️ Limitations

- Trained on only **1,500 rows**; the data looks clean and may be synthetic, so results on real postings may be lower.
- Evaluated on **one train/test split** with default hyperparameters; no cross-validation yet.
- The prediction is an **estimate** (average error about $14,000), not a salary guarantee.
- `years_of_experience`, `is_senior`, `is_remote_friendly` and `is_llm_role` are not part of the current preprocessing pipeline, so they do not affect predictions.

---

## 🚀 Future Improvements

- 5-fold cross-validation and hyperparameter tuning (GridSearchCV / Optuna)
- Use CatBoost's native categorical handling
- Include the unused numeric and binary features in the pipeline
- Add SHAP explanations to show why a salary was predicted
- Test on real, larger job-posting data
- Deploy to Streamlit Community Cloud

---

## 👤 Author

**Your Name**
📧 shaiknagoor400@gmail.com
🔗 [LinkedIn](www.linkedin.com/in/shaiknagoormeera) | [GitHub](https://github.com/shaiknagoor400)

⭐ If you found this project useful, please give it a star!
