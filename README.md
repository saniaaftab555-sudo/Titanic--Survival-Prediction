# 🚢 Titanic Survival Prediction 

A machine learning project that predicts whether a passenger survived the Titanic disaster using **Logistic Regression**. Built as part of my Data Analytics learning journey.

---

## 📌 Project Overview

The sinking of the Titanic is one of the most well-known maritime disasters. This project uses real passenger data to build a classification model that predicts survival outcomes based on features like age, gender, passenger class, and fare.

---

## 🎯 Objective

> Given passenger details, predict: **Did they survive? (Yes / No)**

---

## 📂 Dataset

- **Source:** [Titanic Dataset — Kaggle](https://www.kaggle.com/c/titanic/data)
- **Records:** 891 passengers
- **Target Column:** `Survived` (0 = No, 1 = Yes)

| Feature     | Description                          |
|-------------|--------------------------------------|
| `Pclass`    | Passenger class (1st, 2nd, 3rd)      |
| `Sex`       | Gender of the passenger              |
| `Age`       | Age in years                         |
| `SibSp`     | No. of siblings/spouses aboard       |
| `Parch`     | No. of parents/children aboard       |
| `Fare`      | Ticket fare paid                     |
| `Embarked`  | Port of embarkation (S / C / Q)      |

---

## 🔧 Tech Stack

| Tool / Library     | Purpose                          |
|--------------------|----------------------------------|
| Python 3.x         | Core programming language        |
| Pandas             | Data loading and manipulation    |
| NumPy              | Numerical operations             |
| Matplotlib/Seaborn | Data visualization               |
| Scikit-learn       | Model building and evaluation    |

---

## 🔄 Project Workflow

```
1. Load Data          →  Read CSV, validate structure
2. Explore Data       →  Check shape, missing values, data types
3. Clean Data         →  Fill nulls, drop irrelevant columns, encode categories
4. Visualise          →  Survival by sex, class, age distribution
5. Feature Selection  →  Pick 7 relevant features
6. Train/Test Split   →  80% train | 20% test
7. Feature Scaling    →  StandardScaler for normalization
8. Train Model        →  Logistic Regression (max_iter=1000)
9. Evaluate           →  Accuracy, confusion matrix, classification report
10. Predict           →  Run predictions on new custom passenger data
```

---

## 📊 Visualizations

- **Survival Count** — Overall survived vs. not survived
- **Survival by Sex** — Comparison between male and female survival rates
- **Survival by Passenger Class** — How class impacted survival
- **Age Distribution** — Age spread across survivors and non-survivors
- **Confusion Matrix** — Model prediction accuracy breakdown

---

## 📈 Model Performance

| Metric        | Value     |
|---------------|-----------|
| Algorithm     | Logistic Regression |
| Test Size     | 20%       |
| Accuracy      | ~81%      |
| Random State  | 42        |

> *Actual accuracy may vary slightly based on dataset version.*

---

## 🚀 Getting Started

**1. Clone the repository**
```bash
git clone https://github.com/your-username/titanic-survival-prediction.git
cd titanic-survival-prediction
```

**2. Install dependencies**
```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

**3. Add the dataset**

Download `Titanic-Dataset.csv` from [Kaggle](https://www.kaggle.com/c/titanic/data) and place it in the project folder. Update the file path in the script:
```python
df = pd.read_csv('Titanic-Dataset.csv')
```

**4. Run the script**
```bash
python titanic_prediction.py
```

---

## 🧪 Sample Prediction

```python
# 1st-class female, age 25, no family, fare = $100, embarked at S
new_passenger = [[1, 1, 25, 0, 0, 100.0, 0]]

# Output:
# ✅ Passenger SURVIVED  (confidence: 92.3%)
```

---

## 💡 Key Learnings

- Handling missing data using median and mode imputation
- Encoding categorical variables (Label Encoding)
- Feature scaling with StandardScaler
- Evaluating a classifier using accuracy, precision, recall, and F1-score
- Interpreting a confusion matrix

---

## 🔮 Future Improvements

- Try advanced models — Random Forest, XGBoost, SVM
- Perform hyperparameter tuning with GridSearchCV
- Add a web interface using Streamlit for live predictions
- Engineer new features (e.g., family size, title extraction from name)

---

## 👤 Author

**Your Name**
📍 Kolkata, India
🎓 Aspiring Data Analyst | Python • SQL • Machine Learning

---

## 📄 License

This project is open source and available under the [MIT License](LICENSE).
