# Employee Attrition Prediction

Scores how likely each employee is to leave and shows which factors push that score up or down, so HR teams can decide who to talk to first. A Logistic Regression model trained on the IBM HR Analytics dataset (1,470 employees) reaches ROC AUC 0.825 and catches 74% of leavers in stratified 5 fold cross validation.

## Live Demo

https://mq-employee-attrition-prediction.streamlit.app/

## Tech Stack

Python, Pandas, NumPy, scikit-learn, XGBoost, Matplotlib, Seaborn, Streamlit, Jupyter Notebook

## Getting Started

```bash
git clone https://github.com/Qasim00760/employee-attrition-prediction.git
cd employee-attrition-prediction
pip install -r requirements.txt
streamlit run app.py
```

The app opens at http://localhost:8501 and trains the model on first load from `data/ibm_hr_attrition.csv`. The full analysis and the comparison with Random Forest and XGBoost are in `notebooks/employee_attrition.ipynb`.

Encoding and scaling run inside scikit-learn pipelines, so they are fitted on training folds only. The first version scaled the test set but not the training set, which made the models look far worse than they are; the notebook reproduces that mistake.

Data source: [IBM HR Analytics Employee Attrition and Performance](https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset) on Kaggle, a fictional dataset made by IBM data scientists.

## Environment Variables

None. The project does not use API keys or secrets. `.env.example` is included and explains this.

## Screenshots

![Streamlit app scoring one employee and explaining the score](docs/screenshots/app.png)

## Project Structure

```
app.py          Streamlit app
src/            analysis, model training, evaluation and explanations
notebooks/      full analysis and model comparison
data/           Kaggle dataset
reports/        exported tables and charts
```
