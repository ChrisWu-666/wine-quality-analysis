from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score, classification_report

DATA = Path(__file__).resolve().parents[1] / 'data' / 'winequality-red.csv'
LABELS = ['Low', 'Medium', 'High']

def load_data():
    return pd.read_csv(DATA).drop_duplicates().reset_index(drop=True)

def train_models():
    df = load_data()
    X = df.drop(columns='quality')
    y = df.quality.map(lambda q: 'Low' if q <= 4 else 'Medium' if q <= 6 else 'High')
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=.2, random_state=42, stratify=y)
    models = {'Logistic Regression': make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
              'Decision Tree': DecisionTreeClassifier(max_depth=6, random_state=42),
              'Random Forest': RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)}
    rows = []
    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        rows.append({'Model':name, 'Accuracy':accuracy_score(y_test,pred), 'Macro F1':f1_score(y_test,pred,average='macro'), 'Balanced accuracy':balanced_accuracy_score(y_test,pred)})
    return models, pd.DataFrame(rows), X_train, X_test, y_train, y_test

if __name__ == '__main__':
    models, metrics, _, X_test, _, y_test = train_models()
    print(metrics.to_string(index=False))
    print(classification_report(y_test, models['Random Forest'].predict(X_test), zero_division=0))
