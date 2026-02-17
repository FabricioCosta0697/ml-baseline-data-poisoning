from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

def train_clean_model(random_state: int = 42):
    data = load_breast_cancer()
    X, y = data.data, data.target

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=random_state, stratify=y
    )

    model = Pipeline(steps=[
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=2000))
    ])

    model.fit(X_train, y_train)
    return model, (X_train, X_test, y_train, y_test)

# Por que fiz assim e o que buscamos compreender:

# Pipeline evita erros clássicos (scaler treinado com dados errados).
# StandardScaler é comum para Logistic Regression.
# stratify=y mantém proporção das classes (boa prática).
# Baseline limpo é referência pra comparar o “envenenado”.