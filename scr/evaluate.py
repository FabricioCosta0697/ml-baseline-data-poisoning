from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

def evaluate(model, X_test, y_test) -> dict:
    preds = model.predict(X_test)

    return {
        "accuracy": float(accuracy_score(y_test, preds)),
        "precision": float(precision_score(y_test, preds)),
        "recall": float(recall_score(y_test, preds)),
        "f1": float(f1_score(y_test, preds)),
        "confusion_matrix": confusion_matrix(y_test, preds).tolist(),
    }

# Por quê fiz assim e o que buscamos compreender:

# Não é só “acertou ou errou”, mas o tipo de erro.
# Em segurança, recall (detectar o que importa) muitas vezes é mais crítico que precisão (evitar falsos positivos).
# Matriz de confusão mostra o “tipo de erro” (falso positivo/negativo) e ajuda a entender o impacto real dos ataques de envenenamento.