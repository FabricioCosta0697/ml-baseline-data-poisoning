import json
import os

from train import train_clean_model
from evaluate import evaluate

def main():
    model, (_, X_test, _, y_test) = train_clean_model()
    metrics = evaluate(model, X_test, y_test)

    os.makedirs("reports", exist_ok=True)
    with open("reports/metrics_clean.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print("Baseline limpo gerado.")
    print(metrics)

if __name__ == "__main__":
    main()

# Por que fiz assim e o que buscamos compreender:

# Salvar métricas em arquivo torna o experimento auditável e facilita comparação futura.
# Isso prepara a comparação “limpo vs envenenado”, que é o foco do estudo.