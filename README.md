# MachineLearning — Estudos e Experimentos em ML (Python + Jupyter)

Repositório de estudos práticos de **Aprendizado de Máquina** com **Python** e **Jupyter Notebook**. Reúne desde noções de sintaxe até algoritmos clássicos como **Perceptron** e **Regressão Logística**, com métricas e visualizações.

> Foco: aprender por prática — código simples, métricas objetivas e gráficos claros.

---

## ✨ O que foi feito

- Organização do repositório em módulos de estudo (Perceptron, Regressão Logística, Sintaxe/Boilerplate).
- Notebooks e/ou scripts que:
  - carregam/geram dados;
  - pré-processam (ex.: *train/test split*, *scaling*);
  - treinam modelos (Perceptron, Regressão Logística);
  - calculam métricas (acurácia, precisão/recall/F1, matriz de confusão, ROC-AUC);
  - geram gráficos (fronteira de decisão, matriz de confusão, curvas).
- Área para **testes/experimentos** e comparações rápidas.
- Seção de **resultados (prints)** com imagens grandes, uma **abaixo da outra**, para leitura confortável.

---

## 📦 Estrutura do projeto

```text
MachineLearning/
├── perceptron/            # Perceptron: treino, fronteira de decisão, métricas
├── Regressao_Logistica/   # Regressão Logística (binária/multiclasse), métricas e gráficos
├── SintaxeBasica/         # Noções de Python/NumPy/Pandas/Matplotlib para ML
├── testes_filtrados/      # Experimentos e testes diversos (pré-processamento, etc.)
├── teste.py               # Scripts pontuais de teste
├── teste1.py              # Scripts pontuais de teste
└── README.md
Se aparecerem arquivos *:Zone.Identifier, são metadados do Windows — podem ser removidos.
````
🛠️ Requisitos
Python 3.10+

Pip (ou Conda)

(Opcional) Jupyter Lab/Notebook

Bibliotecas recomendadas:

nginx
Copiar código
numpy
pandas
scikit-learn
matplotlib
seaborn
jupyterlab  # opcional, para notebooks
Sugestão: crie um requirements.txt com a lista acima para facilitar a instalação.

🚀 Como executar
Opção A — Notebooks (recomendado)
Criar e ativar ambiente:

python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux/macOS
source .venv/bin/activate
Instalar dependências:

pip install -U pip
pip install numpy pandas scikit-learn matplotlib seaborn jupyterlab
Abrir notebooks:

bash
Copiar código
jupyter lab
# ou
jupyter notebook
Entrar na pasta do algoritmo (ex.: perceptron/ ou Regressao_Logistica/) e Run All.

Opção B — Scripts .py
Configure o ambiente como acima.

Execute:

python perceptron/seu_script.py
python Regressao_Logistica/seu_script.py
Se o script espera dataset externo, ajuste a variável de caminho no topo do arquivo (ex.: DATASET_PATH = "dados/seu.csv") ou passe como argumento (se houver argparse).

🧪 Conteúdos
Perceptron

Treino em dados 2D/ND

Fronteira de decisão (gráfico)

Acurácia e matriz de confusão

Regressão Logística

Binária e/ou multiclasse

train_test_split, StandardScaler (quando aplicável)

Acurácia, precisão, recall, F1, matriz de confusão

Curva ROC e AUC (tarefas binárias)

Sintaxe Básica

Introdução prática a NumPy, Pandas, Matplotlib/Seaborn

Testes/Experimentos

Pré-processamentos, filtros e comparações rápidas

Dica: fixe random_state para reprodutibilidade.

📊 Métricas (atalho de uso)
python
Copiar código
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve
)
Acurácia: proporção de acertos.

Precisão/Recall/F1: úteis com classes desbalanceadas.

Matriz de Confusão: quem o modelo confunde com quem.

ROC-AUC (binário): equilíbrio TPR x FPR ao variar o threshold.

🗂️ Dados (datasets)
Coloque datasets em dados/ ou utilize os do scikit-learn (ex.: load_iris, make_blobs).

Para CSVs próprios:

python
Copiar código
import pandas as pd
df = pd.read_csv("dados/seu_arquivo.csv")  # sep=";" se precisar
📸 Resultados (prints)

<p align="center"> <a href="imagens/perceptron_decision_boundary.png"> <img src="imagens/perceptron_decision_boundary.png" alt="Perceptron — Fronteira de decisão" width="1400"> </a> </p> <p align="center"> <a href="imagens/logreg_confusion_matrix.png"> <img src="imagens/logreg_confusion_matrix.png" alt="Regressão Logística — Matriz de confusão" width="1400"> </a> </p>

🧹 Organização & boas práticas
Pastas sugeridas: dados/, imagens/, models/.

Use requirements.txt ou environment.yml para versões.

Salve modelos com joblib/pickle quando apropriado.

Documente hiperparâmetros relevantes nos notebooks/scripts.

🔧 Problemas comuns
Matplotlib não abre janela (Linux/WSL) → use Jupyter ou %matplotlib inline.

Charset em CSV → tente encoding="utf-8" ou encoding="latin1".

Separador em CSV → pd.read_csv("arquivo.csv", sep=";").

👤 Autor
Guilherme Azevedo — GuilhermeAzevedo13

