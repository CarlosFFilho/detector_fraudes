# Detector de Fraudes em Cartão de Crédito

Projeto de classificação para identificar transações fraudulentas em uma base extremamente desbalanceada, comparando Regressão Logística, Random Forest e XGBoost, com balanceamento via SMOTE, ajuste de hiperparâmetros com validação cruzada e interpretação com SHAP.

**Stack:** Python · pandas · NumPy · scikit-learn · imbalanced-learn · XGBoost · SHAP · matplotlib

**Notebook:** [`detector_fraudes.ipynb`](detector_fraudes.ipynb)

---

## 1. O problema e por que o desbalanceamento muda a forma de avaliar

A base contém 284.807 transações de cartão de crédito, com 30 variáveis de entrada (`Time`, `V1` a `V28` e `Amount`) e a variável-alvo `Class` (0 = normal, 1 = fraude). As variáveis `V1` a `V28` são componentes anonimizados (resultado de PCA), sem significado de negócio direto.

O ponto central é o desbalanceamento: **99,83% das transações são normais e apenas 0,17% são fraudes**. Isso muda a avaliação:

- **A acurácia perde o sentido.** Um modelo que classifica tudo como "normal" já acerta 99,83% e não detecta nenhuma fraude.
- **O foco passa a ser a classe Fraude**, com **recall** (das fraudes reais, quantas foram detectadas), **precisão** (dos alertas emitidos, quantos eram fraude) e **F1** (equilíbrio entre as duas).
- **A curva Precisão-Recall é mais informativa que a ROC.** Com tantas transações normais, a ROC pode parecer ótima mesmo com muitos alertas falsos.
- **Os erros têm custos diferentes.** Uma fraude não detectada e um alerta falso custam coisas distintas, e por isso o limiar de decisão importa.

## 2. Preparação dos dados

1. **Transformação logarítmica em `Amount`.** Para reduzir a escala e a assimetria, foi criada `Amount_log = log1p(Amount)`, que substitui a coluna original.
2. **Separação entre entradas e alvo.** `Class` é o alvo; as demais colunas são as features.
3. **Divisão treino/teste 70/30, estratificada.** O teste ficou com 85.443 transações, sendo 148 fraudes.
4. **Padronização com `StandardScaler`**, dentro do pipeline e ajustada apenas com dados de treino.
5. **Balanceamento com SMOTE**, também dentro do pipeline e aplicado somente no treino. As fraudes passam de 0,17% para cerca de 9,1% (1 fraude para cada 10 normais).

## 3. Comparação entre os modelos

### 3.1 Avaliação inicial: conjunto de teste com limiar de 0,5

Modelos com hiperparâmetros fixos. Métricas da classe Fraude:

| Modelo | Precisão | Recall | F1 | Falsos positivos | Fraudes não detectadas | AUC-ROC | PR-AUC |
|---|---|---|---|---|---|---|---|
| Regressão Logística | 0,3455 | 0,8311 | 0,4881 | 233 | 25 | 0,9627 | 0,7201 |
| Random Forest | 0,9062 | 0,7838 | 0,8406 | 12 | 32 | 0,9639 | 0,8256 |
| XGBoost | 0,8357 | 0,7905 | 0,8125 | 23 | 31 | 0,9760 | 0,8202 |

- A **Regressão Logística** teve o maior recall, mas com precisão baixa (233 falsos positivos).
- O **Random Forest** apresentou o melhor F1 e a maior PR-AUC, com apenas 12 falsos positivos.
- O **XGBoost** teve a maior AUC-ROC e desempenho próximo ao do Random Forest.

### 3.2 Ajuste de hiperparâmetros: validação cruzada

Busca em grade (`GridSearchCV`) com validação cruzada estratificada de 3 divisões sobre o treino, selecionando pela PR-AUC. O recall é calculado com limiar de 0,3.

| Modelo | Melhores hiperparâmetros | Recall | PR-AUC |
|---|---|---|---|
| Regressão Logística | `C=0.1`, `class_weight=None` | 0,8866 | 0,7830 |
| Random Forest | `max_depth=20`, `min_samples_leaf=5`, `n_estimators=100`, `class_weight='balanced_subsample'` | 0,8605 | 0,8424 |
| XGBoost | `max_depth=3`, `learning_rate=0.1`, `n_estimators=200` | 0,8692 | 0,8496 |

O **XGBoost** obteve a maior PR-AUC, com pequena vantagem sobre o **Random Forest**. A diferença não basta para afirmar superioridade clara. A Regressão Logística ficou como *baseline*.

## 4. Limiar de decisão e o que o SHAP mostrou

### Limiar de decisão

Na busca em grade, o recall foi medido com limiar de 0,3 em vez de 0,5, o que torna a classificação mais sensível à classe Fraude. A escolha dos hiperparâmetros usa a PR-AUC, que não depende do limiar.

### Interpretabilidade com SHAP

O SHAP foi aplicado ao Random Forest otimizado, usando as 148 fraudes do teste e uma amostra de 2.000 transações normais.

- `V14` é a variável mais importante, tanto na importância nativa do Random Forest (20,2%) quanto no SHAP. No SHAP, `V12` e `V4` vêm em seguida.
- Valores baixos de `V14`, `V12`, `V10`, `V3` e `V17` aumentam o risco de fraude.
- Em `V4` e `V11`, são os valores altos que aumentam o risco.
- Como as variáveis são anonimizadas, o SHAP mostra *quais* componentes pesam e em *qual direção*, mas não permite atribuir a eles um significado de negócio.

## 5. O que mudei em relação ao que a Expert fez (Bootcamp "Bradesco - Agentes de IA do Zero a Prática" - Digital Innovation One)

- **Balanceamento com SMOTE.** Gerei exemplos sintéticos da classe fraude somente nos dados de treino.
- **Ajuste de hiperparâmetros com validação cruzada.** Apliquei `GridSearchCV` com validação cruzada estratificada em pipelines para os três algoritmos, selecionando pela PR-AUC.


## Como executar

```bash
pip install pandas numpy scikit-learn imbalanced-learn xgboost shap matplotlib jupyter
jupyter notebook detector_fraudes.ipynb
```

A base é carregada diretamente de `https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv`.
