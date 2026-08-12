# Detecção de Fraude em Cartão de Crédito

Projeto de classificação para identificar transações fraudulentas em dados de cartão de crédito, feito como exercício de um curso da DIO.

## Dataset

- Fonte: `http://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv`
- 31 colunas: `Time`, `Amount`, `V1` a `V28` (variáveis anonimizadas via PCA) e `Class` (0 = normal, 1 = fraude)
- Distribuição das classes: **99,83% transações normais** e **0,17% fraude** — dataset extremamente desbalanceado

## Etapas do pipeline

1. Carregamento e análise exploratória (distribuição de classes)
2. Engenharia de features: criação da coluna `amountlog` (log de `Amount`)
3. Escalonamento de `Amount` e `Time` com `StandardScaler`, ajustado somente nos dados de treino (após o `train_test_split`, para evitar vazamento de dados)
4. Separação treino/teste (70/30, `random_state=42`)
5. Treinamento e avaliação de múltiplos modelos (ver tabela abaixo)
6. Balanceamento de classes testado com under-sampling e SMOTE
7. Ajuste de limiar de decisão (threshold) na Regressão Logística
8. Otimização de hiperparâmetros do XGBoost com `GridSearchCV`
9. Interpretabilidade com SHAP e gráfico de importância de variáveis

## Modelos testados e resultados

| Modelo | Precision | Recall | F1-score |
|---|---|---|---|
| XGBoost (scale_pos_weight) | 0.94 | 0.85 | 0.90 |
| XGBoost (GridSearchCV tuned) | 0.91 | 0.85 | 0.88 |
| Random Forest (class_weight) | 0.86 | 0.85 | 0.85 |
| Logistic Regression (threshold 0.3) | 0.83 | 0.70 | 0.76 |
| Logistic Regression (baseline) | 0.87 | 0.62 | 0.73 |
| Logistic Regression (pipeline, sem vazamento) | 0.87 | 0.63 | 0.73 |
| Logistic Regression (SMOTE) | 0.06 | 0.93 | 0.11 |
| Logistic Regression (under-sampling) | 0.04 | 0.93 | 0.07 |

Métricas calculadas na classe de fraude (Class 1), com `classification_report` do scikit-learn. O modelo com melhor equilíbrio geral foi o **XGBoost com `scale_pos_weight=10`**.

## Principais aprendizados

- Em datasets muito desbalanceados, **accuracy não é uma métrica confiável** — precision, recall e F1 (focados na classe minoritária) contam a história real.
- Balanceamento bruto (under-sampling e SMOTE, levando a classe a 50/50) aumentou bastante o recall, mas destruiu a precisão — o modelo passou a gerar muitos falsos alarmes. Ajustar o peso do erro durante o treino (`class_weight`, `scale_pos_weight`) funcionou melhor do que distorcer a proporção real dos dados.
- O `GridSearchCV` só encontra o melhor resultado dentro do espaço de busca definido — o XGBoost "otimizado" ficou levemente pior que o original porque o grid não incluía o valor de `max_depth` que já estava funcionando bem.
- Precision e recall variam conforme o limiar (threshold) de decisão escolhido, não são fixos por modelo.
- Importância de variáveis pode mudar bastante entre uma visão global (`feature_importances_`, agregada em todo o dataset) e uma explicação local (SHAP para uma transação específica).

## Tecnologias usadas

Python, pandas, numpy, scikit-learn, XGBoost, imbalanced-learn, SHAP, matplotlib.

Criado por Suzi Terruya para o bootcamp da DIO, Bradesco - GenAI, Dados & Cyber