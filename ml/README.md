# Detecção de Fraudes em Transações Bancárias — Equipe 05

Pipeline de Ciência de Dados e Machine Learning desenvolvido para limpeza, análise exploratória, validação cruzada, comparação de modelos e exportação de um classificador capaz de identificar transações bancárias fraudulentas em tempo real.

## Estrutura do Projeto

- `transacoes_equipe_01.csv`: Base de dados original utilizada na análise e no treinamento (1.299 registros e 15 variáveis).
- `notebook_equipe_05.ipynb`: Notebook completo contendo todas as 5 etapas do pipeline, desde o saneamento até a inferência em produção.
- `modelo_fraude.joblib`: Modelo final (`RandomForestClassifier`) treinado com 100% da base limpa.
- `colunas.joblib`: Lista ordenada das 27 features geradas após o pré-processamento (`get_dummies`), garantindo a estrutura exata na inferência.

## Resumo das Etapas e Descobertas

### 1. Limpeza e Tratamento de Dados
A base original possuía **1.299 registros** e **15 colunas**. Durante o diagnóstico e saneamento, foram removidos **20 registros inconsistentes**, restando **1.279 transações válidas**:
- Padronização de texto (`.strip().lower()`) na coluna `modalidade` (corrigindo 17 variações de grafia do Pix).
- Remoção de **7 linhas duplicadas**.
- Remoção de **9 linhas** com `valor` nulo e preenchimento de **9 registros** com `categoria` ausente como `"nao_informado"`.
- Remoção de **2 registros** com valores negativos e **2 registros** com idades inválidas (`0` e `212` anos).
- Preenchimento de `idade_conta_destino_dias` com `-1` nos 488 registros de depósito e saque (onde não há conta de destino).

### 2. Análise Exploratória e Padrão do Golpe
A taxa geral de fraude na base limpa é de **4,07%**. Ao extrair a variável `hora` a partir de `data_hora`, identificou-se o padrão principal de ataque:
- **Horário crítico:** Entre **00h e 03h**, a taxa de fraude sobe para **48%**, contra **1%** no restante do dia.
- **Meio de transferência:** As fraudes concentram-se em transferências via **Pix (7%)** e **TED (5%)**, enquanto saques e depósitos têm risco praticamente nulo.
- **Padrão combinado:** Transferências (Pix ou TED) realizadas na madrugada (**00h–03h**) apresentam **63% de taxa de fraude**.

### 3. Baseline e Primeiro Modelo
Os dados foram divididos em **70% treino** e **30% teste** (`stratify=y`, `random_state=42`) com **27 features** após codificação categórica:
- **Baseline (`DummyClassifier`):** Acurácia de **95,8%**, porém **0% de recall** (não detecta nenhuma fraude).
- **Árvore de Decisão (`DecisionTreeClassifier`, `max_depth=4`):** Acurácia de **98,2%**, **80% de precisão** e **75% de recall** na classe fraude (detectando 12 de 16 fraudes no conjunto de teste), sem sinais de overfitting (99,3% no treino vs. 98,2% no teste). Além do horário da madrugada, a árvore revelou um segundo padrão de risco ligado ao alto volume de transações em 24h (acima de 14 operações).

### 4. Validação Cruzada e Escolha do Modelo
Utilizando validação cruzada estratificada com 5 divisões (`StratifiedKFold`, `n_splits=5`, `random_state=42`), foram avaliados o impacto da engenharia de features e o desempenho comparativo entre algoritmos:
- **Impacto da variável `hora`:** Na Árvore de Decisão, a remoção da coluna `hora` faz o recall médio cair de **70,91%** para **27,27%**, comprovando que o horário é determinante para capturar o padrão do golpe.
- **Comparação de modelos:**
  - **Árvore de Decisão (`max_depth=4`):** Precisão média de **85,24%** e Recall médio de **70,91%**.
  - **Random Forest (`RandomForestClassifier`):** Precisão média de **97,50%** e Recall médio de **67,27%**.
- **Modelo escolhido:** O **Random Forest** foi selecionado para produção por atingir **97,50% de precisão**, minimizando bloqueios indevidos de clientes legítimos sem comprometer a capacidade de detecção.

### 5. Exportação e Inferência em Tempo Real (`prever`)
O modelo final (`RandomForestClassifier`) foi treinado com 100% da base limpa (1.279 registros) e serializado com `joblib`. A função `prever(transacao)` replica o pré-processamento do treino, alinha as 27 colunas com `.reindex(columns=colunas, fill_value=0)` e retorna a classificação (`suspeita: True/False` com limiar `>= 0.5`) e a probabilidade de fraude:
- **Transação Normal (Pix de R$ 120,00 às 14h20):** `{'suspeita': False, 'probabilidade': 0.0}`
- **Transação Golpe (Pix de R$ 2.850,00 às 02h45):** `{'suspeita': True, 'probabilidade': 0.79}`

## Como Utilizar o Modelo

```python
import joblib
import pandas as pd

modelo = joblib.load("modelo_fraude.joblib")
colunas = joblib.load("colunas.joblib")

nova_transacao = {
    "data_hora": "2026-08-10 02:45",
    "idade_cliente": 42,
    "tipo_conta": "corrente",
    "tipo_transacao": "transferencia",
    "modalidade": "pix",
    "categoria": "familia",
    "valor": 2850.00,
    "saldo_antes": 3100.00,
    "destino_novo": "nao",
    "idade_conta_destino_dias": 180,
    "transacoes_24h": 4
}

# Executar predição utilizando a função prever() definida no notebook
resultado = prever(nova_transacao)
print(resultado)
