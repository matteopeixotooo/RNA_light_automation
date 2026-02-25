# 💡 RNA_light_automation

Implementação de uma Rede Neural Artificial (MLP) do zero utilizando apenas NumPy para prever a intensidade de iluminação interna com base em variáveis ambientais.

Projeto desenvolvido com foco em aprendizado profundo dos fundamentos matemáticos de redes neurais, sem uso de frameworks prontos como TensorFlow ou PyTorch.

---

## 🎯 Objetivo

Prever a intensidade do sensor de luz interna com base em:

- Luminosidade externa
- Hora do dia
- Dia da semana

O modelo realiza uma tarefa de **regressão**, produzindo valores contínuos entre 0 e 1.

---

## 🧠 Arquitetura da Rede

Rede Neural do tipo **MLP (Multilayer Perceptron)** com:

- Camada de entrada: 3 neurônios
- 1ª camada oculta: 16 neurônios (ReLU)
- 2ª camada oculta: 8 neurônios (ReLU)
- Camada de saída: 1 neurônio (ativação linear)

Treinamento feito com:

- Gradiente Descendente
- Backpropagation manual
- Função de custo: MSE (Erro Quadrático Médio)

---

## 📊 Análise Exploratória (EDA)

O projeto inclui:

- Estatística descritiva
- Matriz de correlação (Heatmap)
- Pairplot
- Histogramas com média e desvio padrão
- Boxplots para detecção de outliers

Bibliotecas utilizadas para análise:

- Pandas
- NumPy
- Matplotlib
- Seaborn

---

## 📁 Estrutura do Repositório
```bash
RNA_light_automation/
│
├── Dados_Leitura.csv # Base de dados
├── rna.py # Implementação completa da MLP + treino + teste
└── README.md
```

---

## ⚙️ Como Executar

1. Clone o repositório:
```bash
git clone https://github.com/matteopeixotooo/RNA\_light\_automation.git
```
2. Instale as dependências:
```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```
3. Execute:
```bash
python rna.py
```


---

## 📈 Resultados

Durante o treinamento, são exibidos:

- Erro de treino (MSE)
- Erro de teste (MSE)
- Gráfico de convergência
- Teste interativo para o usuário inserir valores reais

---

## 🛠 Tecnologias Utilizadas

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn (apenas para divisão treino/teste)

---

## 📚 Motivação
Este projeto foi desenvolvido com foco em:

- Compreensão profunda do funcionamento interno de redes neurais
- Implementação manual de forward pass e backpropagation
- Aplicação prática de cálculo matricial
- Consolidação de fundamentos de Machine Learning

---

## 🚀 Próximos Passos

- Comparar resultados com `sklearn.MLPRegressor`
- Implementar normalização automática com StandardScaler
- Adicionar métricas adicionais (MAE, R²)
- Modularizar o código
- Implementar early stopping

---

## 👨‍💻 Autor

Matteo  
Engineering student transitioning into Web Development, Data Analysis & AI  
Learning Python, Data Analysis & Artificial Intelligence
