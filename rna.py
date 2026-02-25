import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
# Importa função para separar dados deTreino e Teste
from sklearn.model_selection import train_test_split

# Gráficos para ter fundo branco e linhas de grade para poder ver de forma mais exata as interações
sns.set_style("whitegrid")

# -----------------------------------------------------------------
# 1.Carregamento e preparação dos dados
print("--- 1. Carregando Dados ---")

# Leitura o arquivo CSV
df = pd.read_csv('Dados_Leitura.csv', sep=';')
df = df.dropna() # Só pra remover as linhas vazias para não quebrar a matemática (fica aparecendo NaN)
print(f"Dados carregados com sucesso! Total de linhas originais: {len(df)}")

# Lista com os nomes das colunas que serão as entradas (X) da rede
entradas = ['Luminosidade_X7', 'Hora_Normalizada_X8', 'DiaSemana_Normalizado_X9']
# Nome da coluna que será a SAÍDA (Y) da rede
saida = 'Sensor_Sala_Intensidade'

# -----------------------------------------------------------------
# 2. Análise Estatística (EDA)
print("\n--- 2. Análise Exploratória de Dados (EDA) ---")

# a. Mostra média, desvio padrão, mínimo e máximo de cada coluna
print("Tabela de Estatística Descritiva:")
display(df[entradas + [saida]].describe())
print("-" * 50)

# b. Matriz de correlações
plt.figure(figsize=(8, 6))
sns.heatmap(df[entradas + [saida]].corr(), annot=True, cmap='coolwarm', fmt=".2f", vmin=-1, vmax=1)
plt.title("Matriz de Correlação de Pearson")
plt.show()

# c. Criação do Gráfico de Pares para ver relações cruzadas e distribuições
print("Gerando o gráfico de pares...")
sns.pairplot(df[entradas + [saida]], diag_kind='kde', corner=True, plot_kws={'alpha':0.5})# diag_kind='kde' pra desenhar a curva de densidade na diagonal
plt.suptitle("Gráfico de Pares", y=1.02)
plt.show()

# d. Os histogramas com linhas de média e desvio padrão
fig, axes = plt.subplots(1, 4, figsize=(20, 5)) # Cria 4 gráficos lado a lado
fig.suptitle('Análise de Densidade e Distribuição')

# Loop para desenhar cada variável
for i, col in enumerate(entradas + [saida]):
    ax = axes[i] # Pega o gráfico atual
    # Desenha o histograma azul com a curva suave (KDE)
    if col in ['Hora_Normalizada_X8', 'DiaSemana_Normalizado_X9']:
        sns.histplot(df[col], bins=96, ax=ax, stat="count", kde=False)
    else:
        sns.histplot(df[col], kde=True, ax=ax, stat="density")

    # Calcula a média e o desvio padrão matemáticos
    mean_val = df[col].mean()
    std_val = df[col].std()

    ax.axvline(mean_val, color='red', linestyle='--', label=f'Média: {mean_val:.2f}')
    ax.axvline(mean_val + std_val, color='green', linestyle=':', label='+1 Std')
    ax.axvline(mean_val - std_val, color='green', linestyle=':', label='-1 Std')

    ax.set_title(f'Distr.: {col}')
    ax.legend(fontsize='small') #só uma legenda
plt.tight_layout() # Ajusta os espaçamentos para não "encavalar"
plt.show()

# e. Boxplots para ver outliers
plt.figure(figsize=(12, 5))
plt.suptitle("Boxplots: Verificação de Outliers")
# Transforma os dados para formato longo (foinecessário para o seaborn desenhar lado a lado)
df_mesclado = df[entradas + [saida]].melt(var_name='Variável', value_name='Valor Normalizado')
sns.boxplot(x='Variável', y='Valor Normalizado', data=df_mesclado, palette="Set2")
plt.show()

# -----------------------------------------------------------------
# 3. PREPARAÇÃO DOS VETORES
# Extrai apenas os valores numéricos das colunas de entrada (Matriz X)
X = df[entradas].values
# Extrai os valores da saída e faz reshape(-1, 1) para garantir que seja uma COLUNA vertical e não uma lista deitada
y = df[saida].values.reshape(-1, 1)

# Dividimos os dados: 80% para o treino e 20% para a prova final
X_treino, X_teste, y_treino, y_teste = train_test_split(X, y, test_size=0.2, random_state=42)# random_state=42 garante que a divisão seja sempre igual

# -----------------------------------------------------------------
# 4. CLASSE DA REDE NEURAL
class MLP:
    # Função para criar a rede
    def __init__(self, input_size, hidden1_size, hidden2_size, output_size):
        # Semente aleatória para garantir que os pesos comecem sempre iguais nos testes
        np.random.seed(42)

        # - INICIALIZAÇÃO DOS PESOS (W) E BIASES (b)
        # Multiplicamos por 0.1 para que os números comecem pequenos (perto de zero).
        # Se começarem grandes, a rede "satura" e não aprende.

        # Camada 1: Conecta a Entrada (3) à Oculta 1 (16)
        self.W1 = np.random.randn(input_size, hidden1_size) * 0.1
        self.b1 = np.zeros((1, hidden1_size)) # Bias começa zerado

        # Camada 2: Conecta Oculta 1 (16) à Oculta 2 (8)
        self.W2 = np.random.randn(hidden1_size, hidden2_size) * 0.1
        self.b2 = np.zeros((1, hidden2_size))

        # Camada 3: Conecta Oculta 2 (8) à Saída (1)
        self.W3 = np.random.randn(hidden2_size, output_size) * 0.1
        self.b3 = np.zeros((1, output_size))

    # Função de Ativação ReLU (Rectified Linear Unit)
    def relu(self, x):
        return np.maximum(0, x)

    # Derivada da ReLU usada no backpropagation
    # Se x > 0, a derivada é 1 (passa o gradiente).
    # Se x <= 0, a derivada é 0 (para bloquear o gradiente).
    def relu_derivada(self, x):
        return np.where(x > 0, 1.0, 0.0)

    # Propagação direta
    # Previsão da rede da entrada pra saída (ela vai "chutar" um valor inicialmente)
    def prop_direta(self, X):

        # 1. Entrada para Camada Oculta 1
        # Multiplicação de Matriz: Entrada * Pesos1 + Bias1
        self.z1 = np.dot(X, self.W1) + self.b1
        # Aplica ReLU
        self.a1 = self.relu(self.z1)

        # 2. Oculta 1 para Camada Oculta 2
        # Pega a saída anterior (a1) * Pesos2 + Bias2
        self.z2 = np.dot(self.a1, self.W2) + self.b2
        # Aplica ReLU
        self.a2 = self.relu(self.z2)

        # 3. Oculta 2 para Camada de Saída
        # Pega a saída anterior (a2) * Pesos3 + Bias3
        self.z3 = np.dot(self.a2, self.W3) + self.b3
        # Aqui nós usamos ativação linear (f(x)=x), o valor sai puro.
        # Ideal para regressão (nosso caso é prever intensidade de 0 a 1).
        self.output = self.z3

        return self.output

    # Backprop
    # Para inferência dos erros e correção ods pesos (fizemos em 5 passos)
    def backprop(self, X, y, alpha):
        # m é o número total de exemplos no lote
        m = X.shape[0]

        # 1. Calcula o Erro na Saída
        # Derivada do MSE simplificada (previsão - desejada) (2 entrou na taxa de aprendizagem)
        delta_3 = (self.output - y)

        # 2. Gradientes da Camada 3 (A última)
        # Quanto o Peso W3 contribuiu para o erro? (Regra da Cadeia)
        dW3 = np.dot(self.a2.T, delta_3) / m
        # Quanto o Bias b3 contribuiu? (Soma dos erros da coluna)
        db3 = np.sum(delta_3, axis=0, keepdims=True) / m

        # 3. Propaga o erro de volta para a Camada 2
        # Erro que volta = delta_3 * pesos W3 transpostos
        erro_2 = np.dot(delta_3, self.W3.T)
        # Multiplica pela derivada da ReLU (se o neurônio estava desligado, ele não aprende)
        delta_2 = erro_2 * self.relu_derivada(self.z2)

        # Gradientes da Camada 2
        dW2 = np.dot(self.a1.T, delta_2) / m
        db2 = np.sum(delta_2, axis=0, keepdims=True) / m

        # 4. Propaga o erro de volta para a Camada 1
        erro_1 = np.dot(delta_2, self.W2.T)
        delta_1 = erro_1 * self.relu_derivada(self.z1)

        # Gradientes da Camada 1
        dW1 = np.dot(X.T, delta_1) / m
        db1 = np.sum(delta_1, axis=0, keepdims=True) / m

        # 5. Atualização de pesos (GD)
        #Peso_Novo = Peso_Velho - (alpha * Gradiente)
        self.W3 -= alpha * dW3
        self.b3 -= alpha * db3

        self.W2 -= alpha * dW2
        self.b2 -= alpha * db2

        self.W1 -= alpha * dW1
        self.b1 -= alpha * db1

        # Retorna o Erro Quadrático Médio (MSE, que é nossa função custo) para desenhar o gráfico depois
        return np.mean((y - self.output) ** 2)

# ---------------------------------------------------------
# 5. Treinamento
# A arquitetura da nossa rede é essa
rede = MLP(input_size=3, hidden1_size=16, hidden2_size=8, output_size=1)

# Definições de Hiperparâmetros
epocas = 5000
alpha = 0.05

# Listas para guardar o histórico e desenhar o gráfico de evolução
lista_erro_treino = []
lista_erro_teste = []

print(f"\n--- Iniciando Treinamento ---")
print("Algoritmo do Gradiente Descendente")
print("Cálculo:")

# Loop principal de treino
for i in range(epocas):
    # a. Aplicação da formula de propagação direta
    rede.prop_direta(X_treino)

    # b Aplicação do backprop (rede mede o erro e se ajusta sozinha)
    erro_treino = rede.backprop(X_treino, y_treino, alpha)
    # armazena o erro na lista
    lista_erro_treino.append(erro_treino)

    # c. Validação, só para monitorar, sem aprender
    # Fazemos um prop_direta manual nos dados de teste para ver se a rede está boa mesmo (Não chamamos backprop aqui, pois não treina no teste)
    z1_teste = np.dot(X_teste, rede.W1) + rede.b1 # z = (X * w) + b
    a1_teste = np.maximum(0, z1_teste) # função de ativação da camada oculta 1 (np.maximum(0, z1_teste) pq é RELU)
    z2_teste = np.dot(a1_teste, rede.W2) + rede.b2
    a2_teste = np.maximum(0, z2_teste) # Também RELU, mesma lógica
    z3_teste = np.dot(a2_teste, rede.W3) + rede.b3
    output_teste = z3_teste

    # Calcula o erro no teste
    erro_teste = np.mean((y_teste - output_teste) ** 2)
    lista_erro_teste.append(erro_teste)

    # A cada 100 épocas, vai colocar o status na tela
    if (i + 1) % 500 == 0:
        print(f"Época {i+1}/{epocas} | Erro Treino (MSE): {erro_treino:.5f} | Erro Teste: {erro_teste:.5f}")

# -----------------------------------------------------------------
# 6. Resultados e teste/validacao nos dados separados
print("\n--- TESTE AUTOMATICO ---")

# Forward nos dados de teste
y_direta_teste = rede.prop_direta(X_teste)

# Erro MSE de teste
erro_teste = np.mean((y_direta_teste - y_teste)**2)
print(f"Erro de teste (MSE).......: {erro_teste:.5f}")

# Porcentagem média de erro absoluto
erro_abs = np.mean(np.abs(y_direta_teste - y_teste))
print(f"Erro absoluto medio.......: {erro_abs:.5f}")

# Plotagem de gráfico de convergência
plt.figure(figsize=(8, 4))
plt.plot(lista_erro_treino, label='Erro Treino (Custo J)')
plt.plot(lista_erro_teste, label='Erro Teste')
plt.title('Convergência: Rede Neural')
plt.xlabel('Épocas')
plt.ylabel('Erro Quadrático Médio (MSE)')
plt.legend()
plt.show()

# -----------------------------------------------------------------
# 7. Interação do usuário
print("\n--- TESTE INTERATIVO DO USUÁRIO ---")

try:
    # 1. Coleta e LIMITADOR da Luminosidade
    lum_real = float(input("Luminosidade (0–100%): "))
    # Trava de segurança
    if lum_real < 0:
        print(" Aviso: Valor negativo! Ajustando para 0%.")
        lum_real = 0.0
    elif lum_real > 100:
        print(" Aviso: Valor acima de 100%! Ajustando para 100%.")
        lum_real = 100.0

    # 2. Coleta e LIMITADOR da Hora
    hora_real = float(input("Hora (0–23h).........: "))
    # Trava de segurança
    if hora_real < 0:
        print(" Aviso: Hora negativa! Ajustando para 0h.")
        hora_real = 0.0
    elif hora_real >= 24:
        print(" Aviso: Hora inválida! Ajustando para 23h.")
        hora_real = 23.0

    # 3. Coleta e LIMITADOR do Dia
    dia_real = float(input("Dia (0=Seg...6=Dom)..: "))
    # Trava de segurança
    if dia_real < 0:
        print(" Aviso: Dia negativo! Ajustando para 0 (Segunda).")
        dia_real = 0.0
    elif dia_real > 6:
        print(" Aviso: Dia inválido! Ajustando para 6 (Domingo).")
        dia_real = 6.0

    # Normaliza os valores (divide para ficar entre 0 e 1, igual ao treino)
    lum_norm = lum_real / 100.0
    hora_norm = hora_real / 24.0
    dia_norm = dia_real / 6.0

    # Vetor de entrada (1,3)
    entrada_usuario = np.array([[lum_norm, hora_norm, dia_norm]])
    # Predição
    saida_bruta = rede.prop_direta(entrada_usuario)[0][0]
    # Correção de segurança para saída ficar entre 0 e 1 (já que não usamos sigmoid)
    saida_linear = np.clip(saida_bruta, 0.0, 1.0)

    # Mostra o resultado técnico
    print("\n--- RESULTADO ---")
    print(f"Entrada Normalizada.......: [{lum_norm:.3f}, {hora_norm:.3f}, {dia_norm:.3f}]")
    print(f"Saída bruta da rede.......: {saida_bruta:.4f}")
    print(f"Saída ajustada (0 a 1)....: {saida_linear:.4f}")

    # Traduz o número para uma mensagem de status
    if saida_linear < 0.3:
        print("Status: * LUZ BAIXA/APAGADO")
    elif saida_linear > 0.8:
        print("Status: *** LUZ ALTA")
    else:
        print(f"Status: ** LUZ MÉDIA ({saida_linear*100:.0f}%)")

# Tratamento de erros caso o usuário digite texto
except ValueError:
    print("Erro: Digite apenas números válidos.")
except KeyboardInterrupt:
    print("\nPrograma encerrado.")
