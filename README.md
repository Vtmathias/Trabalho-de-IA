#BLOCO 1: CRIAÇÃO E EXPLORAÇÃO DOS DADOS
1 import pandas as pd
2 import numpy as np
3
4 # Criao do DataFrame de exemplo
5 data = {
6 ’ID_Registro’: [101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 103],
7 ’HorasDeOperacao’: [1250, 2300, 1500, 1800, 3100, 800, 1550, 2700, 1900,
8 2100, 1500],
9 ’TemperaturaMotorC’: [85.5, 92.1, 88.0, 90.5, 98.7, 75.0, 88.5, 95.0,
10 250.0, 91.2, 88.0],
11 ’VibracaoHz’: [15.2, 21.0, 18.5, 19.1, 25.5, 12.0, 18.6, 23.1, 20.0,
12 19.8, 18.5],
13 ’PressaoOleoBar’: [4.5, 4.2, 4.6, 4.4, np.nan, 4.9, 4.5, 4.1, 4.3,
14 np.nan, 4.6],
15 ’TipoMissao’: [’Patrulha’, ’Exerccio’, ’Logstica’, ’Patrulha’,
16 ’Exerccio’, ’Patrulha’, ’Logstica’, ’Exerccio’, ’Patrulha’, ’Logstica’,
17 ’Logstica’],
18 ’CondicaoMar’: [’Calmo’, ’Agitado’, ’Moderado’, ’Moderado’, ’Agitado’,
19 ’Calmo’, ’Moderado’, ’Agitado’, ’Calmo’, ’Moderado’, ’Moderado’],
20 ’StatusAlvo’: [’Normal’, ’Alerta’, ’Normal’, ’Normal’, ’Falha’, ’Normal’,
21 ’Normal’, ’Alerta’, ’Falha’, ’Alerta’, ’Normal’]
22 }
23
24 df_naval = pd.DataFrame(data)
25
26 print("Dados Originais:")
27 print(df_naval)
28 print("\nContagem de valores ausentes por coluna:")
29 print(df_naval.isnull().sum())

#BLOCO 2: TRATAMENTO DE VALORES AUSENTES
1 # 2. Tratar valores ausentes: Preencher com a mdia da coluna
2 media_pressao = df_naval[’PressaoOleoBar’].mean()
3 df_naval[’PressaoOleoBar’].fillna(media_pressao, inplace=True)
4
5 print("\nValores ausentes aps preenchimento:")
6 print(df_naval.isnull().sum())
2° QUESTÃO: Explique o que este bloco faz:

#BLOCO 3: IDENTIFICAÇÃO E TRATAMENTO DE OUTLIER DE TEMPERATURA
1 print("\nDataFrame antes do tratamento do outlier de
2 temperatura com Desvio Padro:")
3 print(df_naval[[’ID_Registro’, ’TemperaturaMotorC’,]])
4 media_temp = df_naval[’TemperaturaMotorC’].mean()
5 std_temp = df_naval[’TemperaturaMotorC’].std()
6
7 # 2. Definir os limites (vamos usar 1 desvios padro)
8 limite_superior_std = media_temp + std_temp
9 limite_inferior_std = media_temp - std_temp
10
11 print(f"\nMdia da Temperatura: {media_temp:.2f}C")
12 print(f"Desvio Padro da Temperatura: {std_temp:.2f}C")
13 print(f"Limite Superior para Outliers (1 desvios padro):
14 {limite_superior_std:.2f}C")
15 print(f"Limite Inferior para Outliers (1 desvios padro):
16 {limite_inferior_std:.2f}C")
17
18 # 3. Filtrar os outliers
19 outliers_std = df_naval[(df_naval[’TemperaturaMotorC’] >
limite_superior_std)(df_naval[’TemperaturaMotorC’] < limite_inferior_std)]
20 print("\nOutlier(s) identificado(s) pelo mtodo do desvio padro:")
21 print(outliers_std)
22
23 # 4. Tratar o outlier: substitu-lo pela mdia
24 df_naval[’TemperaturaMotorC_tratada’] = np.where(
25 df_naval[’TemperaturaMotorC’] > limite_superior_std,
26 media_temp,
27 df_naval[’TemperaturaMotorC’]
28 )
29
30 print("\nDataFrame aps tratamento do outlier de temperatura
31 com Desvio Padro:")
32 print(df_naval[[’ID_Registro’, ’TemperaturaMotorC’, ’TemperaturaMotorC_tratada’]])


#BLOCO 4: ANÁLISE DE CORRELAÇÃO ENTRE VARIÁVEIS NUMÉRICAS
1 import seaborn as sns
2 import matplotlib.pyplot as plt
3
4 colunas_numericas = [’HorasDeOperacao’, ’TemperaturaMotorC’,
5 ’VibracaoHz’, ’PressaoOleoBar’]
6
7 df_limpo = df_naval[[’ID_Registro’, ’HorasDeOperacao’,
8 ’TemperaturaMotorC_tratada’, ’VibracaoHz’,
’PressaoOleoBar’]].rename(columns={’TemperaturaMotorC_tratada’:
9 ’TemperaturaMotorC’})
10
11 matriz_correlacao = df_limpo[colunas_numericas].corr()
12 print("\nMatriz de Correlao:")
13 print(matriz_correlacao)
14
15 plt.figure(figsize=(8, 6))
16 sns.heatmap(matriz_correlacao, annot=True, cmap=’coolwarm’, fmt=".2f")
17 plt.title(’Mapa de Calor da Correlao entre Variveis Numricas’)
18 plt.show()

#BLOCO 5: RANDOM FOREST E IMPORTÂNCIA DE CADA ATRIBUTO
1 import pandas as pd
2 import numpy as np
3 import seaborn as sns
4 import matplotlib.pyplot as plt
5 from sklearn.ensemble import RandomForestClassifier
6 from sklearn.preprocessing import LabelEncoder
7
8 # --- PASSO 0: CRIAR E LIMPAR OS DADOS ---
9 data = {
10 ’ID_Registro’: [101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 103],
11 ...
12 }
13 df_naval = pd.DataFrame(data)
14
15 # Limpeza: Duplicatas, NaNs e Outliers
16 df_naval.drop_duplicates(inplace=True)
17 df_naval[’PressaoOleoBar’].fillna(df_naval[’PressaoOleoBar’].mean(), inplace=True)
18 mediana_temp = df_naval.loc[df_naval[’TemperaturaMotorC’] < 200,
19 ’TemperaturaMotorC’].median()
20 df_naval[’TemperaturaMotorC’] = np.where(df_naval[’TemperaturaMotorC’] > 200,
21 mediana_temp, df_naval[’TemperaturaMotorC’])
22
23 # --- PASSO 1: TRANSFORMAR DADOS CATEGRICOS ---
24 mapa_condicao_mar = {’Calmo’: 0, ’Moderado’: 1, ’Agitado’: 2}
25 df_naval[’CondicaoMar_Ordinal’] = df_naval[’CondicaoMar’].map(mapa_condicao_mar)
26 df_naval = pd.get_dummies(df_naval, columns=[’TipoMissao’], prefix=’Missao’)
27
28 # --- PASSO 2: PREPARAR DADOS PARA O MODELO DE IMPORTNCIA ---
29 df_para_modelo = df_naval.copy()
30 features_finais = [
31 ’HorasDeOperacao’,
32 ’TemperaturaMotorC’,
33 ’VibracaoHz’,
34 ’PressaoOleoBar’,
35 ’CondicaoMar_Ordinal’,
36 ’Missao_Exerccio’,
37 ’Missao_Logstica’,
38 ’Missao_Patrulha’
39 ]
40 X = df_para_modelo[features_finais]
41 le = LabelEncoder()
42 y = le.fit_transform(df_para_modelo[’StatusAlvo’])
43
44 # --- PASSO 3: TREINAR O MODELO E MOSTRAR A IMPORTNCIA ---
45 modelo_rf = RandomForestClassifier(n_estimators=100, random_state=42)
46 modelo_rf.fit(X, y)
47
48 importancias = modelo_rf.feature_importances_
49 nomes_atributos = X.columns
50
51 feature_importance_df = pd.DataFrame({’Atributo’: nomes_atributos, ’Importancia’: importancias})
52 feature_importance_df = feature_importance_df.sort_values(by=’Importancia’, ascending=False)
53
54 print("\nImportncia dos Atributos segundo o RandomForest:")
55 print(feature_importance_df)
56
57 plt.figure(figsize=(10, 6))
58 sns.barplot(x=’Importancia’, y=’Atributo’, data=feature_importance_df)
59 plt.title(’Importncia de Cada Atributo para Prever o Status do Motor’)
60 plt.show()

#BLOCO 6: MODELO SVM (SUPPORT VECTOR MACHINE) E COMPARAÇÃO COM E SEM LIMPEZA
DE DADOS
1 import pandas as pd
2 import numpy as np
3 import seaborn as sns
4 import matplotlib.pyplot as plt
5 from sklearn.model_selection import train_test_split
6 from sklearn.svm import SVC
7 from sklearn.metrics import confusion_matrix
8 from sklearn.preprocessing import LabelEncoder, StandardScaler
9
10 # --- 1. MODELO COM DADOS "SUJOS" ---
11
12 # Recriar o DataFrame Original ("Sujo")
13 data_sujo = {
14 ’ID_Registro’: [101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 103],
15 ...
16 }
17 df_sujo = pd.DataFrame(data_sujo)
18
19 # Preparao MNIMA
20 df_sujo[’PressaoOleoBar’].fillna(0, inplace=True)
21 df_sujo_encoded = pd.get_dummies(df_sujo, columns=[’TipoMissao’, ’CondicaoMar’])
22 X_sujo = df_sujo_encoded.drop(columns=[’ID_Registro’, ’StatusAlvo’])
23 le = LabelEncoder()
24 y_sujo = le.fit_transform(df_sujo_encoded[’StatusAlvo’])
25
26 X_train_sujo, X_test_sujo, y_train_sujo, y_test_sujo = train_test_split(
27 X_sujo, y_sujo, test_size=0.3, random_state=1)
28
29 svm_sujo = SVC(kernel=’linear’, random_state=42)
30 svm_sujo.fit(X_train_sujo, y_train_sujo)
31 y_pred_sujo = svm_sujo.predict(X_test_sujo)
32 cm_sujo = confusion_matrix(y_test_sujo, y_pred_sujo, labels=le.transform(le.classes_))
33
34 # --- 2. MODELO COM DADOS "LIMPOS" ---
35 df_limpo = pd.DataFrame(data_sujo).drop_duplicates().reset_index(drop=True)
36 df_limpo[’PressaoOleoBar’].fillna(df_limpo[’PressaoOleoBar’].mean(), inplace=True)
37 mediana_temp = df_limpo.loc[df_limpo[’TemperaturaMotorC’] < 200,
38 ’TemperaturaMotorC’].median()
39 df_limpo[’TemperaturaMotorC’] = np.where(df_limpo[’TemperaturaMotorC’] >
40 200, mediana_temp, df_limpo[’TemperaturaMotorC’])
41 mapa_condicao_mar = {’Calmo’: 0, ’Moderado’: 1, ’Agitado’: 2}
42 df_limpo[’CondicaoMar_Ordinal’] = df_limpo[’CondicaoMar’].map(mapa_condicao_mar)
43 df_limpo = pd.get_dummies(df_limpo, columns=[’TipoMissao’], prefix=’Missao’)
44
45 features_finais = [’HorasDeOperacao’, ’TemperaturaMotorC’, ’VibracaoHz’,
46 ’PressaoOleoBar’, ’CondicaoMar_Ordinal’, ’Missao_Exerccio’, ’Missao_Logstica’,
47 ’Missao_Patrulha’]
48 X_limpo = df_limpo[features_finais]
49 y_limpo = le.transform(df_limpo[’StatusAlvo’])
50
51 X_train_limpo, X_test_limpo, y_train_limpo, y_test_limpo = train_test_split(
52 X_limpo, y_limpo, test_size=0.3, random_state=1)
53 scaler = StandardScaler()
54 X_train_scaled = scaler.fit_transform(X_train_limpo)
55 X_test_scaled = scaler.transform(X_test_limpo)
56
57 svm_limpo = SVC(kernel=’linear’, random_state=42)
58 svm_limpo.fit(X_train_scaled, y_train_limpo)
59 y_pred_limpo = svm_limpo.predict(X_test_scaled)
60 cm_limpo = confusion_matrix(y_test_limpo, y_pred_limpo, labels=le.transform(le.classes_))
61
62 # --- 3. PLOTAR A COMPARAO VISUAL ---
63 fig, axes = plt.subplots(1, 2, figsize=(14, 6))
64 labels = le.classes_
65 sns.heatmap(cm_sujo, annot=True, fmt=’g’, cmap=’Blues’, ax=axes[0], xticklabels=labels,
yticklabels=labels)
66 axes[0].set_title(’Modelo com Dados Sujos’, fontsize=14)
67 axes[0].set_xlabel(’Previsto’)
68 axes[0].set_ylabel(’Verdadeiro’)
69
70 sns.heatmap(cm_limpo, annot=True, fmt=’g’, cmap=’Greens’, ax=axes[1], xticklabels=labels,
yticklabels=labels)
71 axes[1].set_title(’Modelo com Dados Limpos e Padronizados’, fontsize=14)
72 axes[1].set_xlabel(’Previsto’)
73 axes[1].set_ylabel(’Verdadeiro’)
74
75 plt.suptitle(’Comparao da Matriz de Confuso (SVM) - Cenrio Realista’, fontsize=16)
76 plt.tight_layout(rect=[0, 0.03, 1, 0.95])
77 plt.show()



