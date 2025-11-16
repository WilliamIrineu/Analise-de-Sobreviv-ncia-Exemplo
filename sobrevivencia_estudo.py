



import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from lifelines import KaplanMeierFitter, CoxPHFitter

np.random.seed(42)

# --- 1. Geração dos Dados Simulados ---

N = 1000
idade = np.random.randint(18, 65, N)
plano = np.random.choice(["Mensal", "Trimestral", "Anual"], N, p=[0.6, 0.3, 0.1])
canal = np.random.choice(["Loja", "Online"], N, p=[0.5, 0.5])
valor_pago = np.where(plano == "Mensal", 100,
                  np.where(plano == "Trimestral", 250, 800))

base_hazard = 0.004
hazard = (
    base_hazard
    * np.where(plano == "Mensal", 1.8, np.where(plano == "Trimestral", 1.2, 0.7))
    * np.where(canal == "Online", 1.3, 1.0)
    * (1 + (65 - idade) * 0.005)
)

dias_ativo = np.random.exponential(1 / hazard).astype(int)
limite = 730
churn = (dias_ativo < limite).astype(int)
dias_ativo = np.minimum(dias_ativo, limite)

df = pd.DataFrame({
    "idade": idade,
    "plano": plano,
    "canal": canal,
    "valor_pago": valor_pago,
    "dias_ativo": dias_ativo,
    "churn": churn
})

# --- Kaplan-Meier Geral ---

km_geral = KaplanMeierFitter()
km_geral.fit(df["dias_ativo"], df["churn"])

plt.figure(figsize=(10, 6))
km_geral.plot_survival_function()
plt.savefig("km_geral.png")

prob_ativo_180 = km_geral.survival_function_at_times(180).iloc[0]

t0 = 120
t1 = 210
S_t0 = km_geral.survival_function_at_times(t0).values[0]
S_t1 = km_geral.survival_function_at_times(t1).values[0]
prob_cond_km = 1 - (S_t1 / S_t0)

# --- KM por Canal ---

plt.figure(figsize=(10, 6))
for canal_nome in df["canal"].unique():
    mask = df["canal"] == canal_nome
    KaplanMeierFitter().fit(
        df.loc[mask, "dias_ativo"], df.loc[mask, "churn"], label=canal_nome
    ).plot_survival_function()
plt.savefig("km_por_canal.png")

# --- KM por Plano ---

plt.figure(figsize=(10, 6))
for plano_nome in df["plano"].unique():
    mask = df["plano"] == plano_nome
    KaplanMeierFitter().fit(
        df.loc[mask, "dias_ativo"], df.loc[mask, "churn"], label=plano_nome
    ).plot_survival_function()
plt.savefig("km_por_plano.png")

# --- Cox ---

df_cox = pd.get_dummies(df, columns=["plano", "canal"], drop_first=True)
cox = CoxPHFitter(penalizer=0.1)
cox.fit(df_cox, duration_col="dias_ativo", event_col="churn")

# 2.3 O "Diagnóstico": Tabela de Riscos
cox.print_summary()


# --- Função de Previsão Individual ---

def prever_churn_condicional_cox(cliente_features, t_atual, janela):
    t_futuro = t_atual + janela
    df_feat = cliente_features.to_frame().T if isinstance(cliente_features, pd.Series) else cliente_features
    curva = cox.predict_survival_function(df_feat)
    S_t = curva.loc[t_atual].values[0]
    S_t_f = curva.loc[t_futuro].values[0]
    return 1 - (S_t_f / S_t)

# --- Comparação de Clientes ---

cliente_A = pd.Series({
    "idade": 20,
    "valor_pago": 100,
    "plano_Mensal": True,
    "plano_Trimestral": False,
    "canal_Online": True
})

cliente_B = pd.Series({
    "idade": 60,
    "valor_pago": 800,
    "plano_Mensal": False,
    "plano_Trimestral": False,
    "canal_Online": False
})

t_atual = 120
janela = 90

prob_A = prever_churn_condicional_cox(cliente_A, t_atual, janela)
prob_B = prever_churn_condicional_cox(cliente_B, t_atual, janela)





