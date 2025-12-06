# Modelo final completo (versão definitiva acordada)
# - Sem xG manual direto entrando sozinho: aqui xG é usado como input opcional/obrigatório conforme pedido (médias últimos 5)
# - SoT / Remates médias por jogo (últimos 5) incluídos
# - Elo baseado em pontos últimos 10 jogos
# - H2H inteligente (0/1/2/3 resultados) — se 0/1 ignora; 2 -> 50% peso; 3 -> 100% peso
# - Bivariate Poisson com lambda3 (correlação)
# - Ajuste sigmoide para empates
# - Shrinkage para lambdas altos
# - show_match_result_markets flag para ocultar 1X2
# - Todos os inputs obrigatórios conforme pedido

import math
from itertools import product

# ---------------------------
# Configurações / Flags
# ---------------------------
SHOW_MATCH_RESULT_MARKETS = True  # True => mostra 1X2 e duplas chances; False => oculta (mas calcula internamente)

# Parâmetros internos (podes ajustar se quiseres)
RHO = 0.12           # fração para lambda3 (correlação bivariada)
SIGMOIDE_MAX = 0.08  # teto polimento empates
SHRINK_ALPHA = 0.15  # intensidade shrinkage para lambdas > threshold
SHRINK_THRESHOLD = 2.5
FORM_WEIGHT = 0.35   # 35% peso da forma curta (últimos 5)
H2H_SCALE = 0.08     # escala do impacto H2H (avg_h2h - liga_media) * H2H_SCALE
H2H_CLIP = 0.25      # máximo ajuste H2H em golos
SOT_REM_IMPACT = 0.10 # impacto máximo de SoT/Remates (±10%) como multiplicador
ELO_DIV = 120.0      # divisor para transformar diff de pontos(10) em multiplicador (ajuste moderado)
ELO_CLIP = 0.20      # clip máximo do fator elo (±20%)

# ---------------------------
# Funções básicas
# ---------------------------
def poisson_prob(lmbda, k):
    return (lmbda ** k) * math.exp(-lmbda) / math.factorial(k)

def shrink_lambda(lmbda, threshold=SHRINK_THRESHOLD, alpha=SHRINK_ALPHA):
    if lmbda <= threshold:
        return lmbda
    return lmbda - alpha * (lmbda - threshold)

def bivariate_poisson_joint(i, j, l1, l2, l3):
    s = 0.0
    maxk = min(i, j)
    for k in range(maxk + 1):
        s += poisson_prob(l3, k) * poisson_prob(l1, i - k) * poisson_prob(l2, j - k)
    return s

# ---------------------------
# Matriz bivariada + ajuste sigmoide para empates
# ---------------------------
def gerar_matriz_biv(lambda_home, lambda_away, max_goals=10, rho=RHO, sigmoide_max=SIGMOIDE_MAX):
    lambda_home = max(0.0001, lambda_home)
    lambda_away = max(0.0001, lambda_away)

    lambda3 = rho * min(lambda_home, lambda_away)
    l1 = max(0.0, lambda_home - lambda3)
    l2 = max(0.0, lambda_away - lambda3)

    probs = {}
    d = abs(lambda_home - lambda_away) / max(lambda_home, lambda_away)
    fator_sig = 1 + sigmoide_max / (1 + math.exp(8 * (d - 0.15)))

    for i, j in product(range(max_goals + 1), repeat=2):
        p = bivariate_poisson_joint(i, j, l1, l2, lambda3)
        if i == j:
            p *= fator_sig
        probs[(i, j)] = p

    total = sum(probs.values())
    if total == 0:
        # fallback para independência
        for i, j in list(probs.keys()):
            probs[(i, j)] = poisson_prob(lambda_home, i) * poisson_prob(lambda_away, j)
        total = sum(probs.values())

    for k in probs:
        probs[k] /= total

    return probs

# ---------------------------
# Calcular mercados a partir da matriz
# ---------------------------
def calcular_mercados_da_matriz(probs):
    prob_home = sum(p for (i, j), p in probs.items() if i > j)
    prob_draw = sum(p for (i, j), p in probs.items() if i == j)
    prob_away = sum(p for (i, j), p in probs.items() if i < j)

    prob_1X = prob_home + prob_draw
    prob_12 = prob_home + prob_away
    prob_X2 = prob_draw + prob_away

    prob_over15 = sum(p for (i, j), p in probs.items() if i + j > 1)
    prob_over25 = sum(p for (i, j), p in probs.items() if i + j > 2)
    prob_over35 = sum(p for (i, j), p in probs.items() if i + j > 3)

    prob_btts_yes = sum(p for (i, j), p in probs.items() if i > 0 and j > 0)

    return {
        "1": prob_home,
        "X": prob_draw,
        "2": prob_away,
        "1X": prob_1X,
        "12": prob_12,
        "X2": prob_X2,
        "Over1.5": prob_over15,
        "Under1.5": 1 - prob_over15,
        "Over2.5": prob_over25,
        "Under2.5": 1 - prob_over25,
        "Over3.5": prob_over35,
        "Under3.5": 1 - prob_over35,
        "BTTS_Sim": prob_btts_yes,
        "BTTS_Nao": 1 - prob_btts_yes
    }

def odds_from_prob(prob):
    return round(1.0 / prob, 2) if prob > 0 else None

# ---------------------------
# Forma / inputs auxiliares
# ---------------------------
def ajustar_por_forma_totais(gm_total, gs_total, pontos_total):
    gm_media = gm_total / 5.0
    gs_media = gs_total / 5.0
    forma = (gm_media + gs_media + pontos_total) / 10.0
    return gm_media, gs_media, forma

# ---------------------------
# H2H processing (Opção A simples)
# ---------------------------
def processar_h2h(h2h_input):
    txt = h2h_input.strip()
    if txt == "":
        return 0, 0.0, 0.0
    parts = [p.strip() for p in txt.split(",") if p.strip() != ""]
    totals = []
    for p in parts:
        if "-" not in p:
            continue
        try:
            a, b = map(int, p.split("-"))
            totals.append(a + b)
        except:
            continue
    n = len(totals)
    if n <= 1:
        return n, 0.0, 0.0
    peso = 0.5 if n == 2 else 1.0
    avg_goals = sum(totals) / n
    return n, avg_goals, peso

# ---------------------------
# Ajuste por SoT / Remates (médias por jogo)
# ---------------------------
def sot_remates_adjustment(sot_home, sot_away, rem_home, rem_away):
    """
    Usa SoT e Remates médios (por jogo) para construir um multiplicador que ajusta lambda.
    Estratégia:
      - compara SoT_home vs SoT_away e rem_home vs rem_away
      - combinação dá um multiplicador na gama ~[1 - SOT_REM_IMPACT, 1 + SOT_REM_IMPACT]
    """
    # proteção
    sot_home = max(0.0001, sot_home)
    sot_away = max(0.0001, sot_away)
    rem_home = max(0.0001, rem_home)
    rem_away = max(0.0001, rem_away)

    ratio_sot = sot_home / sot_away
    ratio_rem = rem_home / rem_away

    # normalizar ratio para centragem em 1 (ex: 1 => neutro)
    # tomar média geométrica dos ratios
    geo_mean = math.sqrt(ratio_sot * ratio_rem)
    # converter para multiplicador em torno de 1
    # se geo_mean = 1.2 -> queremos multiplicador ~ 1 + SOT_REM_IMPACT * 0.2
    delta = (geo_mean - 1.0)
    multiplier = 1.0 + SOT_REM_IMPACT * delta
    # limitar
    multiplier = max(1.0 - SOT_REM_IMPACT, min(1.0 + SOT_REM_IMPACT, multiplier))
    return multiplier

# ---------------------------
# MAIN
# ---------------------------
def main():
    print("⚽ INSIRA OS DADOS DO JOGO (ordem exata pedida) ⚽\n")
    try:
        # Liga
        liga_casa = float(input("Média golos da liga casa: ").strip())
        liga_fora = float(input("Média golos da liga fora: ").strip())

        # Médias GM/GS por equipa
        media_gm_casa = float(input("Média GM casa: ").strip())
        media_gs_casa = float(input("Média GS casa: ").strip())
        media_gm_fora = float(input("Média GM fora: ").strip())
        media_gs_fora = float(input("Média GS fora: ").strip())

        # Totais últimos 5 (formas curtas)
        gm_casa_5j = float(input("GM últimos 5 jogos equipa de casa (total): ").strip())
        gs_casa_5j = float(input("GS últimos 5 jogos equipa de casa (total): ").strip())
        pts_casa_5j = float(input("Pontos últimos 5 jogos equipa de casa (total): ").strip())

        gm_fora_5j = float(input("GM últimos 5 jogos equipa de fora (total): ").strip())
        gs_fora_5j = float(input("GS últimos 5 jogos equipa de fora (total): ").strip())
        pts_fora_5j = float(input("Pontos últimos 5 jogos equipa de fora (total): ").strip())

        # Pontos últimos 10 (ELO de forma)
        pts_casa_10 = float(input("Pontos últimos 10 jogos equipa de casa (total): ").strip())
        pts_fora_10 = float(input("Pontos últimos 10 jogos equipa de fora (total): ").strip())

        # Remates / SoT (médias por jogo dos últimos 5, obrigatórios conforme pedido)
        remates_casa_avg = float(input("Remates por jogo - casa (média últimos 5): ").strip())
        sot_casa_avg = float(input("Remates à baliza (SoT) por jogo - casa (média últimos 5): ").strip())
        remates_fora_avg = float(input("Remates por jogo - fora (média últimos 5): ").strip())
        sot_fora_avg = float(input("Remates à baliza (SoT) por jogo - fora (média últimos 5): ").strip())

        # xG (média por jogo últimos 5)
        xg_casa_avg = float(input("xG por jogo - casa (média últimos 5): ").strip())
        xg_fora_avg = float(input("xG por jogo - fora (média últimos 5): ").strip())

        # H2H (0..3 resultados)
        h2h_input = input("Resultados últimos 3 jogos no mesmo estádio (ex: 2-1,1-1,0-2)  (enter se nao houver): ").strip()

    except Exception as e:
        print("Erro a ler inputs — verifica que inseriste valores numéricos em todos os campos obrigatórios.")
        print("Detalhe:", e)
        return

    # ----------------------------
    # calcular forma (últimos 5)
    # ----------------------------
    gm_media_casa_forma, gs_media_casa_forma, forma_casa = ajustar_por_forma_totais(
        gm_casa_5j, gs_casa_5j, pts_casa_5j)
    gm_media_fora_forma, gs_media_fora_forma, forma_fora = ajustar_por_forma_totais(
        gm_fora_5j, gs_fora_5j, pts_fora_5j)

    # ----------------------------
    # componente base A = media_gm / liga
    # ----------------------------
    A_home = media_gm_casa / max(0.0001, liga_casa)
    A_away = media_gm_fora / max(0.0001, liga_fora)

    # combinar força histórica A com forma (peso FORM_WEIGHT)
    combined_home = (1.0 - FORM_WEIGHT) * A_home + FORM_WEIGHT * forma_casa
    combined_away = (1.0 - FORM_WEIGHT) * A_away + FORM_WEIGHT * forma_fora

    # escala para golos por jogo: média global da liga (casa+fora)/2
    liga_media_total = (liga_casa + liga_fora) / 2.0
    lambda_casa = combined_home * liga_media_total
    lambda_fora = combined_away * liga_media_total

    # ----------------------------
    # aplicar ajuste H2H inteligente (se houver >=2 jogos)
    # ----------------------------
    n_h2h, avg_h2h, peso_h2h = processar_h2h(h2h_input)
    if peso_h2h > 0:
        ajuste_h2h = peso_h2h * (avg_h2h - liga_media_total) * H2H_SCALE
        ajuste_h2h = max(-H2H_CLIP, min(H2H_CLIP, ajuste_h2h))
        lambda_casa += ajuste_h2h
        lambda_fora += ajuste_h2h
        # impacto H2H é interno — não mostrado por opção do utilizador

    # ----------------------------
    # aplicar ajuste SoT / Remates (multiplicativo)
    # compara médias por jogo de SoT/remates entre as equipas
    # ----------------------------
    sot_multiplier_home = sot_remates_adjustment(sot_casa_avg, sot_fora_avg, remates_casa_avg, remates_fora_avg)
    sot_multiplier_away = sot_remates_adjustment(sot_fora_avg, sot_casa_avg, remates_fora_avg, remates_casa_avg)
    lambda_casa *= sot_multiplier_home
    lambda_fora *= sot_multiplier_away

    # ----------------------------
    # aplicar ajuste por xG (suavização): combinar histórico com xG médio
    # formula: lambda = 0.70*lambda + 0.30*(xg_avg * 1.0) scaled to league
    # assumimos xG por jogo já na escala de golos; combinamos suavemente
    # ----------------------------
    try:
        lambda_casa = 0.70 * lambda_casa + 0.30 * (xg_casa_avg)
        lambda_fora = 0.70 * lambda_fora + 0.30 * (xg_fora_avg)
    except:
        pass  # se xG inválido, mantemos lambda anterior

    # ----------------------------
    # aplicar ELO de forma baseado em pontos últimos 10 jogos
    # calculamos diferença e aplicamos multiplicador suave
    # ----------------------------
    elo_diff = pts_casa_10 - pts_fora_10  # pode ser -30..+30
    elo_raw = elo_diff / ELO_DIV  # ex: diff 12 -> 0.1
    elo_raw = max(-ELO_CLIP, min(ELO_CLIP, elo_raw))  # limitar amplitude
    elo_multiplier = 1.0 + elo_raw
    # multiplicar casa por elo_multiplier e dividir fora para manter escala relativa
    lambda_casa *= elo_multiplier
    lambda_fora /= max(1e-6, elo_multiplier)

    # ----------------------------
    # H2H / forma já aplicados. Agora Shrinkage para lambdas muito altos
    # ----------------------------
    lambda_casa = shrink_lambda(lambda_casa, threshold=SHRINK_THRESHOLD, alpha=SHRINK_ALPHA)
    lambda_fora = shrink_lambda(lambda_fora, threshold=SHRINK_THRESHOLD, alpha=SHRINK_ALPHA)

    # seguridad: nunca negativo
    lambda_casa = max(0.0001, lambda_casa)
    lambda_fora = max(0.0001, lambda_fora)

    # ----------------------------
    # gerar matriz bivariada e mercados
    # ----------------------------
    probs = gerar_matriz_biv(lambda_casa, lambda_fora, max_goals=10, rho=RHO, sigmoide_max=SIGMOIDE_MAX)
    mercados = calcular_mercados_da_matriz(probs)

    # ----------------------------
    # OUTPUT (limpo)
    # ----------------------------
    print("\n📌 λ Finais (Golos esperados) — após ajustes e shrinkage")
    print(f"Casa: {lambda_casa:.2f} | Fora: {lambda_fora:.2f}\n")

    print("🎯 Odds Justas — Mercados Principais (sem margem)\n")
    # se SHOW_MATCH_RESULT_MARKETS False, ocultar 1/ X / 2 / 1X / 12 / X2
    if SHOW_MATCH_RESULT_MARKETS:
        order_markets = ["1", "X", "2", "1X", "12", "X2",
                         "Over1.5", "Under1.5", "Over2.5", "Under2.5", "Over3.5", "Under3.5",
                         "BTTS_Sim", "BTTS_Nao"]
    else:
        order_markets = ["Over1.5", "Under1.5", "Over2.5", "Under2.5", "Over3.5", "Under3.5",
                         "BTTS_Sim", "BTTS_Nao"]

    for m in order_markets:
        p = mercados.get(m)
        if p is None:
            continue
        print(f"{m:12}: Prob = {p:.3f} | Odd justa = {odds_from_prob(p):6}")

    # Opcional: se quiseres um summary de correct score podes activar abaixo (print limitado)
    # Exemplo rápido: mostrar 0-0 .. 4-4 probabilities
    print("\n🔢 Distribuição breve de correct scores (0-4):")
    # mostrar primeiras probabilidades com base na matriz calculada
    displayed = []
    for i in range(0, 5):
        for j in range(0, 5):
            displayed.append(((i, j), probs.get((i, j), 0.0)))
    displayed.sort(key=lambda x: x[1], reverse=True)
    for (i, j), pr in displayed[:12]:
        print(f"{i}-{j}: {pr:.3f}")

if __name__ == "__main__":
    main()

input("Pressione Enter para sair...")

