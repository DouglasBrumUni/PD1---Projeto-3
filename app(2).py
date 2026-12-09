"""Dashboard do Projeto 3: SRAG no Rio Grande do Sul (2019-2026).

Camada final do pipeline Bronze -> Silver -> Gold -> Dashboard.
Este app lê SOMENTE os arquivos de data/gold/ (nunca a Bronze nem a Silver).

Como rodar (na raiz do projeto, com o ambiente .venv ativo):
    streamlit run app.py
"""

from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

GOLD_DIR = Path(__file__).parent / "data" / "gold"

# Letalidade e percentuais só aparecem quando a base tem pelo menos este número de casos
MIN_BASE = 30

COR_SEXO = {
    "Feminino": "#D55E00",
    "Masculino": "#0072B2",
    "Ignorado": "#999999",
    "Não informado": "#CCCCCC",
}

METRICAS = {
    "Casos": ("n_casos", "Casos"),
    "Óbitos": ("n_obitos", "Óbitos"),
    "Letalidade (%)": ("letalidade_pct", "Letalidade (%)"),
    "% internados em UTI": ("pct_uti", "% em UTI"),
    "% com ventilação invasiva": ("pct_vent_invasiva", "% ventilação invasiva"),
}


# ----------------------------------------------------------------------
# Cálculos (sem interface, para poderem ser testados)
# ----------------------------------------------------------------------
def preparar_fato(fato: pd.DataFrame) -> pd.DataFrame:
    """Cria as colunas de contagem usadas nos indicadores."""
    f = fato.copy()
    n = f["n_casos"]
    f["n_obitos"] = n.where(f["evolucao"] == "Óbito", 0)
    f["n_desfecho"] = n.where(f["evolucao"].isin(["Cura", "Óbito"]), 0)
    f["n_uti"] = n.where(f["uti"] == "Sim", 0)
    f["n_uti_inf"] = n.where(f["uti"].isin(["Sim", "Não"]), 0)
    f["n_vent_inv"] = n.where(f["suporte_ventilatorio"] == "Invasivo", 0)
    f["n_vent_inf"] = n.where(
        f["suporte_ventilatorio"].isin(["Invasivo", "Não invasivo", "Não usou"]), 0
    )
    return f


def _pct(num: pd.Series, den: pd.Series) -> pd.Series:
    return (100 * num / den).where(den >= MIN_BASE).round(1)


def agregar(df: pd.DataFrame, chaves: list) -> pd.DataFrame:
    """Soma as contagens por grupo e calcula as taxas (só com base mínima)."""
    colunas = ["n_casos", "n_obitos", "n_desfecho", "n_uti", "n_uti_inf", "n_vent_inv", "n_vent_inf"]
    if chaves:
        g = df.groupby(chaves, as_index=False)[colunas].sum()
    else:
        g = df[colunas].sum().to_frame().T
    g["letalidade_pct"] = _pct(g["n_obitos"], g["n_desfecho"])
    g["pct_uti"] = _pct(g["n_uti"], g["n_uti_inf"])
    g["pct_vent_invasiva"] = _pct(g["n_vent_inv"], g["n_vent_inf"])
    return g


def rotulo_ano(df: pd.DataFrame) -> pd.Series:
    """Ano com asterisco quando o período é parcial (2026)."""
    return df["ano"].astype(str) + np.where(df["periodo_parcial"], "*", "")


# ----------------------------------------------------------------------
# Carga dos dados (somente Gold)
# ----------------------------------------------------------------------
@st.cache_data
def carregar():
    fato = pd.read_csv(GOLD_DIR / "gold_fato.csv")
    meta = pd.read_csv(GOLD_DIR / "gold_metadados.csv").set_index("parametro")["valor"].to_dict()
    return preparar_fato(fato), meta


def formatar_inteiro(valor) -> str:
    return f"{int(valor):,}".replace(",", ".")


def formatar_pct(valor) -> str:
    if pd.isna(valor):
        return "—"
    return f"{valor:.1f}".replace(".", ",") + "%"


# ----------------------------------------------------------------------
# Interface
# ----------------------------------------------------------------------
def main():
    st.set_page_config(page_title="SRAG no Rio Grande do Sul", layout="wide")

    if not (GOLD_DIR / "gold_fato.csv").exists():
        st.error("Não encontrei os arquivos da Gold. Rode o notebook 03_gold.ipynb para gerar data/gold/.")
        st.stop()

    fato, meta = carregar()

    st.title("SRAG no Rio Grande do Sul, 2019 a 2026")
    st.caption(
        "Síndrome Respiratória Aguda Grave: casos hospitalizados notificados no SIVEP-Gripe "
        "(Portal de Dados Abertos do SUS). Região pela **UF de notificação**; ano pela data dos "
        "primeiros sintomas."
    )

    # ---------------- filtros ----------------
    with st.sidebar:
        st.header("Filtros")
        anos = sorted(fato["ano"].unique())
        sel_anos = st.multiselect("Ano", anos, default=anos)

        sexos = [s for s in COR_SEXO if s in set(fato["sexo"])]
        sel_sexos = st.multiselect("Sexo", sexos, default=sexos)

        ordem = (
            fato[["faixa_etaria", "ordem_faixa"]].drop_duplicates().sort_values("ordem_faixa")
        )
        faixas = ordem["faixa_etaria"].tolist()
        sel_faixas = st.multiselect("Faixa etária", faixas, default=faixas)

        classes = sorted(fato["classificacao_final"].unique())
        sel_classes = st.multiselect("Classificação final", classes, default=classes)

        st.markdown("---")
        st.caption("Sem seleção em algum filtro, não há dados para mostrar.")

    df = fato[
        fato["ano"].isin(sel_anos)
        & fato["sexo"].isin(sel_sexos)
        & fato["faixa_etaria"].isin(sel_faixas)
        & fato["classificacao_final"].isin(sel_classes)
    ]
    if df.empty:
        st.warning("Nenhum caso com os filtros escolhidos. Ajuste os filtros na barra lateral.")
        st.stop()

    # ---------------- indicadores ----------------
    tot = agregar(df, []).iloc[0]
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Casos", formatar_inteiro(tot["n_casos"]))
    c2.metric("Óbitos por SRAG", formatar_inteiro(tot["n_obitos"]))
    c3.metric("Letalidade", formatar_pct(tot["letalidade_pct"]), help="Óbitos ÷ (cura + óbito). Só casos com desfecho conhecido.")
    c4.metric("Internados em UTI", formatar_pct(tot["pct_uti"]), help="Entre os casos com UTI informada (sim ou não).")
    c5.metric("Ventilação invasiva", formatar_pct(tot["pct_vent_invasiva"]), help="Entre os casos com suporte ventilatório informado.")

    if (df["periodo_parcial"]).any():
        st.info(
            "O ano **2026** (marcado com \\*) está em andamento: os dados vão até a atualização do arquivo, em 30/11/2026, e os "
            "casos mais recentes ainda podem ser notificados. Não compare o total de 2026 com anos fechados. "
            "Os números são **contagens de casos notificados**, não incidência: não há população de referência."
        )
    else:
        st.info("Os números são **contagens de casos notificados**, não incidência: não há população de referência.")

    # ---------------- casos por ano ----------------
    st.subheader("Casos por ano")
    por_ano = agregar(df, ["ano", "periodo_parcial"])
    por_ano["rotulo"] = rotulo_ano(por_ano)
    graf_ano = (
        alt.Chart(por_ano)
        .mark_bar(color="#0072B2")
        .encode(
            x=alt.X("rotulo:N", sort=None, title="Ano dos primeiros sintomas", axis=alt.Axis(labelAngle=0)),
            y=alt.Y("n_casos:Q", title="Casos"),
            opacity=alt.condition("datum.periodo_parcial", alt.value(0.5), alt.value(1)),
            tooltip=[
                alt.Tooltip("rotulo:N", title="Ano"),
                alt.Tooltip("n_casos:Q", title="Casos", format=",.0f"),
                alt.Tooltip("n_obitos:Q", title="Óbitos", format=",.0f"),
                alt.Tooltip("letalidade_pct:Q", title="Letalidade (%)"),
            ],
        )
        .properties(width="container", height=320)
    )
    st.altair_chart(graf_ano)

    # ---------------- casos por mês ----------------
    st.subheader("Casos por mês")
    por_mes = agregar(df, ["ano_mes"])
    por_mes["mes_ref"] = pd.to_datetime(por_mes["ano_mes"] + "-01")
    graf_mes = (
        alt.Chart(por_mes)
        .mark_line(color="#0072B2")
        .encode(
            x=alt.X("mes_ref:T", title="Mês dos primeiros sintomas"),
            y=alt.Y("n_casos:Q", title="Casos"),
            tooltip=[
                alt.Tooltip("ano_mes:N", title="Mês"),
                alt.Tooltip("n_casos:Q", title="Casos", format=",.0f"),
            ],
        )
        .properties(width="container", height=320)
    )
    st.altair_chart(graf_mes)
    st.caption("Os últimos meses da série tendem a estar subnotificados (atraso na notificação).")

    # ---------------- sexo x faixa etária ----------------
    st.subheader("Comparação por sexo e faixa etária")
    escolha = st.radio("Indicador", list(METRICAS), horizontal=True)
    coluna, titulo = METRICAS[escolha]
    perfil = agregar(df, ["sexo", "faixa_etaria"])
    graf_perfil = (
        alt.Chart(perfil)
        .mark_bar()
        .encode(
            x=alt.X("faixa_etaria:N", sort=faixas, title="Faixa etária", axis=alt.Axis(labelAngle=-30)),
            xOffset=alt.XOffset("sexo:N"),
            y=alt.Y(f"{coluna}:Q", title=titulo),
            color=alt.Color(
                "sexo:N",
                scale=alt.Scale(domain=list(COR_SEXO), range=list(COR_SEXO.values())),
                title="Sexo",
            ),
            tooltip=[
                alt.Tooltip("sexo:N", title="Sexo"),
                alt.Tooltip("faixa_etaria:N", title="Faixa etária"),
                alt.Tooltip("n_casos:Q", title="Casos", format=",.0f"),
                alt.Tooltip("n_obitos:Q", title="Óbitos", format=",.0f"),
                alt.Tooltip("letalidade_pct:Q", title="Letalidade (%)"),
                alt.Tooltip("pct_uti:Q", title="% em UTI"),
            ],
        )
        .properties(width="container", height=360)
    )
    st.altair_chart(graf_perfil)
    if coluna != "n_casos" and coluna != "n_obitos":
        st.caption(f"Percentuais só são mostrados com pelo menos {MIN_BASE} casos na base do cálculo; grupos menores ficam sem barra.")

    # ---------------- classificação final ----------------
    st.subheader("Classificação final por ano")
    por_classe = agregar(df, ["ano", "periodo_parcial", "classificacao_final"])
    por_classe["rotulo"] = rotulo_ano(por_classe)
    graf_classe = (
        alt.Chart(por_classe)
        .mark_bar()
        .encode(
            x=alt.X("rotulo:N", sort=None, title="Ano dos primeiros sintomas", axis=alt.Axis(labelAngle=0)),
            y=alt.Y("n_casos:Q", title="Casos"),
            color=alt.Color("classificacao_final:N", title="Classificação final", scale=alt.Scale(scheme="tableau10")),
            tooltip=[
                alt.Tooltip("rotulo:N", title="Ano"),
                alt.Tooltip("classificacao_final:N", title="Classificação"),
                alt.Tooltip("n_casos:Q", title="Casos", format=",.0f"),
            ],
        )
        .properties(width="container", height=340)
    )
    st.altair_chart(graf_classe)

    # ---------------- tabela e metodologia ----------------
    with st.expander("Ver tabela por sexo e faixa etária"):
        tabela = perfil.merge(
            fato[["faixa_etaria", "ordem_faixa"]].drop_duplicates(), on="faixa_etaria"
        ).sort_values(["sexo", "ordem_faixa"])
        tabela = tabela[
            ["sexo", "faixa_etaria", "n_casos", "n_obitos", "letalidade_pct", "pct_uti", "pct_vent_invasiva"]
        ].rename(
            columns={
                "sexo": "Sexo",
                "faixa_etaria": "Faixa etária",
                "n_casos": "Casos",
                "n_obitos": "Óbitos",
                "letalidade_pct": "Letalidade (%)",
                "pct_uti": "% em UTI",
                "pct_vent_invasiva": "% vent. invasiva",
            }
        )
        st.dataframe(tabela, hide_index=True)

    with st.expander("Como os números foram calculados"):
        st.markdown(
            f"""
- **Fonte:** SIVEP-Gripe, Portal de Dados Abertos do SUS (arquivos de 2019 a 2026). Arquivos de 2019 a 2024 atualizados em 23/03/2026; de 2025 e 2026, em 30/11/2026.
- **Região:** UF de notificação = {meta.get('uf_foco', 'RS')}. Inclui casos de moradores de outros estados atendidos no RS e não inclui moradores do RS atendidos fora.
- **Ano e mês:** data dos primeiros sintomas. Casos sem data ou fora de 2019 a 2026 ficaram de fora ({meta.get('casos_fora_do_periodo', '0')} caso(s) fora do período).
- **Óbito:** evolução "Óbito" por SRAG. "Óbito por outras causas" não conta.
- **Letalidade:** óbitos ÷ (cura + óbito). Casos com desfecho ignorado ou não informado ficam fora do denominador.
- **% em UTI e % ventilação invasiva:** calculados só entre os casos em que a informação existe.
- **Contagens, não taxas:** sem população de referência não há incidência nem risco. Comparar volumes entre sexos ou faixas mostra quantidade de casos, não probabilidade.
- **Dados tratados em três etapas:** Bronze (coleta, sem alterar), Silver (limpeza e padronização) e Gold (recorte e métricas). Gold gerada em {meta.get('gerado_em', '—')}.
"""
        )


if __name__ == "__main__":
    main()
