import plotly.graph_objects as go


# (clé de contributions, libellé affiché, couleur de barre, couleur du texte)
CRITERES = [
    ("profile", "Profil olfactif", "#3E2A1E", "#FFFFFF"),
    ("occasion", "Occasion", "#B08B5E", "#FFFFFF"),
    ("context", "Contexte (moment & saison)", "#D9C7A8", "#3E2A1E"),
    ("performance", "Tenue & sillage", "#9C5B3F", "#FFFFFF"),
    ("gender", "Genre", "#8A9A7B", "#3E2A1E"),
    ("budget", "Budget", "#6B7A8F", "#FFFFFF"),
]


def _figure_message(titre: str, message: str) -> go.Figure:
    """Crée une figure vide avec un message explicatif."""
    fig = go.Figure()
    fig.update_layout(
        title=titre,
        annotations=[
            dict(
                text=message,
                x=0.5,
                y=0.5,
                xref="paper",
                yref="paper",
                showarrow=False,
                font=dict(size=15, color="#8B6F5A"),
            )
        ],
        showlegend=False,
        margin=dict(l=35, r=35, t=75, b=45),
    )
    return fig


def plot_family_radar(family_scores: dict) -> go.Figure:
    """
    Génère un diagramme radar des scores d'affinité par famille.
    Accepte des scores entre 0 et 1 ou entre 0 et 100.
    """
    titre = "Profil olfactif — Affinité sémantique par famille"

    if not isinstance(family_scores, dict) or not family_scores:
        return _figure_message(titre, "Aucune famille olfactive renseignée")

    families = []
    scores = []

    for family, value in family_scores.items():
        try:
            score = float(value)
        except (TypeError, ValueError):
            continue

        families.append(str(family))
        scores.append(score)

    if not scores:
        return _figure_message(titre, "Aucun score de famille exploitable")

    # Convertit les scores exprimés sur 100 en valeurs entre 0 et 1.
    if max(scores) > 1:
        scores = [score / 100 for score in scores]

    # Évite de sortir de l'échelle du radar.
    scores = [max(0.0, min(score, 1.0)) for score in scores]

    # Ferme le polygone.
    families_closed = families + [families[0]]
    scores_closed = scores + [scores[0]]

    fig = go.Figure()
    fig.add_trace(
        go.Scatterpolar(
            r=scores_closed,
            theta=families_closed,
            fill="toself",
            name="Affinité sémantique",
            line=dict(color="#6F4A35", width=3),
            fillcolor="rgba(176, 139, 94, 0.30)",
            marker=dict(size=7, color="#6F4A35"),
            hovertemplate="%{theta} : %{r:.0%}<extra></extra>",
        )
    )

    fig.update_layout(
        title=dict(
            text=titre,
            x=0.5,
            xanchor="center",
        ),
        polar=dict(
            bgcolor="rgba(255,253,248,0.7)",
            radialaxis=dict(
                visible=True,
                range=[0, 1],
                tickformat=".0%",
                gridcolor="#E3D5BE",
                linecolor="#E3D5BE",
            ),
            angularaxis=dict(
                gridcolor="#E3D5BE",
                linecolor="#E3D5BE",
            ),
        ),
        showlegend=False,
        height=570,
        margin=dict(l=65, r=65, t=85, b=65),
    )
    return fig


def plot_top3_breakdown(recommendations: list) -> go.Figure:
    """
    Barres empilées horizontales représentant les contributions
    (en points sur 100) des six critères pour les trois meilleurs parfums.
    """
    titre = "Composition du score final — Top 3"

    if not isinstance(recommendations, list) or not recommendations:
        return _figure_message(titre, "Aucune recommandation à représenter")

    # Conserve les trois meilleurs parfums et inverse l'ordre pour
    # afficher le meilleur en haut du graphique.
    top_3 = [
        perfume for perfume in recommendations[:3]
        if isinstance(perfume, dict)
    ]

    if not top_3:
        return _figure_message(titre, "Aucune recommandation exploitable")

    top_3_rev = list(reversed(top_3))
    labels = [
        f"{p.get('name', 'Parfum')} ({p.get('brand', 'Marque inconnue')})"
        for p in top_3_rev
    ]

    fig = go.Figure()

    for key, label, color, text_color in CRITERES:
        values = []
        for perfume in top_3_rev:
            contributions = perfume.get("contributions") or {}
            try:
                value = float(contributions.get(key, 0) or 0)
            except (TypeError, ValueError):
                value = 0.0
            values.append(max(0.0, value))

        fig.add_trace(
            go.Bar(
                name=label,
                y=labels,
                x=values,
                orientation="h",
                marker_color=color,
                text=[f"{value:.0f}" if value >= 5 else "" for value in values],
                textposition="inside",
                textfont=dict(color=text_color, size=13),
                insidetextanchor="middle",
                hovertemplate=f"{label} : %{{x:.1f}} points<extra></extra>",
            )
        )

    fig.update_layout(
        title=dict(
            text=titre,
            x=0.5,
            xanchor="center",
            font=dict(size=24),
        ),
        barmode="stack",
        height=440,
        xaxis=dict(
            title="Contribution au score final (points sur 100)",
            range=[0, 100],
            tickmode="linear",
            tick0=0,
            dtick=20,
            gridcolor="#E3D5BE",
            zerolinecolor="#E3D5BE",
            title_font=dict(size=15),
            tickfont=dict(size=13),
        ),
        yaxis=dict(
            automargin=True,
            tickfont=dict(size=15),
        ),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.24,
            xanchor="center",
            x=0.5,
            font=dict(size=13),
            traceorder="normal",
        ),
        bargap=0.38,
        margin=dict(l=35, r=45, t=85, b=145),
        uniformtext=dict(minsize=11, mode="hide"),
    )

    return fig
