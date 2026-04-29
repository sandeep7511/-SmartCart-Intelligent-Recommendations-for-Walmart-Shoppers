import streamlit as st
import networkx as nx
import plotly.graph_objs as go
import plotly.express as px
from rule_miner import *

# Load rules once
rules = load_rules('walmart-products.csv')

st.set_page_config(layout="wide", page_title="Xplorer Dashboard")

# Sidebar Filters
st.sidebar.header("Filter Rules")
min_support = st.sidebar.slider("Min Support", 0.0, 1.0, 0.01, 0.01)
min_confidence = st.sidebar.slider("Min Confidence", 0.0, 1.0, 0.5, 0.01)
min_lift = st.sidebar.slider("Min Lift", 0.0, 5.0, 1.0, 0.1)
min_items = st.sidebar.number_input("Min Items in Antecedent", 1, 10, 1)
max_items = st.sidebar.number_input("Max Items in Antecedent", 1, 10, 3)
exclude_items = st.sidebar.text_input("Exclude Items (comma-separated)")
exclude_lhs = st.sidebar.text_input("Exclude LHS Items")
exclude_rhs = st.sidebar.text_input("Exclude RHS Items")
metric = st.sidebar.selectbox("Heatmap Metric", ['lift', 'confidence'])

# --- Filter function ---
def filter_rules(rules):
    f = rules[
        (rules['support'] >= min_support) &
        (rules['confidence'] >= min_confidence) &
        (rules['lift'] >= min_lift)
    ]
    f = f[
        (f['antecedents'].apply(lambda s: len(s.split(', ')) >= min_items)) &
        (f['antecedents'].apply(lambda s: len(s.split(', ')) <= max_items))
    ]
    if exclude_items:
        ex = set(i.strip() for i in exclude_items.split(','))
        f = f[
            ~f['antecedents'].apply(lambda s: any(i in s.split(', ') for i in ex)) &
            ~f['consequents'].apply(lambda s: any(i in s.split(', ') for i in ex))
        ]
    if exclude_lhs:
        ex = set(i.strip() for i in exclude_lhs.split(','))
        f = f[~f['antecedents'].apply(lambda s: any(i in s.split(', ') for i in ex))]
    if exclude_rhs:
        ex = set(i.strip() for i in exclude_rhs.split(','))
        f = f[~f['consequents'].apply(lambda s: any(i in s.split(', ') for i in ex))]
    return f

rules_filtered = filter_rules(rules)

# --- Tabs ---
tab1, tab2, tab3, tab4 = st.tabs(["Data Table", "Graph", "Heatmap", "Top Rules"])

with tab1:
    st.dataframe(
        rules_filtered[['antecedents', 'consequents', 'support', 'confidence', 'lift']]
    )

with tab2:
    G = nx.DiGraph()
    for _, r in rules_filtered.iterrows():
        for a in r['antecedents'].split(', '):
            for c in r['consequents'].split(', '):
                G.add_edge(a, c, weight=r['confidence'])
    pos = nx.spring_layout(G, k=0.5)
    edge_x, edge_y = [], []
    for u, v in G.edges():
        x0, y0 = pos[u]; x1, y1 = pos[v]
        edge_x += [x0, x1, None]; edge_y += [y0, y1, None]
    edge_trace = go.Scatter(x=edge_x, y=edge_y, mode='lines',
                            line=dict(width=0.5, color='#888'))
    node_x, node_y, node_text = [], [], []
    for n in G.nodes():
        x, y = pos[n]
        node_x.append(x); node_y.append(y); node_text.append(n)
    node_trace = go.Scatter(
        x=node_x, y=node_y, text=node_text, mode='markers+text',
        textposition='bottom center',
        marker=dict(showscale=True, colorscale='YlGnBu',
                    color=[], size=10,
                    colorbar=dict(
                        thickness=15,
                        title=dict(text='Connections', side='right'),
                        xanchor='left'
                    ))
    )
    fig = go.Figure(data=[edge_trace, node_trace],
                    layout=go.Layout(showlegend=False, hovermode='closest'))
    st.plotly_chart(fig, use_container_width=True)

with tab3:
    if rules_filtered.empty:
        st.write("No rules to display.")
    else:
        rf = rules_filtered.copy()
        rf['antecedents'] = rf['antecedents'].astype(str)
        rf['consequents'] = rf['consequents'].astype(str)
        pivot = rf.pivot_table(
            index='antecedents', columns='consequents',
            values=metric, aggfunc='mean'
        )
        fig = px.imshow(
            pivot,
            labels=dict(x="Consequents", y="Antecedents", color=metric.title()),
            color_continuous_scale='Viridis'
        )
        fig.update_layout(width=800, height=600)
        st.plotly_chart(fig, use_container_width=True)

with tab4:
    if rules_filtered.empty:
        st.write("No top rules to display.")
    else:
        top10 = rules_filtered.nlargest(10, 'confidence').copy()
        labels = top10.apply(
            lambda r: f"{r['antecedents']} → {r['consequents']}", axis=1
        )
        bar = go.Figure([go.Bar(x=labels, y=top10['confidence'])])
        bar.update_layout(
            title="Top 10 Rules by Confidence",
            xaxis_tickangle=-45,
            xaxis_title="Rule", yaxis_title="Confidence"
        )
        st.plotly_chart(bar, use_container_width=True)

#Note: Run this code in a Streamlit environment. Save the file as app.py and run it using the command `streamlit run app.py`.
#And have the rule_miner.py file in the same directory.
