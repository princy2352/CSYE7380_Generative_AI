"""🎯 Long / Short screen (Part II): K-Means on value and quality, with k chosen by silhouette."""
from __future__ import annotations

import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import ui
from lynch_core import TIE_MARGIN
from state import PRESETS, ss

PAGE = 'views/long_short.py'
SC = ui.SIGNAL_COLORS

model = ui.model_page('Long / Short', 'Long / Short screen',
                      "K-Means clustering on value and quality, starting from the course notebook. "
                      "The best cluster is the Long shortlist, the weakest the Short shortlist.",
                      page=PAGE)
data, clus, res = model.data, model.clus, model.res


def model_settings():
    """Clustering settings (popover in the Long/Short view)."""
    with st.popover('Model settings', icon=':material/tune:'):
        st.radio('Preset', PRESETS, key='preset', horizontal=True,
                 help="'Original notebook' reproduces the assignment code exactly: NaN→0, "
                      "financial_data features only, k=4, cluster 3 = Long, cluster 2 = Short.")
        orig = ss.preset == 'Original notebook'
        st.segmented_control('Number of clusters', ['Auto', 'Manual'], key='k_mode', disabled=orig,
                             required=True,
                             help='Auto tries k = 3…6 and keeps the best silhouette score among '
                                  'the k values that give Long and Short lists of 3+ stocks.')
        if ss.k_mode == 'Manual':
            st.slider('k', 2, 7, key='k_manual', disabled=orig)
        st.selectbox('Cluster on', ['scores', 'fundamentals'], key='space', disabled=orig,
                     format_func={'scores': 'Value & Quality scores (2-D)',
                                  'fundamentals': 'All scaled fundamentals (notebook)'}.get,
                     help='Clustering ~24 Min-Max-scaled fundamentals is sensitive to outliers '
                          '(huge cash piles, buyback-inflated ROE). The two composite scores '
                          'match the plot and are more stable.')
        st.selectbox('Missing values', ['median', 'zero'], key='fill', disabled=orig,
                     format_func={'zero': 'Fill with 0 (notebook)', 'median': 'Column median'}.get)
        st.checkbox('Add Lynch valuation features (P/E, PEG, dividend & FCF yield)',
                    key='include_val', disabled=orig)
        st.selectbox('Long / Short rule', ['rank', 'notebook'], key='rule', disabled=orig,
                     format_func={'rank': 'Best / worst cluster by Value+Quality',
                                  'notebook': 'Cluster 3 = Long, 2 = Short'}.get)


def long_short():
    with st.container(horizontal=True, vertical_alignment='center'):
        preset = ss.preset if ss.preset == 'Original notebook' else (
            f"Improved · k={'auto' if ss.k_mode == 'Auto' else ss.k_manual}")
        st.markdown(f"<span class='chip'>Preset: {ui.esc(preset)}</span>", unsafe_allow_html=True)
        st.space('stretch')
        model_settings()
    neutral = int((res['signal'] == 'Neutral').sum())
    ui.stat_tiles([
        ('Long picks', len(clus['long']), 'good'),
        ('Short picks', len(clus['short']), 'bad'),
        ('Neutral', neutral),
        ('Clusters (k)', f"{clus['k']}{' · auto' if clus.get('auto') else ''}"),
        ('Silhouette', f"{clus['silhouette']:.2f}" if clus['silhouette'] == clus['silhouette'] else '–'),
    ])
    for t in clus.get('tie_breaks', []):
        score, peg = dict(zip(t['clusters'], t['scores'])), dict(zip(t['clusters'], t['pegs']))
        won = t['chosen']
        lost = next(c for c in t['clusters'] if c != won)
        st.info(f"**Near-tie decided by PEG.** Clusters {won} and {lost} scored almost the same on "
                f"value + quality ({score[won]:.1f} vs {score[lost]:.1f}, under {TIE_MARGIN:g} points "
                f"apart), so Lynch's yardstick decides: the cluster with the "
                f"{'lower' if t['side'] == 'Long' else 'higher'} median PEG is **{t['side']}**. "
                f"Cluster {won}: PEG {peg[won]:.2f}, cluster {lost}: PEG {peg[lost]:.2f}.",
                icon=':material/balance:')

    plot = res.join(data[['name', 'peg', 'lynchCategory']])
    plot['label'] = plot.apply(lambda r: f"Cluster {r['cluster']} · {r['signal']}", axis=1)
    order = sorted(plot['label'].unique(), key=lambda s: int(s.split()[1]))
    shades = {'Long': ['#2F9E56', '#4CC47A'], 'Short': ['#D14444', '#E57373'],
              'Neutral': ['#8F8F97', '#B9B9C0', '#6C5CE7', '#3B82C4', '#E08A2C', '#5F5F66']}
    used: dict[str, int] = {}
    cmap = {}
    for lbl in order:
        sig = lbl.split('· ')[1]
        cmap[lbl] = shades[sig][used.get(sig, 0) % len(shades[sig])]
        used[sig] = used.get(sig, 0) + 1

    with ui.card('scatter', 'Value-quality clustering (K-Means)',
                 'Axes are composite percentile scores (0-100). Value = earnings yield, 1/PEG, '
                 'dividend yield, FCF yield. Quality = ROE, ROA, margins, growth, current ratio, '
                 'equity-to-debt. Colours/shapes are the clusters, computed on '
                 + ('these two scores.' if model.settings['space'] == 'scores'
                    else f"{len(clus['features'])} Min-Max-scaled fundamentals.")):
        fig = px.scatter(plot.reset_index(names='ticker'), x='valueScore', y='qualityScore',
                         color='label', symbol='label', text='ticker', color_discrete_map=cmap,
                         symbol_sequence=['circle', 'diamond', 'square', 'triangle-up', 'cross',
                                          'star', 'hexagon'],
                         category_orders={'label': order},
                         hover_data={'name': True, 'peg': ':.2f', 'lynchCategory': True,
                                     'valueScore': ':.0f', 'qualityScore': ':.0f', 'label': False},
                         labels={'valueScore': 'Value score (cheaper →)',
                                 'qualityScore': 'Quality score (stronger →)', 'label': ''})
        fig.update_traces(textposition='top center', textfont=dict(size=11, color='#5F5F66'),
                          marker=dict(size=13, line=dict(width=1.5, color='white')))
        fig.add_hline(y=50, line_dash='dot', line_color='#D7D7DA')
        fig.add_vline(x=50, line_dash='dot', line_color='#D7D7DA')
        # Axes run a little past 0-100 so markers and labels at the edges are not clipped.
        for x, y, t in ((101, 107, 'Cheap & strong'), (-1, 107, 'Expensive & strong'),
                        (101, -5, 'Cheap & weak'), (-1, -5, 'Expensive & weak')):
            fig.add_annotation(x=x, y=y, text=t, showarrow=False, font=dict(color='#8F8F97', size=11),
                               xanchor='right' if x > 50 else 'left')
        fig.update_layout(height=540, xaxis=dict(range=[-3, 103]), yaxis=dict(range=[-8, 110]),
                          legend=dict(orientation='h', y=1.08, x=0))
        ui.chart(fig, key='cluster_scatter')

    cl, cs = st.columns(2)
    for col, label, kind in ((cl, 'Long', 'long'), (cs, 'Short', 'short')):
        sub = plot[plot['signal'] == label].sort_values('lynchScore', ascending=label == 'Short')
        with col, ui.card(f'list_{kind}', f"{'🟢' if label == 'Long' else '🔴'} {label} stocks ({len(sub)})"):
            if sub.empty:
                st.info('No stocks in this group for the current settings.')
                continue
            ui.chips(list(sub.index), kind)
            st.dataframe(sub[['name', 'lynchCategory', 'peg', 'valueScore', 'qualityScore']]
                         .rename(columns={'name': 'Company', 'lynchCategory': 'Category',
                                          'peg': 'PEG', 'valueScore': 'Value', 'qualityScore': 'Quality'}),
                         column_config={'PEG': st.column_config.NumberColumn(format='%.2f'),
                                        'Value': st.column_config.NumberColumn(format='%.0f'),
                                        'Quality': st.column_config.NumberColumn(format='%.0f')},
                         width='stretch', placeholder='—')
    st.markdown(f"<div class='code-line'>Long Stocks:  {clus['long']}\nShort Stocks: {clus['short']}</div>",
                unsafe_allow_html=True)

    c1, c2 = st.columns([3, 2])
    with c1, ui.card('profiles', 'Cluster profiles'):
        summ = clus['summary'].copy()
        summ.index = [f'Cluster {i}' for i in summ.index]
        summ['members'] = [', '.join(plot.index[plot['cluster'] == i]) for i in clus['summary'].index]
        st.dataframe(summ.rename(columns={'valueScore': 'Avg value', 'qualityScore': 'Avg quality',
                                          'lynchScore': 'Avg combined', 'size': 'Size',
                                          'medianPEG': 'Median PEG', 'signal': 'Signal',
                                          'members': 'Members'})
                     .round({'Avg value': 1, 'Avg quality': 1, 'Avg combined': 1, 'Median PEG': 2}),
                     width='stretch', placeholder='—')
    with c2, ui.card('silhouette', 'Choosing k', 'Silhouette score by k (higher = better separated). '
                     f"Auto mode only accepts k = 3…6 with Long and Short lists of ≥ {clus['min_group']} stocks."):
        ks = clus['k_scores']
        colors = [ui.ACCENT if k == clus['k'] else ('#FFC6B2' if e else '#E6E6E8')
                  for k, e in zip(ks['k'], ks['eligible'])]
        fig = go.Figure(go.Bar(x=ks['k'].astype(str), y=ks['silhouette'], marker_color=colors,
                               text=[f"L{l}/S{s}" for l, s in zip(ks['long'], ks['short'])],
                               textposition='outside', hovertemplate='k=%{x}<br>silhouette %{y:.3f}<extra></extra>'))
        fig.update_layout(height=250, yaxis_title='Silhouette', xaxis_title='k',
                          yaxis=dict(range=[0, max(ks['silhouette'].max() * 1.25, .1)]))
        ui.chart(fig, key='sil_bar')

    with st.expander('Original notebook plot (first two scaled features)'):
        X = clus['X']
        f0, f1 = clus['features'][0], clus['features'][1]
        fig2 = go.Figure()
        for c in sorted(res['cluster'].unique()):
            m = (res['cluster'] == c).to_numpy()
            fig2.add_trace(go.Scatter(x=X[m, 0], y=X[m, 1], mode='markers+text', text=res.index[m],
                                      textposition='top center', name=f'Cluster {c}'))
        fig2.update_layout(height=400, xaxis_title=f"{f0} (scaled), labelled 'Value' in the notebook",
                           yaxis_title=f"{f1} (scaled), labelled 'Quality' in the notebook")
        ui.chart(fig2, key='nb_plot')
        st.caption('The notebook plots `X[:, 0]` vs `X[:, 1]` (totalCash and totalCashPerShare in '
                   'the notebook setting) rather than value and quality, so this app uses composite '
                   'scores for the axes instead. Same clusters, different view.')

    with ui.card('howto', 'How to read this (Lynch-style)'):
        st.markdown("K-Means groups stocks with similar fundamentals. The cluster with the best "
                    "average value + quality is the **Long** shortlist; the weakest is the "
                    "**Short** shortlist. If the top two clusters are within "
                    f"{TIE_MARGIN:g} points, the one with the lower median PEG is Long and the "
                    "other stays Neutral; at the bottom, the higher median PEG is Short. That way "
                    "a small data refresh can't swap the lists. Lynch "
                    "would research each name's story before acting: ask the chat-bot for a "
                    "two-minute drill on any ticker.")


long_short()
ui.next_up(PAGE)
