import pandas as pd
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import plotly.offline as pyo
from sklearn.metrics import confusion_matrix, roc_curve, precision_recall_curve

class FraudVisualization:
    """
    Advanced visualization class for fraud detection analysis
    """

    def __init__(self, style='plotly'):
        """Initialize visualization settings"""
        self.style = style
        plt.style.use('seaborn-v0_8' if hasattr(plt.style, 'seaborn-v0_8') else 'default')
        sns.set_palette("husl")

    def plot_network_graph(self, network, node_colors=None, title="Network Graph", 
                          layout='spring', node_size_attr=None, save_path=None):
        """
        Create interactive network visualization using Plotly

        Parameters:
        - network: NetworkX graph
        - node_colors: dict mapping node_id to color
        - title: Graph title
        - layout: NetworkX layout algorithm
        - node_size_attr: Node attribute for sizing
        """

        # Choose layout
        if layout == 'spring':
            pos = nx.spring_layout(network, k=3, iterations=50)
        elif layout == 'circular':
            pos = nx.circular_layout(network)
        elif layout == 'kamada_kawai':
            pos = nx.kamada_kawai_layout(network)
        else:
            pos = nx.spring_layout(network)

        # Extract node and edge information
        node_x = []
        node_y = []
        node_info = []
        node_colors_list = []
        node_sizes = []

        for node in network.nodes():
            x, y = pos[node]
            node_x.append(x)
            node_y.append(y)

            # Node information for hover
            node_attrs = network.nodes[node]
            info = f"Node: {node}<br>"
            for key, value in node_attrs.items():
                info += f"{key}: {value}<br>"
            node_info.append(info)

            # Node colors
            if node_colors and node in node_colors:
                node_colors_list.append(node_colors[node])
            else:
                node_colors_list.append('lightblue')

            # Node sizes
            if node_size_attr and node_size_attr in node_attrs:
                node_sizes.append(max(10, node_attrs[node_size_attr] * 100))
            else:
                node_sizes.append(20)

        # Extract edges
        edge_x = []
        edge_y = []
        edge_info = []

        for edge in network.edges():
            x0, y0 = pos[edge[0]]
            x1, y1 = pos[edge[1]]
            edge_x.extend([x0, x1, None])
            edge_y.extend([y0, y1, None])

            edge_attrs = network.edges[edge]
            info = f"Edge: {edge[0]} - {edge[1]}<br>"
            for key, value in edge_attrs.items():
                info += f"{key}: {value}<br>"
            edge_info.append(info)

        # Create plotly figure
        fig = go.Figure()

        # Add edges
        fig.add_trace(go.Scatter(x=edge_x, y=edge_y,
                                line=dict(width=1, color='gray'),
                                hoverinfo='none',
                                mode='lines',
                                name='Connections'))

        # Add nodes
        fig.add_trace(go.Scatter(x=node_x, y=node_y,
                                mode='markers',
                                marker=dict(size=node_sizes,
                                           color=node_colors_list,
                                           line=dict(width=1, color='black')),
                                text=node_info,
                                hoverinfo='text',
                                name='Nodes'))

        fig.update_layout(title=title,
                         titlefont_size=16,
                         showlegend=False,
                         hovermode='closest',
                         margin=dict(b=20,l=5,r=5,t=40),
                         annotations=[ dict(
                             text="Network visualization of transaction patterns",
                             showarrow=False,
                             xref="paper", yref="paper",
                             x=0.005, y=-0.002,
                             xanchor="left", yanchor="bottom",
                             font=dict(color="gray", size=12)
                         )],
                         xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                         yaxis=dict(showgrid=False, zeroline=False, showticklabels=False))

        if save_path:
            fig.write_html(save_path)

        return fig

    def plot_centrality_distribution(self, centrality_dict, title="Centrality Distribution"):
        """Plot distribution of centrality measures"""

        values = list(centrality_dict.values())

        fig = make_subplots(rows=2, cols=2,
                           subplot_titles=('Histogram', 'Box Plot', 'Violin Plot', 'Q-Q Plot'))

        # Histogram
        fig.add_trace(go.Histogram(x=values, nbinsx=30, name='Distribution'),
                     row=1, col=1)

        # Box plot
        fig.add_trace(go.Box(y=values, name='Box Plot'),
                     row=1, col=2)

        # Violin plot
        fig.add_trace(go.Violin(y=values, name='Violin Plot'),
                     row=2, col=1)

        # Q-Q plot (approximate)
        from scipy import stats
        theoretical_quantiles = stats.norm.ppf(np.linspace(0.01, 0.99, len(values)))
        sample_quantiles = np.sort(values)
        fig.add_trace(go.Scatter(x=theoretical_quantiles, y=sample_quantiles, 
                                mode='markers', name='Q-Q Plot'),
                     row=2, col=2)

        fig.update_layout(title=title, showlegend=False)
        return fig

    def plot_fraud_patterns(self, features_df, centrality_features):
        """Visualize fraud patterns in network features"""

        # Create subplot figure
        fig = make_subplots(rows=2, cols=2,
                           subplot_titles=('Centrality vs Fraud', 'Community Analysis', 
                                         'Amount Distribution', 'Temporal Patterns'))

        fraud_data = features_df[features_df['is_fraud'] == 1]
        normal_data = features_df[features_df['is_fraud'] == 0]

        # Plot 1: Centrality comparison
        for i, feature in enumerate(centrality_features[:3]):  # Top 3 features
            fig.add_trace(go.Box(y=normal_data[feature], name=f'Normal-{feature}', 
                                marker_color='lightblue'), row=1, col=1)
            fig.add_trace(go.Box(y=fraud_data[feature], name=f'Fraud-{feature}', 
                                marker_color='red'), row=1, col=1)

        # Plot 2: Community fraud rates
        if 'user_community_louvain' in features_df.columns:
            community_fraud_rate = features_df.groupby('user_community_louvain')['is_fraud'].mean()
            fig.add_trace(go.Bar(x=list(community_fraud_rate.index), 
                                y=list(community_fraud_rate.values),
                                name='Community Fraud Rate'), row=1, col=2)

        # Plot 3: Transaction amount distribution
        fig.add_trace(go.Histogram(x=normal_data['amount'], name='Normal', 
                                  opacity=0.7, marker_color='lightblue'), row=2, col=1)
        fig.add_trace(go.Histogram(x=fraud_data['amount'], name='Fraud', 
                                  opacity=0.7, marker_color='red'), row=2, col=1)

        # Plot 4: Fraud exposure
        if 'fraud_exposure' in features_df.columns:
            fig.add_trace(go.Scatter(x=features_df['fraud_exposure'], 
                                    y=features_df['amount'],
                                    color=features_df['is_fraud'],
                                    mode='markers',
                                    name='Fraud Exposure vs Amount'), row=2, col=2)

        fig.update_layout(title="Fraud Pattern Analysis", showlegend=True)
        return fig

    def plot_model_performance(self, y_true, y_pred_dict):
        """Plot comprehensive model performance metrics"""

        fig = make_subplots(rows=2, cols=2,
                           subplot_titles=('ROC Curves', 'Precision-Recall Curves',
                                         'Confusion Matrices', 'Feature Importance'))

        colors = ['blue', 'red', 'green', 'orange']

        # ROC Curves
        for i, (model_name, y_pred) in enumerate(y_pred_dict.items()):
            fpr, tpr, _ = roc_curve(y_true, y_pred)
            auc_score = np.trapz(tpr, fpr)

            fig.add_trace(go.Scatter(x=fpr, y=tpr, 
                                    name=f'{model_name} (AUC={auc_score:.3f})',
                                    line=dict(color=colors[i % len(colors)])),
                         row=1, col=1)

        # Diagonal line for ROC
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], 
                                line=dict(dash='dash', color='gray'),
                                name='Random Classifier'), row=1, col=1)

        # Precision-Recall Curves
        for i, (model_name, y_pred) in enumerate(y_pred_dict.items()):
            precision, recall, _ = precision_recall_curve(y_true, y_pred)

            fig.add_trace(go.Scatter(x=recall, y=precision,
                                    name=f'{model_name} PR',
                                    line=dict(color=colors[i % len(colors)])),
                         row=1, col=2)

        fig.update_layout(title="Model Performance Analysis", showlegend=True)
        return fig

    def create_dashboard(self, detector, features_df, save_path='fraud_dashboard.html'):
        """Create comprehensive fraud detection dashboard"""

        from plotly.subplots import make_subplots

        # Create main dashboard figure
        fig = make_subplots(
            rows=3, cols=2,
            subplot_titles=('Network Overview', 'Fraud Distribution', 
                          'Top Risk Communities', 'Centrality Analysis',
                          'Model Performance', 'Alert Summary'),
            specs=[[{"type": "scatter"}, {"type": "bar"}],
                   [{"type": "bar"}, {"type": "box"}],
                   [{"type": "scatter"}, {"type": "indicator"}]]
        )

        # Network overview
        if detector.user_merchant_network:
            network_stats = {
                'Nodes': detector.user_merchant_network.number_of_nodes(),
                'Edges': detector.user_merchant_network.number_of_edges(),
                'Density': nx.density(detector.user_merchant_network),
                'Components': nx.number_connected_components(detector.user_merchant_network)
            }

            fig.add_trace(go.Scatter(x=list(network_stats.keys()), 
                                    y=list(network_stats.values()),
                                    mode='markers+text',
                                    text=list(network_stats.values()),
                                    textposition="top center",
                                    marker=dict(size=20, color='lightblue')),
                         row=1, col=1)

        # Fraud distribution
        fraud_counts = features_df['is_fraud'].value_counts()
        fig.add_trace(go.Bar(x=['Normal', 'Fraud'], 
                            y=[fraud_counts[0], fraud_counts[1]],
                            marker_color=['lightblue', 'red']),
                     row=1, col=2)

        # Top risk communities
        if 'user_community_louvain' in features_df.columns:
            community_risk = features_df.groupby('user_community_louvain')['is_fraud'].mean().nlargest(10)
            fig.add_trace(go.Bar(x=[f'C{i}' for i in community_risk.index], 
                                y=list(community_risk.values),
                                marker_color='orange'),
                         row=2, col=1)

        # Centrality analysis
        centrality_cols = [col for col in features_df.columns if 'pagerank' in col]
        if centrality_cols:
            fig.add_trace(go.Box(y=features_df[features_df['is_fraud']==0][centrality_cols[0]], 
                                name='Normal', marker_color='lightblue'),
                         row=2, col=2)
            fig.add_trace(go.Box(y=features_df[features_df['is_fraud']==1][centrality_cols[0]], 
                                name='Fraud', marker_color='red'),
                         row=2, col=2)

        # Model performance summary
        if hasattr(detector, 'models') and detector.models:
            best_model = max(detector.models.items(), key=lambda x: x[1]['auc_score'])
            auc_score = best_model[1]['auc_score']

            fig.add_trace(go.Indicator(
                mode = "gauge+number+delta",
                value = auc_score,
                domain = {'x': [0, 1], 'y': [0, 1]},
                title = {'text': "Best Model AUC"},
                delta = {'reference': 0.5},
                gauge = {'axis': {'range': [None, 1]},
                        'bar': {'color': "darkblue"},
                        'steps': [
                            {'range': [0, 0.7], 'color': "lightgray"},
                            {'range': [0.7, 0.9], 'color': "yellow"},
                            {'range': [0.9, 1], 'color': "green"}],
                        'threshold': {'line': {'color': "red", 'width': 4},
                                     'thickness': 0.75,
                                     'value': 0.9}}),
                     row=3, col=2)

        fig.update_layout(title="Credit Card Fraud Detection Dashboard",
                         height=1000,
                         showlegend=False)

        if save_path:
            fig.write_html(save_path)
            print(f"Dashboard saved to {save_path}")

        return fig

    def plot_temporal_analysis(self, transactions_df, window_days=7):
        """Analyze fraud patterns over time"""

        if 'timestamp' in transactions_df.columns:
            transactions_df['date'] = pd.to_datetime(transactions_df['timestamp']).dt.date

            # Daily fraud rates
            daily_stats = transactions_df.groupby('date').agg({
                'is_fraud': ['count', 'sum', 'mean'],
                'amount': ['sum', 'mean']
            }).round(3)

            daily_stats.columns = ['total_transactions', 'fraud_count', 'fraud_rate',
                                  'total_amount', 'avg_amount']

            fig = make_subplots(rows=2, cols=2,
                               subplot_titles=('Daily Fraud Rate', 'Transaction Volume',
                                             'Average Transaction Amount', 'Fraud Detection Over Time'))

            # Daily fraud rate
            fig.add_trace(go.Scatter(x=daily_stats.index, y=daily_stats['fraud_rate'],
                                    mode='lines+markers', name='Fraud Rate',
                                    line=dict(color='red')), row=1, col=1)

            # Transaction volume
            fig.add_trace(go.Bar(x=daily_stats.index, y=daily_stats['total_transactions'],
                                name='Transaction Volume', marker_color='lightblue'), row=1, col=2)

            # Average amount
            fig.add_trace(go.Scatter(x=daily_stats.index, y=daily_stats['avg_amount'],
                                    mode='lines+markers', name='Avg Amount',
                                    line=dict(color='green')), row=2, col=1)

            # Cumulative fraud detection
            cumulative_fraud = daily_stats['fraud_count'].cumsum()
            fig.add_trace(go.Scatter(x=daily_stats.index, y=cumulative_fraud,
                                    mode='lines+markers', name='Cumulative Fraud',
                                    line=dict(color='orange')), row=2, col=2)

            fig.update_layout(title="Temporal Fraud Analysis", showlegend=True)
            return fig

        return None

# Example usage functions
def create_fraud_visualization_suite(detector, features_df, transactions_df):
    """Create complete visualization suite for fraud detection analysis"""

    viz = FraudVisualization()

    print("Creating comprehensive visualization suite...")

    # 1. Network graph visualization
    if detector.user_merchant_network:
        # Color nodes by type
        node_colors = {}
        for node in detector.user_merchant_network.nodes():
            if node.startswith('U_'):
                node_colors[node] = 'lightblue'  # Users
            else:
                node_colors[node] = 'lightgreen'  # Merchants

        network_fig = viz.plot_network_graph(
            detector.user_merchant_network, 
            node_colors=node_colors,
            title="User-Merchant Transaction Network"
        )
        network_fig.write_html("network_visualization.html")
        print("✓ Network visualization saved to network_visualization.html")

    # 2. Fraud patterns analysis
    centrality_features = [col for col in features_df.columns if any(x in col for x in ['pagerank', 'degree', 'betweenness'])]
    patterns_fig = viz.plot_fraud_patterns(features_df, centrality_features)
    patterns_fig.write_html("fraud_patterns.html")
    print("✓ Fraud patterns visualization saved to fraud_patterns.html")

    # 3. Model performance dashboard
    if hasattr(detector, 'models') and detector.models:
        y_true = features_df['is_fraud']
        y_pred_dict = {name: model['probabilities'] for name, model in detector.models.items()}

        performance_fig = viz.plot_model_performance(y_true, y_pred_dict)
        performance_fig.write_html("model_performance.html")
        print("✓ Model performance visualization saved to model_performance.html")

    # 4. Comprehensive dashboard
    dashboard_fig = viz.create_dashboard(detector, features_df)
    print("✓ Interactive dashboard saved to fraud_dashboard.html")

    # 5. Temporal analysis
    temporal_fig = viz.plot_temporal_analysis(transactions_df)
    if temporal_fig:
        temporal_fig.write_html("temporal_analysis.html")
        print("✓ Temporal analysis saved to temporal_analysis.html")

    print("\n🎉 Complete visualization suite created!")
    print("📊 Files generated:")
    print("  - network_visualization.html")
    print("  - fraud_patterns.html")
    print("  - model_performance.html")
    print("  - fraud_dashboard.html")
    print("  - temporal_analysis.html")

    return viz

if __name__ == "__main__":
    print("Fraud Visualization Module - Ready for use!")
    print("Import this module in your main script to create comprehensive visualizations")
