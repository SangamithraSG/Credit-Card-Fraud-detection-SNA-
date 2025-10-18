
import pandas as pd
import numpy as np
import networkx as nx
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score
import xgboost as xgb
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

class CreditCardFraudDetector:
    """
    Advanced Credit Card Fraud Detection using Social Network Analysis

    Based on research papers methodology including:
    - Multi-layer network construction
    - Centrality-based feature extraction
    - Community detection for fraud rings
    - Temporal network analysis
    """

    def __init__(self):
        self.transaction_network = None
        self.user_merchant_network = None
        self.user_similarity_network = None
        self.centrality_features = {}
        self.community_features = {}
        self.models = {}

    def generate_synthetic_data(self, n_users=1000, n_merchants=200, n_transactions=10000):
        """
        Generate synthetic credit card transaction data with embedded fraud patterns

        Based on research paper methodologies for creating realistic fraud scenarios
        """
        np.random.seed(42)

        # Generate users with profiles
        users = pd.DataFrame({
            'user_id': range(n_users),
            'age': np.random.normal(35, 12, n_users).astype(int).clip(18, 80),
            'income': np.random.exponential(50000, n_users).astype(int),
            'credit_score': np.random.normal(650, 100, n_users).astype(int).clip(300, 850),
            'account_age_months': np.random.exponential(24, n_users).astype(int).clip(1, 120)
        })

        # Generate merchants
        merchants = pd.DataFrame({
            'merchant_id': range(n_merchants),
            'category': np.random.choice(['grocery', 'gas', 'restaurant', 'online', 
                                        'retail', 'entertainment'], n_merchants),
            'avg_transaction': np.random.exponential(100, n_merchants),
            'risk_level': np.random.choice(['low', 'medium', 'high'], n_merchants, 
                                         p=[0.7, 0.25, 0.05])
        })

        # Generate normal transactions
        normal_transactions = []
        for _ in range(int(n_transactions * 0.95)):  # 95% normal transactions
            user_id = np.random.choice(users['user_id'])
            merchant_id = np.random.choice(merchants['merchant_id'])
            base_amount = merchants.loc[merchants['merchant_id'] == merchant_id, 'avg_transaction'].iloc[0]
            amount = max(5, np.random.normal(base_amount, base_amount * 0.3))

            normal_transactions.append({
                'transaction_id': len(normal_transactions),
                'user_id': user_id,
                'merchant_id': merchant_id,
                'amount': round(amount, 2),
                'timestamp': datetime.now() - timedelta(days=np.random.randint(0, 30)),
                'is_fraud': 0
            })

        # Generate fraudulent transactions (fraud rings and patterns)
        fraud_transactions = []

        # Create fraud ring 1: Tightly connected fraudulent accounts
        fraud_ring_1 = np.random.choice(users['user_id'], 20, replace=False)
        fraud_merchants = np.random.choice(merchants['merchant_id'], 5, replace=False)

        for _ in range(int(n_transactions * 0.03)):  # 3% fraud ring transactions
            user_id = np.random.choice(fraud_ring_1)
            merchant_id = np.random.choice(fraud_merchants)
            amount = np.random.uniform(500, 2000)  # Higher amounts for fraud

            fraud_transactions.append({
                'transaction_id': len(normal_transactions) + len(fraud_transactions),
                'user_id': user_id,
                'merchant_id': merchant_id,
                'amount': round(amount, 2),
                'timestamp': datetime.now() - timedelta(days=np.random.randint(0, 7)),
                'is_fraud': 1
            })

        # Create isolated fraud cases
        for _ in range(int(n_transactions * 0.02)):  # 2% isolated fraud
            user_id = np.random.choice(users['user_id'])
            merchant_id = np.random.choice(merchants['merchant_id'])
            amount = np.random.uniform(1000, 5000)

            fraud_transactions.append({
                'transaction_id': len(normal_transactions) + len(fraud_transactions),
                'user_id': user_id,
                'merchant_id': merchant_id,
                'amount': round(amount, 2),
                'timestamp': datetime.now() - timedelta(days=np.random.randint(0, 30)),
                'is_fraud': 1
            })

        # Combine all transactions
        all_transactions = normal_transactions + fraud_transactions
        transactions_df = pd.DataFrame(all_transactions)

        print(f"Generated {len(transactions_df)} transactions:")
        print(f"- Normal: {len(normal_transactions)} ({len(normal_transactions)/len(transactions_df)*100:.1f}%)")
        print(f"- Fraudulent: {len(fraud_transactions)} ({len(fraud_transactions)/len(transactions_df)*100:.1f}%)")

        return transactions_df, users, merchants

    def build_networks(self, transactions_df):
        """
        Build multiple network representations from transaction data

        Implementation of network construction methods from research papers
        """
        print("\n=== Building Network Structures ===")

        # 1. User-Merchant Bipartite Network
        self.user_merchant_network = nx.Graph()

        # Add nodes with attributes
        for _, row in transactions_df.iterrows():
            user_id = f"U_{row['user_id']}"
            merchant_id = f"M_{row['merchant_id']}"

            # Add user node
            if user_id not in self.user_merchant_network:
                self.user_merchant_network.add_node(user_id, 
                                                   node_type='user', 
                                                   user_id=row['user_id'])

            # Add merchant node
            if merchant_id not in self.user_merchant_network:
                self.user_merchant_network.add_node(merchant_id, 
                                                   node_type='merchant',
                                                   merchant_id=row['merchant_id'])

            # Add/update edge with transaction info
            if self.user_merchant_network.has_edge(user_id, merchant_id):
                self.user_merchant_network[user_id][merchant_id]['weight'] += 1
                self.user_merchant_network[user_id][merchant_id]['total_amount'] += row['amount']
                self.user_merchant_network[user_id][merchant_id]['fraud_count'] += row['is_fraud']
            else:
                self.user_merchant_network.add_edge(user_id, merchant_id,
                                                  weight=1,
                                                  total_amount=row['amount'],
                                                  fraud_count=row['is_fraud'])

        # 2. User Similarity Network (based on shared merchants)
        self.user_similarity_network = nx.Graph()

        # Get users and their merchants
        user_merchants = transactions_df.groupby('user_id')['merchant_id'].apply(set).to_dict()

        users = list(user_merchants.keys())
        for i, user1 in enumerate(users):
            for user2 in users[i+1:]:
                shared_merchants = len(user_merchants[user1] & user_merchants[user2])
                if shared_merchants >= 2:  # Minimum 2 shared merchants
                    jaccard_similarity = shared_merchants / len(user_merchants[user1] | user_merchants[user2])
                    if jaccard_similarity > 0.1:  # Minimum similarity threshold
                        self.user_similarity_network.add_edge(f"U_{user1}", f"U_{user2}",
                                                             weight=jaccard_similarity,
                                                             shared_merchants=shared_merchants)

        print(f"User-Merchant Network: {self.user_merchant_network.number_of_nodes()} nodes, {self.user_merchant_network.number_of_edges()} edges")
        print(f"User Similarity Network: {self.user_similarity_network.number_of_nodes()} nodes, {self.user_similarity_network.number_of_edges()} edges")

        return self.user_merchant_network, self.user_similarity_network

    def calculate_centrality_measures(self, network, network_name):
        """
        Calculate multiple centrality measures as described in research papers

        Includes: PageRank, Betweenness, Closeness, Degree, Eigenvector centralities
        """
        print(f"\n=== Calculating Centrality Measures for {network_name} ===")

        centralities = {}

        # PageRank Centrality (most important from research papers)
        print("Computing PageRank centrality...")
        centralities['pagerank'] = nx.pagerank(network, weight='weight')

        # Degree Centrality
        print("Computing Degree centrality...")
        centralities['degree'] = nx.degree_centrality(network)

        # Betweenness Centrality (for bridge detection)
        print("Computing Betweenness centrality...")
        centralities['betweenness'] = nx.betweenness_centrality(network, weight='weight')

        # Closeness Centrality
        print("Computing Closeness centrality...")
        if nx.is_connected(network):
            centralities['closeness'] = nx.closeness_centrality(network, distance='weight')
        else:
            # For disconnected graphs, calculate for largest component
            largest_cc = max(nx.connected_components(network), key=len)
            subgraph = network.subgraph(largest_cc)
            closeness_full = {node: 0 for node in network.nodes()}
            closeness_component = nx.closeness_centrality(subgraph, distance='weight')
            closeness_full.update(closeness_component)
            centralities['closeness'] = closeness_full

        # Eigenvector Centrality (quality of connections)
        print("Computing Eigenvector centrality...")
        try:
            centralities['eigenvector'] = nx.eigenvector_centrality(network, weight='weight', max_iter=1000)
        except:
            # Fallback if convergence issues
            centralities['eigenvector'] = {node: 0 for node in network.nodes()}

        return centralities

    def detect_communities(self, network, network_name):
        """
        Implement community detection algorithms from research papers

        Uses Louvain method and Label Propagation for fraud ring detection
        """
        print(f"\n=== Community Detection for {network_name} ===")

        communities = {}

        # Louvain Community Detection (most cited in research)
        try:
            import networkx.algorithms.community as nx_comm
            louvain_communities = nx_comm.louvain_communities(network, weight='weight', seed=42)

            # Convert to node-community mapping
            louvain_dict = {}
            for i, community in enumerate(louvain_communities):
                for node in community:
                    louvain_dict[node] = i

            communities['louvain'] = louvain_dict
            print(f"Louvain detected {len(louvain_communities)} communities")

        except ImportError:
            print("Louvain community detection not available")
            communities['louvain'] = {node: 0 for node in network.nodes()}

        # Label Propagation Algorithm
        try:
            label_prop_communities = nx_comm.label_propagation_communities(network)
            label_prop_dict = {}
            for i, community in enumerate(label_prop_communities):
                for node in community:
                    label_prop_dict[node] = i

            communities['label_propagation'] = label_prop_dict
            print(f"Label Propagation detected {len(list(label_prop_communities))} communities")

        except:
            communities['label_propagation'] = {node: 0 for node in network.nodes()}

        return communities

    def extract_network_features(self, transactions_df):
        """
        Extract comprehensive network features for machine learning

        Combines centrality measures, community features, and network statistics
        """
        print("\n=== Extracting Network Features ===")

        # Calculate centralities for both networks
        um_centralities = self.calculate_centrality_measures(self.user_merchant_network, "User-Merchant")
        us_centralities = self.calculate_centrality_measures(self.user_similarity_network, "User-Similarity")

        # Detect communities
        um_communities = self.detect_communities(self.user_merchant_network, "User-Merchant")
        us_communities = self.detect_communities(self.user_similarity_network, "User-Similarity")

        # Create feature matrix
        features_list = []

        # Process each transaction to extract features
        for _, row in transactions_df.iterrows():
            user_node = f"U_{row['user_id']}"
            merchant_node = f"M_{row['merchant_id']}"

            features = {
                'transaction_id': row['transaction_id'],
                'user_id': row['user_id'],
                'merchant_id': row['merchant_id'],
                'amount': row['amount'],
                'is_fraud': row['is_fraud']
            }

            # User-Merchant Network Features
            if user_node in um_centralities['pagerank']:
                features.update({
                    'user_pagerank_um': um_centralities['pagerank'][user_node],
                    'user_degree_um': um_centralities['degree'][user_node],
                    'user_betweenness_um': um_centralities['betweenness'][user_node],
                    'user_closeness_um': um_centralities['closeness'][user_node],
                    'user_eigenvector_um': um_centralities['eigenvector'][user_node],
                })
            else:
                features.update({
                    'user_pagerank_um': 0, 'user_degree_um': 0, 'user_betweenness_um': 0,
                    'user_closeness_um': 0, 'user_eigenvector_um': 0
                })

            if merchant_node in um_centralities['pagerank']:
                features.update({
                    'merchant_pagerank_um': um_centralities['pagerank'][merchant_node],
                    'merchant_degree_um': um_centralities['degree'][merchant_node],
                    'merchant_betweenness_um': um_centralities['betweenness'][merchant_node],
                })
            else:
                features.update({
                    'merchant_pagerank_um': 0, 'merchant_degree_um': 0, 'merchant_betweenness_um': 0
                })

            # User Similarity Network Features
            if user_node in us_centralities['pagerank']:
                features.update({
                    'user_pagerank_us': us_centralities['pagerank'][user_node],
                    'user_degree_us': us_centralities['degree'][user_node],
                    'user_betweenness_us': us_centralities['betweenness'][user_node],
                })
            else:
                features.update({
                    'user_pagerank_us': 0, 'user_degree_us': 0, 'user_betweenness_us': 0
                })

            # Community Features
            features.update({
                'user_community_louvain': um_communities['louvain'].get(user_node, -1),
                'user_community_labelprop': um_communities['label_propagation'].get(user_node, -1),
            })

            # Local Network Statistics
            if self.user_merchant_network.has_node(user_node):
                user_neighbors = list(self.user_merchant_network.neighbors(user_node))
                features['user_network_degree'] = len(user_neighbors)

                # Calculate fraud exposure (neighboring fraud rate)
                fraud_exposure = 0
                if user_neighbors:
                    fraud_edges = 0
                    total_edges = len(user_neighbors)
                    for neighbor in user_neighbors:
                        if self.user_merchant_network[user_node][neighbor].get('fraud_count', 0) > 0:
                            fraud_edges += 1
                    fraud_exposure = fraud_edges / total_edges
                features['fraud_exposure'] = fraud_exposure
            else:
                features.update({'user_network_degree': 0, 'fraud_exposure': 0})

            features_list.append(features)

        features_df = pd.DataFrame(features_list)

        print(f"Extracted {len(features_df.columns)-5} network features for {len(features_df)} transactions")
        return features_df

    def train_models(self, features_df):
        """
        Train multiple machine learning models with network features

        Implements ensemble approach mentioned in research papers
        """
        print("\n=== Training Machine Learning Models ===")

        # Prepare features and target
        feature_cols = [col for col in features_df.columns if col not in 
                       ['transaction_id', 'user_id', 'merchant_id', 'is_fraud']]

        X = features_df[feature_cols]
        y = features_df['is_fraud']

        # Handle missing values
        X = X.fillna(0)

        # Split data
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, 
                                                           stratify=y, random_state=42)

        print(f"Training set: {len(X_train)} transactions")
        print(f"Test set: {len(X_test)} transactions")
        print(f"Fraud rate - Train: {y_train.mean():.3f}, Test: {y_test.mean():.3f}")

        # Model 1: Random Forest (baseline)
        print("\nTraining Random Forest...")
        rf_model = RandomForestClassifier(n_estimators=100, random_state=42, 
                                        class_weight='balanced')
        rf_model.fit(X_train, y_train)
        rf_pred = rf_model.predict(X_test)
        rf_prob = rf_model.predict_proba(X_test)[:, 1]

        # Model 2: XGBoost (advanced ensemble)
        print("Training XGBoost...")
        xgb_model = xgb.XGBClassifier(n_estimators=100, random_state=42,
                                     scale_pos_weight=len(y_train[y_train==0])/len(y_train[y_train==1]))
        xgb_model.fit(X_train, y_train)
        xgb_pred = xgb_model.predict(X_test)
        xgb_prob = xgb_model.predict_proba(X_test)[:, 1]

        # Store models and results
        self.models = {
            'random_forest': {
                'model': rf_model,
                'predictions': rf_pred,
                'probabilities': rf_prob,
                'auc_score': roc_auc_score(y_test, rf_prob)
            },
            'xgboost': {
                'model': xgb_model,
                'predictions': xgb_pred,
                'probabilities': xgb_prob,
                'auc_score': roc_auc_score(y_test, xgb_prob)
            }
        }

        # Print results
        print("\n=== Model Performance ===")
        print("Random Forest:")
        print(classification_report(y_test, rf_pred))
        print(f"AUC Score: {self.models['random_forest']['auc_score']:.4f}")

        print("\nXGBoost:")
        print(classification_report(y_test, xgb_pred))
        print(f"AUC Score: {self.models['xgboost']['auc_score']:.4f}")

        # Feature importance analysis
        print("\n=== Top 10 Most Important Features (XGBoost) ===")
        feature_importance = pd.DataFrame({
            'feature': X.columns,
            'importance': xgb_model.feature_importances_
        }).sort_values('importance', ascending=False)

        print(feature_importance.head(10).to_string(index=False))

        return X_test, y_test, feature_importance

    def analyze_fraud_patterns(self, features_df):
        """
        Analyze detected fraud patterns using network analysis

        Implements pattern analysis methods from research papers
        """
        print("\n=== Fraud Pattern Analysis ===")

        # Fraud vs Normal transaction network statistics
        fraud_transactions = features_df[features_df['is_fraud'] == 1]
        normal_transactions = features_df[features_df['is_fraud'] == 0]

        print(f"\nTransactions breakdown:")
        print(f"- Total transactions: {len(features_df)}")
        print(f"- Fraudulent: {len(fraud_transactions)} ({len(fraud_transactions)/len(features_df)*100:.1f}%)")
        print(f"- Normal: {len(normal_transactions)} ({len(normal_transactions)/len(features_df)*100:.1f}%)")

        # Compare network features between fraud and normal
        network_features = ['user_pagerank_um', 'user_degree_um', 'user_betweenness_um', 
                          'merchant_pagerank_um', 'fraud_exposure']

        print("\n=== Network Feature Comparison (Mean values) ===")
        comparison = pd.DataFrame({
            'Feature': network_features,
            'Fraud': [fraud_transactions[feat].mean() for feat in network_features],
            'Normal': [normal_transactions[feat].mean() for feat in network_features],
        })
        comparison['Ratio'] = comparison['Fraud'] / (comparison['Normal'] + 1e-8)
        print(comparison.round(4).to_string(index=False))

        # Community analysis for fraud detection
        print("\n=== Community Analysis ===")
        community_fraud_rate = fraud_transactions.groupby('user_community_louvain').size() / \
                             features_df.groupby('user_community_louvain').size()

        high_risk_communities = community_fraud_rate[community_fraud_rate > community_fraud_rate.mean() + 2*community_fraud_rate.std()]

        print(f"Total communities detected: {features_df['user_community_louvain'].nunique()}")
        print(f"High-risk communities (>2 std above mean): {len(high_risk_communities)}")

        if len(high_risk_communities) > 0:
            print("High-risk community details:")
            for comm_id, fraud_rate in high_risk_communities.head(5).items():
                community_size = (features_df['user_community_louvain'] == comm_id).sum()
                print(f"  Community {comm_id}: {fraud_rate:.3f} fraud rate, {community_size} members")

        return comparison, high_risk_communities

# Example usage and demonstration
if __name__ == "__main__":
    print("=== CREDIT CARD FRAUD DETECTION USING SOCIAL NETWORK ANALYSIS ===")
    print("=== Implementation based on Research Papers ===\n")

    # Initialize detector
    detector = CreditCardFraudDetector()

    # Generate synthetic data
    print("Step 1: Generating synthetic transaction data...")
    transactions_df, users_df, merchants_df = detector.generate_synthetic_data(
        n_users=800, n_merchants=150, n_transactions=8000
    )

    # Build networks
    print("\nStep 2: Building network structures...")
    user_merchant_net, user_similarity_net = detector.build_networks(transactions_df)

    # Extract network features
    print("\nStep 3: Extracting network features...")
    features_df = detector.extract_network_features(transactions_df)

    # Train models
    print("\nStep 4: Training machine learning models...")
    X_test, y_test, feature_importance = detector.train_models(features_df)

    # Analyze patterns
    print("\nStep 5: Analyzing fraud patterns...")
    comparison, high_risk_communities = detector.analyze_fraud_patterns(features_df)

    print("\n=== PROJECT SUMMARY ===")
    print("✓ Successfully implemented Social Network Analysis for Credit Card Fraud Detection")
    print("✓ Generated synthetic data with realistic fraud patterns")
    print("✓ Built multi-layer network structures (User-Merchant, User-Similarity)")
    print("✓ Calculated multiple centrality measures (PageRank, Betweenness, Degree, etc.)")
    print("✓ Implemented community detection algorithms (Louvain, Label Propagation)")
    print("✓ Trained ensemble machine learning models (Random Forest, XGBoost)")
    print("✓ Analyzed fraud patterns and high-risk communities")
    print("\nThis implementation demonstrates advanced SNA techniques for fraud detection")
    print("suitable for a final-year project with strong research foundation.")
