import numpy as np
import pandas as pd
import networkx as nx
from scipy.stats import entropy

def calculate_normalized_signaling_entropy(ppi_network, expression_matrix, method='degree'):
    """
    Calculate normalized local signaling entropy for each node in a PPI network
    Normalized to 0-1 scale using 1/log(k) where k is the degree of each node
    """
    # Convert to NetworkX graph if needed
    if not isinstance(ppi_network, nx.Graph):
        if isinstance(ppi_network, (np.ndarray, pd.DataFrame)):
            G = nx.from_numpy_array(ppi_network) if isinstance(ppi_network, np.ndarray) else nx.from_pandas_adjacency(ppi_network)
        else:
            raise ValueError("PPI network must be a NetworkX graph or adjacency matrix")
    else:
        G = ppi_network
    
    # Get node names from both PPI network and expression matrix
    ppi_nodes = set(G.nodes())
    expr_genes = set(expression_matrix.index)
    
    # Find common nodes (intersection)
    common_nodes = ppi_nodes.intersection(expr_genes)
    
    if len(common_nodes) == 0:
        print("Warning: No common nodes found between PPI network and expression matrix!")
        print(f"PPI nodes sample: {list(ppi_nodes)[:10]}")
        print(f"Expression genes sample: {list(expr_genes)[:10]}")
        return {}
    
    print(f"Found {len(common_nodes)} common nodes between PPI and expression data")
    
    # Filter both network and expression matrix to common nodes
    expression_filtered = expression_matrix.loc[list(common_nodes)]
    G_filtered = G.subgraph(common_nodes)
    
    entropies = {}
    
    if method == 'degree':
        # Degree-based local entropy with normalization
        for node in G_filtered.nodes():
            neighbors = list(G_filtered.neighbors(node))
            k = len(neighbors)  # degree of the node
            
            if k == 0:
                entropies[node] = 0
                continue
            
            # Get expression values for node and its neighbors
            if node in expression_filtered.index:
                node_expr = expression_filtered.loc[node].values.flatten()
            else:
                entropies[node] = 0
                continue
                
            neighbor_expr_list = []
            for neighbor in neighbors:
                if neighbor in expression_filtered.index:
                    neighbor_expr_list.append(expression_filtered.loc[neighbor].values.flatten())
            
            if neighbor_expr_list:
                neighbor_expr = np.concatenate(neighbor_expr_list)
                # Combine node and neighbor expression values
                all_expr = np.concatenate([node_expr, neighbor_expr])
                
                # Calculate probability distribution
                if np.sum(all_expr) > 0:
                    probs = all_expr / np.sum(all_expr)
                    # Add small epsilon to avoid log(0)
                    probs = probs + 1e-10
                    probs = probs / np.sum(probs)  # Re-normalize
                    
                    # Calculate raw entropy (this is NOT normalized by scipy)
                    raw_entropy = entropy(probs, base=2)
                    
                    # Normalize to 0-1 scale using 1/log2(k+1) 
                    # Adding 1 to avoid log(0) when k=0
                    max_possible_entropy = np.log2(k + 1)  # Maximum entropy for k+1 states
                    if max_possible_entropy > 0:
                        normalized_entropy = raw_entropy / max_possible_entropy
                    else:
                        normalized_entropy = 0
                    
                    entropies[node] = normalized_entropy
                else:
                    entropies[node] = 0
            else:
                entropies[node] = 0
                
    return entropies

def load_string_ppi_gene_names(file_path):
    """
    Load PPI network from STRING database - handles single column issue
    """
    # First, try to read with correct delimiter
    try:
        # Try reading with tab delimiter first
        df = pd.read_csv(file_path, sep='\t', low_memory=False)
        print("Successfully read with tab delimiter")
    except:
        # If tab fails, try space or other delimiters
        df = pd.read_csv(file_path, sep='\s+', low_memory=False)  # \s+ means any whitespace
        print("Read with whitespace delimiter")
    
    print("Columns in your STRING file:", df.columns.tolist())
    
    # If we still have the single column issue, fix it
    if len(df.columns) == 1 and 'protein1 protein2 combined_score' in df.columns[0]:
        # Split the single column by whitespace
        print("Fixing single column format...")
        # Split the single column by whitespace
        split_cols = df.iloc[:, 0].str.split('\s+', expand=True, n=2)  # Split into 3 parts
        split_cols.columns = ['protein1', 'protein2', 'combined_score']
        df = split_cols
        print("New columns:", df.columns.tolist())
    
    # Remove the '9606.' prefix to get gene names
    df['protein1'] = df['protein1'].str.replace('9606.', '', regex=False)
    df['protein2'] = df['protein2'].str.replace('9606.', '', regex=False)
    
    # Remove protein version numbers (like .1, .2, etc.)
    df['protein1'] = df['protein1'].str.split('.').str[0]
    df['protein2'] = df['protein2'].str.split('.').str[0]
    
    # Create network using protein1 and protein2 columns
    G = nx.from_pandas_edgelist(df, source='protein1', target='protein2')
    
    print(f"Loaded PPI network with {len(G.nodes())} nodes and {len(G.edges())} edges")
    print(f"Sample PPI nodes: {list(G.nodes())[:10]}")
    return G

def load_tpm_matrix(file_path):
    """
    Load TPM expression matrix
    """
    df = pd.read_csv(file_path, sep='\t', index_col=0)
    
    print(f"Loaded TPM matrix with {df.shape[0]} genes and {df.shape[1]} samples")
    print(f"Sample genes: {df.index[:10].tolist()}")
    return df

def calculate_bootstrap_confidence(ppi_network, expression_matrix, n_bootstrap=100):
    """
    Calculate bootstrap confidence intervals by sampling rows with replacement
    """
    print(f"Running bootstrap analysis with {n_bootstrap} iterations...")
    
    bootstrap_results = []
    
    for i in range(n_bootstrap):
        # Sample rows with replacement from expression matrix
        n_samples = expression_matrix.shape[0]
        sampled_indices = np.random.choice(n_samples, size=n_samples, replace=True)
        sampled_expr = expression_matrix.iloc[sampled_indices]
        
        # Calculate entropy for this bootstrap sample
        bootstrap_entropy = calculate_normalized_signaling_entropy(ppi_network, sampled_expr)
        bootstrap_results.append(bootstrap_entropy)
        
        if (i + 1) % 20 == 0:
            print(f"Bootstrap iteration {i + 1}/{n_bootstrap}")
    
    # Calculate statistics across bootstrap samples
    all_genes = set()
    for entropy_dict in bootstrap_results:
        all_genes.update(entropy_dict.keys())
    
    bootstrap_stats = {}
    for gene in all_genes:
        gene_entropies = [result.get(gene, 0) for result in bootstrap_results]
        bootstrap_stats[gene] = {
            'mean': np.mean(gene_entropies),
            'std': np.std(gene_entropies),
            'min': np.min(gene_entropies),
            'max': np.max(gene_entropies),
            'q25': np.percentile(gene_entropies, 25),
            'q75': np.percentile(gene_entropies, 75)
        }
    
    return bootstrap_results, bootstrap_stats

def calculate_permutation_confidence(ppi_network, expression_matrix, n_permutations=100, edge_change_ratio=0.1):
    """
    Calculate permutation confidence by randomly adding/removing edges
    """
    print(f"Running permutation analysis with {n_permutations} iterations...")
    
    original_edges = list(ppi_network.edges())
    original_nodes = list(ppi_network.nodes())
    
    permutation_results = []
    
    for i in range(n_permutations):
        # Create a copy of the network
        permuted_network = ppi_network.copy()
        
        # Calculate number of edges to change
        n_edges_to_change = int(len(original_edges) * edge_change_ratio)
        
        # Randomly remove some edges
        edges_to_remove = np.random.choice(len(original_edges), 
                                         size=min(n_edges_to_change, len(original_edges)), 
                                         replace=False)
        for idx in edges_to_remove:
            edge = original_edges[idx]
            if permuted_network.has_edge(*edge):
                permuted_network.remove_edge(*edge)
        
        # Randomly add some new edges
        n_nodes = len(original_nodes)
        for _ in range(n_edges_to_change // 2):  # Add fewer to avoid too many changes
            node1, node2 = np.random.choice(original_nodes, size=2, replace=False)
            if not permuted_network.has_edge(node1, node2) and node1 != node2:
                permuted_network.add_edge(node1, node2)
        
        # Calculate entropy for this permuted network
        permuted_entropy = calculate_normalized_signaling_entropy(permuted_network, expression_matrix)
        permutation_results.append(permuted_entropy)
        
        if (i + 1) % 20 == 0:
            print(f"Permutation iteration {i + 1}/{n_permutations}")
    
    # Calculate statistics across permutation samples
    all_genes = set()
    for entropy_dict in permutation_results:
        all_genes.update(entropy_dict.keys())
    
    permutation_stats = {}
    for gene in all_genes:
        gene_entropies = [result.get(gene, 0) for result in permutation_results]
        permutation_stats[gene] = {
            'mean': np.mean(gene_entropies),
            'std': np.std(gene_entropies),
            'min': np.min(gene_entropies),
            'max': np.max(gene_entropies),
            'q25': np.percentile(gene_entropies, 25),
            'q75': np.percentile(gene_entropies, 75)
        }
    
    return permutation_results, permutation_stats

def plot_confidence_analysis(original_entropies, bootstrap_stats, permutation_stats):
    """
    Plot confidence analysis results
    """
    import matplotlib.pyplot as plt
    import seaborn as sns
    
    genes = list(original_entropies.keys())
    if len(genes) == 0:
        print("No genes to plot")
        return
    
    # Sample some genes for plotting (to avoid overcrowding)
    plot_genes = genes[:min(20, len(genes))]
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # Plot 1: Original vs Bootstrap
    orig_vals = [original_entropies.get(g, 0) for g in plot_genes]
    boot_means = [bootstrap_stats.get(g, {}).get('mean', 0) for g in plot_genes]
    boot_stds = [bootstrap_stats.get(g, {}).get('std', 0) for g in plot_genes]
    
    axes[0,0].errorbar(range(len(plot_genes)), orig_vals, yerr=boot_stds, fmt='o', capsize=5)
    axes[0,0].set_title('Original vs Bootstrap Confidence (with std error bars)')
    axes[0,0].set_xlabel('Gene Index')
    axes[0,0].set_ylabel('Normalized Entropy')
    axes[0,0].set_xticks(range(len(plot_genes)))
    axes[0,0].set_xticklabels([g[:8] for g in plot_genes], rotation=45)
    
    # Plot 2: Bootstrap distribution
    bootstrap_all_values = []
    for gene in plot_genes:
        if gene in bootstrap_stats:
            gene_entropies = [result.get(gene, 0) for result in bootstrap_results if gene in result]
            bootstrap_all_values.extend(gene_entropies)
    
    axes[0,1].hist(bootstrap_all_values, bins=30, alpha=0.7)
    axes[0,1].set_title('Bootstrap Entropy Distribution')
    axes[0,1].set_xlabel('Normalized Entropy')
    axes[0,1].set_ylabel('Frequency')
    
    # Plot 3: Original vs Permutation
    perm_means = [permutation_stats.get(g, {}).get('mean', 0) for g in plot_genes]
    perm_stds = [permutation_stats.get(g, {}).get('std', 0) for g in plot_genes]
    
    axes[1,0].errorbar(range(len(plot_genes)), orig_vals, yerr=perm_stds, fmt='s', capsize=5)
    axes[1,0].set_title('Original vs Permutation Confidence (with std error bars)')
    axes[1,0].set_xlabel('Gene Index')
    axes[1,0].set_ylabel('Normalized Entropy')
    axes[1,0].set_xticks(range(len(plot_genes)))
    axes[1,0].set_xticklabels([g[:8] for g in plot_genes], rotation=45)
    
    # Plot 4: Permutation distribution
    permutation_all_values = []
    for gene in plot_genes:
        if gene in permutation_stats:
            gene_entropies = [result.get(gene, 0) for result in permutation_results if gene in result]
            permutation_all_values.extend(gene_entropies)
    
    axes[1,1].hist(permutation_all_values, bins=30, alpha=0.7, color='orange')
    axes[1,1].set_title('Permutation Entropy Distribution')
    axes[1,1].set_xlabel('Normalized Entropy')
    axes[1,1].set_ylabel('Frequency')
    
    plt.tight_layout()
    plt.savefig('confidence_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()

# MAIN CODE
if __name__ == "__main__":
    # UPDATE THESE PATHS TO YOUR ACTUAL FILE LOCATIONS
    string_file_path = "/home/harry/Downloads/9606.protein.links.v12.0.txt"  # STRING file path
    tpm_file_path = "/home/harry/Downloads/tpm_mat.csv"        # TPM matrix path
    
    try:
        # First, check your STRING file structure
        print("Checking STRING file structure...")
        
        # Try reading with different delimiters
        try:
            df_check = pd.read_csv(string_file_path, sep='\t', nrows=3)
            print("Successfully read with tab delimiter")
        except:
            try:
                df_check = pd.read_csv(string_file_path, sep='\s+', nrows=3)  # whitespace
                print("Successfully read with whitespace delimiter")
            except:
                print("Could not read file with standard delimiters")
                # Try manual parsing
                with open(string_file_path, 'r') as f:
                    for i, line in enumerate(f):
                        if i < 3:
                            print(f"Line {i}: {line.strip()}")
                        else:
                            break
                raise ValueError("Could not parse the file")
        
        print("Columns:", df_check.columns.tolist())
        print("First few rows:")
        print(df_check)
        
        # Load your data
        print("\nLoading PPI network...")
        ppi_network = load_string_ppi_gene_names(string_file_path)
        
        print("Loading TPM expression matrix...")
        tpm_matrix = load_tpm_matrix(tpm_file_path)
        
        # Calculate original entropies
        print("\nCalculating original normalized signaling entropies...")
        original_entropies = calculate_normalized_signaling_entropy(ppi_network, tpm_matrix, method='degree')
        
        # Display original results
        print(f"\nCalculated normalized entropy for {len(original_entropies)} nodes")
        if len(original_entropies) > 0:
            print("\nTop 10 nodes with highest normalized entropy:")
            sorted_entropies = sorted(original_entropies.items(), key=lambda x: x[1], reverse=True)
            for node, entropy_val in sorted_entropies[:10]:
                print(f"{node}: {entropy_val:.4f}")
        
        # Bootstrap analysis
        print("\nStarting bootstrap analysis...")
        global bootstrap_results  # Make it global so plot function can access it
        bootstrap_results, bootstrap_stats = calculate_bootstrap_confidence(
            ppi_network, tpm_matrix, n_bootstrap=100
        )
        
        # Display bootstrap results
        print("\nBootstrap Analysis Results:")
        high_variability_genes = []
        for gene, stats in list(bootstrap_stats.items())[:10]:  # Show first 10
            if stats['std'] > 0.1:  # High variability threshold
                high_variability_genes.append((gene, stats['std']))
            print(f"{gene}: mean={stats['mean']:.4f}, std={stats['std']:.4f}")
        
        if high_variability_genes:
            print(f"\nGenes with high bootstrap variability (std > 0.1): {len(high_variability_genes)}")
            for gene, std in high_variability_genes[:10]:
                print(f"  {gene}: std={std:.4f}")
        else:
            print("\nNo genes show high bootstrap variability (std > 0.1)")
        
        # Permutation analysis
        print("\nStarting permutation analysis...")
        global permutation_results  # Make it global so plot function can access it
        permutation_results, permutation_stats = calculate_permutation_confidence(
            ppi_network, tpm_matrix, n_permutations=100, edge_change_ratio=0.1
        )
        
        # Display permutation results
        print("\nPermutation Analysis Results:")
        network_sensitive_genes = []
        for gene, stats in list(permutation_stats.items())[:10]:  # Show first 10
            original_val = original_entropies.get(gene, 0)
            perm_std = stats['std']
            if perm_std > 0.1:  # High sensitivity to network changes
                network_sensitive_genes.append((gene, perm_std))
            print(f"{gene}: mean={stats['mean']:.4f}, std={stats['std']:.4f}")
        
        if network_sensitive_genes:
            print(f"\nGenes sensitive to network changes (std > 0.1): {len(network_sensitive_genes)}")
            for gene, std in network_sensitive_genes[:10]:
                print(f"  {gene}: std={std:.4f}")
        else:
            print("\nNo genes show high sensitivity to network changes (std > 0.1)")
        
        # Plot results
        print("\nGenerating confidence analysis plots...")
        plot_confidence_analysis(original_entropies, bootstrap_stats, permutation_stats)
        
        # Save results
        results_df = pd.DataFrame([
            {
                'Gene': gene,
                'Original_Entropy': original_entropies.get(gene, 0),
                'Bootstrap_Mean': bootstrap_stats.get(gene, {}).get('mean', 0),
                'Bootstrap_Std': bootstrap_stats.get(gene, {}).get('std', 0),
                'Permutation_Mean': permutation_stats.get(gene, {}).get('mean', 0),
                'Permutation_Std': permutation_stats.get(gene, {}).get('std', 0)
            }
            for gene in original_entropies.keys()
        ])
        
        results_df.to_csv('comprehensive_entropy_analysis.csv', index=False)
        print(f"\nComprehensive results saved to comprehensive_entropy_analysis.csv")
        
    except FileNotFoundError as e:
        print(f"File not found: {e}")
        print("Make sure to update the file paths in the code!")
    except Exception as e:
        print(f"Error occurred: {e}")
        import traceback
        traceback.print_exc()