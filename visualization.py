import matplotlib.pyplot as plt
import numpy as np
import os

def plot_gamma_analysis(sensitivity_results, gamma_scores):
    """Plot gamma sensitivity analysis results"""
    os.makedirs('plots', exist_ok=True)
    
    # Create figure with subplots
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
    
    # Plot 1: Gamma vs Accuracy
    gamma_values = list(gamma_scores.keys())
    accuracies = [scores['accuracy'] for scores in gamma_scores.values()]
    avg_compressions = [scores['avg_compression'] for scores in gamma_scores.values()]
    
    ax1.plot(gamma_values, accuracies, 'bo-', linewidth=2, markersize=8)
    ax1.set_xlabel('γ (Latency Sensitivity)')
    ax1.set_ylabel('Selection Accuracy (%)')
    ax1.set_title('Algorithm Selection Accuracy vs γ')
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim(0, 100)
    
    # Plot 2: Gamma vs Average Compression
    ax2.plot(gamma_values, avg_compressions, 'ro-', linewidth=2, markersize=8)
    ax2.set_xlabel('γ (Latency Sensitivity)')
    ax2.set_ylabel('Average Compression Ratio')
    ax2.set_title('Average Compression Achieved vs γ')
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Algorithm Selection Heatmap by Gamma
    patterns = list(sensitivity_results.keys())
    gamma_test_values = [0.1, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0]
    
    # Create algorithm choice matrix
    algorithm_map = {'rle': 0, 'huf': 1, 'bdi': 2, 'fpc': 3, 'zer': 4, 'non': 5}
    choice_matrix = np.zeros((len(patterns), len(gamma_test_values)))
    
    for i, pattern in enumerate(patterns):
        choices = sensitivity_results[pattern]['choices']
        for j, choice in enumerate(choices):
            choice_matrix[i, j] = algorithm_map.get(choice, 5)
    
    im = ax3.imshow(choice_matrix, cmap='tab10', aspect='auto', vmin=0, vmax=5)
    ax3.set_xticks(range(len(gamma_test_values)))
    ax3.set_xticklabels([f'γ={g}' for g in gamma_test_values])
    ax3.set_yticks(range(len(patterns)))
    ax3.set_yticklabels([p[:12] + '...' if len(p) > 12 else p for p in patterns], fontsize=8)
    ax3.set_title('Algorithm Selection by γ Value')
    ax3.set_xlabel('γ (Latency Sensitivity)')
    
    # Add colorbar for algorithm types
    cbar = plt.colorbar(im, ax=ax3)
    cbar.set_ticks(range(6))
    cbar.set_ticklabels(['RLE', 'Huffman', 'BDI', 'FPC', 'Zero', 'None'])
    
    # Plot 4: Entropy vs Algorithm Choice (for optimal gamma)
    optimal_gamma = max(gamma_scores.items(), key=lambda x: x[1]['accuracy'])[0]
    
    entropies = [sensitivity_results[p]['entropy'] for p in patterns]
    optimal_choices = []
    
    # Get choices for optimal gamma
    from data_generation import generate_cache_line_patterns
    from adaptive_policy import adaptive_compression_policy
    test_patterns = generate_cache_line_patterns()
    
    algorithm_colors = {
        'rle': 'red', 'huffman': 'blue', 'bdi': 'green', 
        'fpc': 'orange', 'zero': 'purple', 'none': 'gray'
    }
    
    for pattern_name, data in test_patterns:
        selected_method, _, _ = adaptive_compression_policy(data, gamma=optimal_gamma)
        optimal_choices.append(selected_method)
    
    # Scatter plot colored by algorithm choice
    for alg, color in algorithm_colors.items():
        alg_entropies = [entropies[i] for i, choice in enumerate(optimal_choices) if choice == alg]
        alg_indices = [i for i, choice in enumerate(optimal_choices) if choice == alg]
        if alg_entropies:
            ax4.scatter(alg_entropies, alg_indices, c=color, label=alg.upper(), s=50, alpha=0.7)
    
    ax4.set_xlabel('Shannon Entropy (bits/symbol)')
    ax4.set_ylabel('Pattern Index')
    ax4.set_title(f'Optimal Algorithm Selection (γ={optimal_gamma})')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('plots/gamma_sensitivity_analysis.png', dpi=300, bbox_inches='tight')
    # plt.show()
    print(f"Saved gamma sensitivity analysis plot (optimal γ = {optimal_gamma})")

def plot_gamma_efficiency_tradeoff(gamma_scores):
    """Plot the accuracy-compression tradeoff for different gamma values"""
    os.makedirs('plots', exist_ok=True)
    
    gamma_values = list(gamma_scores.keys())
    accuracies = [scores['accuracy'] for scores in gamma_scores.values()]
    avg_compressions = [scores['avg_compression'] for scores in gamma_scores.values()]
    
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Create scatter plot with gamma values as labels
    scatter = ax.scatter(avg_compressions, accuracies, s=100, c=gamma_values, 
                        cmap='viridis', alpha=0.7, edgecolors='black')
    
    # Add gamma value labels next to points
    for i, gamma in enumerate(gamma_values):
        ax.annotate(f'γ={gamma}', (avg_compressions[i], accuracies[i]), 
                   xytext=(5, 5), textcoords='offset points', fontsize=10)
    
    ax.set_xlabel('Average Compression Ratio Achieved')
    ax.set_ylabel('Algorithm Selection Accuracy (%)')
    ax.set_title('Accuracy vs Compression Tradeoff for Different γ Values')
    ax.grid(True, alpha=0.3)
    
    # Add colorbar
    cbar = plt.colorbar(scatter)
    cbar.set_label('γ (Latency Sensitivity)', rotation=270, labelpad=20)
    
    # Highlight optimal point
    optimal_gamma = max(gamma_scores.items(), key=lambda x: x[1]['accuracy'])[0]
    optimal_idx = gamma_values.index(optimal_gamma)
    ax.scatter(avg_compressions[optimal_idx], accuracies[optimal_idx], 
              s=200, c='red', marker='*', edgecolors='black', 
              label=f'Optimal (γ={optimal_gamma})')
    ax.legend()
    
    plt.tight_layout()
    plt.savefig('plots/gamma_efficiency_tradeoff.png', dpi=300, bbox_inches='tight')
    # plt.show()
    print("Saved gamma efficiency tradeoff plot")

def plot_entropy_compression_correlation(results):
    """Plot entropy vs compression ratio correlation with memory-appropriate algorithms"""
    os.makedirs('plots', exist_ok=True)
    
    entropies = [r['avg_entropy'] for r in results]
    huffman_ratios = [r['avg_ratio_huffman'] for r in results]
    rle_ratios = [r['avg_ratio_rle'] for r in results]
    bdi_ratios = [r['avg_ratio_bdi'] for r in results]
    fpc_ratios = [r['avg_ratio_fpc'] for r in results]
    
    plt.figure(figsize=(12, 8))
    plt.plot(entropies, huffman_ratios, 'o-', label='Huffman', linewidth=2, markersize=6)
    plt.plot(entropies, rle_ratios, 's-', label='RLE', linewidth=2, markersize=6)
    plt.plot(entropies, bdi_ratios, '^-', label='BDI', linewidth=2, markersize=6)
    plt.plot(entropies, fpc_ratios, 'd-', label='FPC', linewidth=2, markersize=6)
    plt.plot(entropies, cpack_ratios, 'p-', label='C-Pack', linewidth=2, markersize=8)
    
    plt.xlabel('Shannon Entropy (bits/symbol)')
    plt.ylabel('Compression Ratio')
    plt.title('Memory-Appropriate Algorithm Performance vs Entropy')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.yscale('log')
    plt.savefig('plots/entropy_compression_correlation.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("Saved entropy-compression correlation plot to plots/entropy_compression_correlation.png")

def plot_comparison_results(results):
    """Plot adaptive vs multiple memory-appropriate algorithm comparison"""
    os.makedirs('plots', exist_ok=True)
    
    patterns = [r['pattern'] for r in results]
    adaptive_ratios = [r['adaptive_ratio'] for r in results]
    huffman_ratios = [r['fixed_huffman'] for r in results]
    rle_ratios = [r['fixed_rle'] for r in results]
    bdi_ratios = [r['fixed_bdi'] for r in results]
    fpc_ratios = [r['fixed_fpc'] for r in results]
    zero_ratios = [r['fixed_zero'] for r in results]
    cpack_ratios = [r['fixed_cpack'] for r in results]
    
    x = np.arange(len(patterns))
    width = 0.12  # Narrower bars for more algorithms
    
    fig, ax = plt.subplots(figsize=(16, 8))
    
    # Create grouped bar chart with memory-appropriate algorithms
    ax.bar(x - 2.5*width, adaptive_ratios, width, label='Adaptive Policy', color='#1f77b4')
    ax.bar(x - 1.5*width, huffman_ratios, width, label='Huffman', color='#ff7f0e')
    ax.bar(x - 0.5*width, rle_ratios, width, label='RLE', color='#2ca02c')
    ax.bar(x + 0.5*width, bdi_ratios, width, label='BDI', color='#d62728')
    ax.bar(x + 1.5*width, fpc_ratios, width, label='FPC', color='#9467bd')
    ax.bar(x + 2.5*width, zero_ratios, width, label='Zero', color='#8c564b')
    ax.bar(x + 3.5*width, cpack_ratios, width, label='C-Pack', color='#e377c2')
    
    ax.set_xlabel('Data Pattern')
    ax.set_ylabel('Compression Ratio')
    ax.set_title('Comparing Memory Compression Schemes for Syntehtic Data Patterns')
    ax.set_xticks(x)
    ax.set_xticklabels(patterns, rotation=45, ha='right')
    ax.legend()
    ax.set_yscale('log')
    plt.tight_layout()
    plt.savefig('plots/adaptive_vs_fixed_memory_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("Saved adaptive vs fixed memory algorithm comparison plot")

def plot_algorithm_performance_by_entropy(results):
    """Plot memory-appropriate algorithms performance across entropy levels"""
    os.makedirs('plots', exist_ok=True)
    
    # Sort by entropy for cleaner plot
    sorted_results = sorted(results, key=lambda x: x['entropy'])
    
    entropies = [r['entropy'] for r in sorted_results]
    huffman_ratios = [r['fixed_huffman'] for r in sorted_results]
    rle_ratios = [r['fixed_rle'] for r in sorted_results]
    bdi_ratios = [r['fixed_bdi'] for r in sorted_results]
    fpc_ratios = [r['fixed_fpc'] for r in sorted_results]
    zero_ratios = [r['fixed_zero'] for r in sorted_results]
    cpack_ratios = [r['fixed_cpack'] for r in sorted_results]
    adaptive_ratios = [r['adaptive_ratio'] for r in sorted_results]
    
    plt.figure(figsize=(14, 10))
    plt.plot(entropies, huffman_ratios, 'o-', label='Huffman', linewidth=2, markersize=8)
    plt.plot(entropies, rle_ratios, 's-', label='RLE', linewidth=2, markersize=8)
    plt.plot(entropies, bdi_ratios, '^-', label='BDI', linewidth=2, markersize=8)
    plt.plot(entropies, fpc_ratios, 'd-', label='FPC', linewidth=2, markersize=8)
    plt.plot(entropies, zero_ratios, 'v-', label='Zero-Compression', linewidth=2, markersize=8)
    plt.plot(entropies, cpack_ratios, 'p-', label='C-Pack', linewidth=2, markersize=8)
    plt.plot(entropies, adaptive_ratios, 'X-', label='Adaptive', linewidth=3, markersize=10, color='black')
    
    plt.xlabel('Shannon Entropy (bits/symbol)')
    plt.ylabel('Compression Ratio')
    plt.title('Memory-Appropriate Algorithm Performance vs Data Entropy')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.yscale('log')  # Log scale to handle wide range of ratios
    plt.savefig('plots/memory_algorithm_performance_by_entropy.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("Saved memory algorithm performance by entropy plot")

def plot_memory_algorithm_heatmap(results):
    """Create heatmap showing which algorithm performs best for each pattern"""
    os.makedirs('plots', exist_ok=True)
    
    patterns = [r['pattern'] for r in results]
    algorithms = ['huffman', 'rle', 'bdi', 'fpc', 'zero']
    
    # Create matrix of compression ratios
    ratio_matrix = []
    for result in results:
        row = []
        for alg in algorithms:
            row.append(result[f'fixed_{alg}'])
        ratio_matrix.append(row)
    
    ratio_matrix = np.array(ratio_matrix)
    
    fig, ax = plt.subplots(figsize=(10, 12))
    im = ax.imshow(ratio_matrix, cmap='viridis', aspect='auto')
    
    # Set ticks and labels
    ax.set_xticks(np.arange(len(algorithms)))
    ax.set_yticks(np.arange(len(patterns)))
    ax.set_xticklabels([alg.upper() for alg in algorithms])
    ax.set_yticklabels(patterns)
    
    # Rotate the tick labels and set their alignment
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    
    # Add colorbar
    cbar = ax.figure.colorbar(im, ax=ax)
    cbar.ax.set_ylabel('Compression Ratio', rotation=-90, va="bottom")
    
    # Add text annotations
    for i in range(len(patterns)):
        for j in range(len(algorithms)):
            text = ax.text(j, i, f'{ratio_matrix[i, j]:.1f}',
                         ha="center", va="center", color="white" if ratio_matrix[i, j] < np.max(ratio_matrix)/2 else "black")
    
    ax.set_title("Memory Algorithm Performance Heatmap")
    fig.tight_layout()
    plt.savefig('plots/memory_algorithm_heatmap.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("Saved memory algorithm performance heatmap")

def plot_entropy_vs_best_algorithm(results):
    """Plot which algorithm performs best at different entropy levels"""
    os.makedirs('plots', exist_ok=True)
    
    entropies = []
    best_algorithms = []
    best_ratios = []
    
    algorithms = ['huffman', 'rle', 'bdi', 'fpc', 'zero']
    
    for result in results:
        entropy = result['entropy']
        ratios = {alg: result[f'fixed_{alg}'] for alg in algorithms}
        best_alg = max(ratios.items(), key=lambda x: x[1])
        
        entropies.append(entropy)
        best_algorithms.append(best_alg[0])
        best_ratios.append(best_alg[1])
    
    # Create color map for algorithms
    algorithm_colors = {
        'huffman': 'blue',
        'rle': 'red', 
        'bdi': 'green',
        'fpc': 'orange',
        'zero': 'purple'
    }
    
    colors = [algorithm_colors[alg] for alg in best_algorithms]
    
    plt.figure(figsize=(12, 8))
    scatter = plt.scatter(entropies, best_ratios, c=colors, s=100, alpha=0.7)
    
    # Create legend
    legend_elements = [plt.Line2D([0], [0], marker='o', color='w', 
                                 markerfacecolor=color, markersize=10, label=alg.upper())
                      for alg, color in algorithm_colors.items()]
    plt.legend(handles=legend_elements, title="Best Algorithm")
    
    plt.xlabel('Shannon Entropy (bits/symbol)')
    plt.ylabel('Best Compression Ratio')
    plt.title('Best Algorithm Selection vs Entropy Level')
    plt.grid(True, alpha=0.3)
    plt.yscale('log')
    plt.savefig('plots/entropy_vs_best_algorithm.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("Saved entropy vs best algorithm selection plot")

def plot_algorithm_efficiency_analysis(results):
    """Plot algorithm efficiency relative to theoretical entropy limits"""
    os.makedirs('plots', exist_ok=True)
    
    entropies = [r['entropy'] for r in results]
    patterns = [r['pattern'] for r in results]
    
    # Calculate theoretical compression limit (approximate)
    # For entropy H, theoretical limit is roughly 8/H for 8-bit symbols
    theoretical_limits = [8.0/max(h, 0.1) for h in entropies]
    
    algorithms = ['huffman', 'rle', 'bdi', 'fpc', 'zero']
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes = axes.flatten()
    
    for i, alg in enumerate(algorithms):
        actual_ratios = [r[f'fixed_{alg}'] for r in results]
        efficiencies = [actual/theoretical for actual, theoretical in zip(actual_ratios, theoretical_limits)]
        
        axes[i].scatter(entropies, efficiencies, alpha=0.7, s=60)
        axes[i].axhline(y=1.0, color='red', linestyle='--', alpha=0.5, label='Theoretical Limit')
        axes[i].set_xlabel('Shannon Entropy (bits/symbol)')
        axes[i].set_ylabel('Efficiency (Actual/Theoretical)')
        axes[i].set_title(f'{alg.upper()} Algorithm Efficiency')
        axes[i].grid(True, alpha=0.3)
        axes[i].legend()
        
        # Annotate outliers
        for j, (x, y) in enumerate(zip(entropies, efficiencies)):
            if y > 1.1:  # Above theoretical limit
                axes[i].annotate(patterns[j], (x, y), xytext=(5, 5), 
                               textcoords='offset points', fontsize=8)
    
    # Remove the extra subplot
    fig.delaxes(axes[5])
    
    plt.tight_layout()
    plt.savefig('plots/algorithm_efficiency_analysis.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("Saved algorithm efficiency analysis plot")

def plot_comprehensive_memory_analysis(results):
    """Create comprehensive analysis plot for memory-appropriate algorithms"""
    os.makedirs('plots', exist_ok=True)
    
    # Create subplot layout
    fig = plt.figure(figsize=(20, 16))
    
    # Plot 1: Algorithm performance vs entropy (top-left)
    ax1 = plt.subplot(2, 2, 1)
    sorted_results = sorted(results, key=lambda x: x['entropy'])
    entropies = [r['entropy'] for r in sorted_results]
    
    algorithms = ['huffman', 'rle', 'bdi', 'fpc', 'zero']
    colors = ['blue', 'red', 'green', 'orange', 'purple']
    
    for alg, color in zip(algorithms, colors):
        ratios = [r[f'fixed_{alg}'] for r in sorted_results]
        ax1.plot(entropies, ratios, 'o-', label=alg.upper(), color=color, linewidth=2, markersize=6)
    
    ax1.set_xlabel('Shannon Entropy (bits/symbol)')
    ax1.set_ylabel('Compression Ratio')
    ax1.set_title('Algorithm Performance vs Entropy')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.set_yscale('log')
    
    # Plot 2: Best algorithm selection (top-right)
    ax2 = plt.subplot(2, 2, 2)
    best_algorithms = []
    for result in results:
        ratios = {alg: result[f'fixed_{alg}'] for alg in algorithms}
        best_alg = max(ratios.items(), key=lambda x: x[1])[0]
        best_algorithms.append(best_alg)
    
    algorithm_counts = {alg: best_algorithms.count(alg) for alg in algorithms}
    ax2.pie(algorithm_counts.values(), labels=[alg.upper() for alg in algorithm_counts.keys()], 
           autopct='%1.1f%%', colors=colors[:len(algorithm_counts)])
    ax2.set_title('Best Algorithm Distribution')
    
    # Plot 3: Entropy distribution (bottom-left)
    ax3 = plt.subplot(2, 2, 3)
    ax3.hist([r['entropy'] for r in results], bins=15, alpha=0.7, color='skyblue', edgecolor='black')
    ax3.set_xlabel('Shannon Entropy (bits/symbol)')
    ax3.set_ylabel('Frequency')
    ax3.set_title('Entropy Distribution of Test Patterns')
    ax3.grid(True, alpha=0.3)
    
    # Plot 4: Compression ratio distribution (bottom-right)
    ax4 = plt.subplot(2, 2, 4)
    all_ratios = []
    labels = []
    for alg in algorithms:
        ratios = [r[f'fixed_{alg}'] for r in results]
        all_ratios.extend(ratios)
        labels.extend([alg.upper()] * len(ratios))
    
    # Create box plot
    algorithm_ratios = [[r[f'fixed_{alg}'] for r in results] for alg in algorithms]
    ax4.boxplot(algorithm_ratios, labels=[alg.upper() for alg in algorithms])
    ax4.set_ylabel('Compression Ratio')
    ax4.set_title('Compression Ratio Distributions')
    ax4.set_yscale('log')
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('plots/comprehensive_memory_analysis.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("Saved comprehensive memory analysis plot")