import numpy as np
from gap_parser import GAPTraceParser
from entropy_analysis import compute_multi_scale_entropy
from compression import measure_compression_ratio
import matplotlib.pyplot as plt
import os
import pandas as pd


def plot_gap_adaptive_analysis(all_results, output_suffix=""):
    """Plot GAP adaptive compression analysis with proper naming"""
    import matplotlib.pyplot as plt
    os.makedirs('plots', exist_ok=True)
    
    all_blocks = []
    for benchmark_name, results in all_results.items():
        all_blocks.extend(results)
    
    if not all_blocks:
        return
    
    # Create a descriptive filename
    algorithms = list(set([b['algorithm'] for b in all_blocks]))
    scales = list(set([b['scale'] for b in all_blocks]))
    degrees = list(set([b['degree'] for b in all_blocks]))
    
    filename_parts = []
    if len(algorithms) == 1:
        filename_parts.append(f"alg_{algorithms[0]}")
    else:
        filename_parts.append(f"algs_{'-'.join(sorted(algorithms))}")
    
    if len(scales) == 1:
        filename_parts.append(f"scale_{scales[0]}")
    else:
        filename_parts.append(f"scales_{min(scales)}-{max(scales)}")
        
    if len(degrees) == 1:
        filename_parts.append(f"deg_{degrees[0]}")
    else:
        filename_parts.append(f"degs_{min(degrees)}-{max(degrees)}")
    
    if output_suffix:
        filename_parts.append(output_suffix)
    
    filename = "_".join(filename_parts)
    
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
    
    # Plot 1: Prediction accuracy vs entropy
    entropies = [b['1_byte'] for b in all_blocks]
    correct = [1 if b['prediction_correct'] else 0 for b in all_blocks]
    
    ax1.scatter(entropies, correct, alpha=0.6, s=30)
    ax1.set_xlabel('Shannon Entropy (bits/symbol)')
    ax1.set_ylabel('Prediction Correct (1=Yes, 0=No)')
    ax1.set_title(f'GAP: Prediction Accuracy vs Entropy\n{len(algorithms)} algs, {len(all_blocks)} blocks')
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Algorithm selection frequency
    predicted_methods = [b['predicted_method'] for b in all_blocks]
    actual_methods = [b['actual_best_method'] for b in all_blocks]
    
    from collections import Counter
    pred_counts = Counter(predicted_methods)
    actual_counts = Counter(actual_methods)
    
    methods = list(set(list(pred_counts.keys()) + list(actual_counts.keys())))
    pred_vals = [pred_counts.get(m, 0) for m in methods]
    actual_vals = [actual_counts.get(m, 0) for m in methods]
    
    x = np.arange(len(methods))
    width = 0.35
    
    ax2.bar(x - width/2, pred_vals, width, label='Predicted', alpha=0.7)
    ax2.bar(x + width/2, actual_vals, width, label='Actual Best', alpha=0.7)
    ax2.set_xlabel('Compression Method')
    ax2.set_ylabel('Frequency')
    ax2.set_title('GAP: Predicted vs Actual Method Selection')
    ax2.set_xticks(x)
    ax2.set_xticklabels(methods, rotation=45)
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Entropy distribution by graph algorithm
    algorithms = list(set([b['algorithm'] for b in all_blocks]))
    colors = plt.cm.Set1(np.linspace(0, 1, len(algorithms)))
    
    for i, alg in enumerate(algorithms):
        alg_entropies = [b['1_byte'] for b in all_blocks if b['algorithm'] == alg]
        ax3.hist(alg_entropies, bins=15, alpha=0.6, label=alg, density=True, color=colors[i])
    
    ax3.set_xlabel('Shannon Entropy (bits/symbol)')
    ax3.set_ylabel('Density')
    ax3.set_title('GAP: Entropy Distribution by Algorithm')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # Plot 4: Compression effectiveness
    predicted_ratios = []
    actual_ratios = []
    for block in all_blocks:
        # Safe method mapping
        method_to_ratio = {
            'huffman': block['huffman'],
            'rle': block['rle'],
            'bdi': block['bdi'],
            'fpc': block['fpc'],
            'zero': block['zero'],
            'cpack': block['cpack'],
            'none': 1.0
        }
        
        predicted_method = block['predicted_method']
        predicted_ratio = method_to_ratio.get(predicted_method, 1.0)
        
        predicted_ratios.append(predicted_ratio)
        actual_ratios.append(block['actual_best_ratio'])
    
    ax4.scatter(actual_ratios, predicted_ratios, alpha=0.6, s=30)
    ax4.plot([1, max(actual_ratios)], [1, max(actual_ratios)], 'r--', label='Perfect Prediction')
    ax4.set_xlabel('Actual Best Compression Ratio')
    ax4.set_ylabel('Predicted Method Ratio')
    ax4.set_title('GAP: Predicted vs Actual Compression')
    ax4.set_xscale('log')
    ax4.set_yscale('log')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'plots/gap_adaptive_analysis_{filename}.png', dpi=300, bbox_inches='tight')
    print(f"Saved GAP adaptive compression analysis plot: gap_adaptive_analysis_{filename}.png")


def plot_gap_method_selection(all_results, output_suffix=""):
    """Plot predicted vs actual method selection frequency"""
    os.makedirs('plots', exist_ok=True)
    
    all_blocks = []
    for benchmark_name, results in all_results.items():
        all_blocks.extend(results)
    
    if not all_blocks:
        return
    
    # Create filename
    algorithms = list(set([b['algorithm'] for b in all_blocks]))
    scales = list(set([b['scale'] for b in all_blocks]))
    degrees = list(set([b['degree'] for b in all_blocks]))
    
    filename_parts = []
    if len(algorithms) == 1:
        filename_parts.append(f"alg_{algorithms[0]}")
    else:
        filename_parts.append(f"algs_{'-'.join(sorted(algorithms))}")
    
    if len(scales) == 1:
        filename_parts.append(f"scale_{scales[0]}")
    else:
        filename_parts.append(f"scales_{min(scales)}-{max(scales)}")
        
    if len(degrees) == 1:
        filename_parts.append(f"deg_{degrees[0]}")
    else:
        filename_parts.append(f"degs_{min(degrees)}-{max(degrees)}")
    
    if output_suffix:
        filename_parts.append(output_suffix)
    
    filename = "_".join(filename_parts)
    
    # Plot: Algorithm selection frequency
    plt.figure(figsize=(10, 6))
    
    predicted_methods = [b['predicted_method'] for b in all_blocks]
    actual_methods = [b['actual_best_method'] for b in all_blocks]
    
    from collections import Counter
    pred_counts = Counter(predicted_methods)
    actual_counts = Counter(actual_methods)
    
    methods = list(set(list(pred_counts.keys()) + list(actual_counts.keys())))
    pred_vals = [pred_counts.get(m, 0) for m in methods]
    actual_vals = [actual_counts.get(m, 0) for m in methods]
    
    x = np.arange(len(methods))
    width = 0.35
    
    plt.bar(x - width/2, pred_vals, width, label='Predicted', alpha=0.7)
    plt.bar(x + width/2, actual_vals, width, label='Actual Best', alpha=0.7)
    plt.xlabel('Compression Method')
    plt.ylabel('Frequency')
    plt.title(f'GAP: Predicted vs Actual Method Selection\n{len(algorithms)} algorithms, {len(all_blocks)} blocks')
    plt.xticks(x, methods, rotation=45)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    plt.savefig(f'plots/gap_method_selection_{filename}.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved GAP method selection plot: gap_method_selection_{filename}.png")

def plot_gap_entropy_distribution(all_results, output_suffix=""):
    """Plot entropy distribution by graph algorithm"""
    os.makedirs('plots', exist_ok=True)
    
    all_blocks = []
    for benchmark_name, results in all_results.items():
        all_blocks.extend(results)
    
    if not all_blocks:
        return
    
    # Create filename
    algorithms = list(set([b['algorithm'] for b in all_blocks]))
    scales = list(set([b['scale'] for b in all_blocks]))
    degrees = list(set([b['degree'] for b in all_blocks]))
    
    filename_parts = []
    if len(algorithms) == 1:
        filename_parts.append(f"alg_{algorithms[0]}")
    else:
        filename_parts.append(f"algs_{'-'.join(sorted(algorithms))}")
    
    if len(scales) == 1:
        filename_parts.append(f"scale_{scales[0]}")
    else:
        filename_parts.append(f"scales_{min(scales)}-{max(scales)}")
        
    if len(degrees) == 1:
        filename_parts.append(f"deg_{degrees[0]}")
    else:
        filename_parts.append(f"degs_{min(degrees)}-{max(degrees)}")
    
    if output_suffix:
        filename_parts.append(output_suffix)
    
    filename = "_".join(filename_parts)
    
    # Plot: Entropy distribution by graph algorithm
    plt.figure(figsize=(10, 6))
    
    algorithms = list(set([b['algorithm'] for b in all_blocks]))
    colors = plt.cm.Set1(np.linspace(0, 1, len(algorithms)))
    
    for i, alg in enumerate(algorithms):
        alg_entropies = [b['1_byte'] for b in all_blocks if b['algorithm'] == alg]
        plt.hist(alg_entropies, bins=15, alpha=0.6, label=alg, density=True, color=colors[i])
    
    plt.xlabel('Shannon Entropy (bits/symbol)')
    plt.ylabel('Density')
    plt.title(f'GAP: Entropy Distribution by Algorithm\n{len(algorithms)} algorithms, {len(all_blocks)} blocks')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    plt.savefig(f'plots/gap_entropy_distribution_{filename}.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved GAP entropy distribution plot: gap_entropy_distribution_{filename}.png")

def analyze_gap_benchmarks(trace_files_with_info, output_suffix=""):
    """Analyze GAP benchmark memory traces with memory-appropriate algorithms"""
    all_results = {}
    
    print(f"\n=== Analyzing {len(trace_files_with_info)} GAP Benchmark Files ===")
    
    for file_path, trace_info in trace_files_with_info:
        # Create benchmark name with metadata
        algorithm = trace_info['algorithm']
        scale = trace_info['scale']
        degree = trace_info['degree']
        benchmark_name = f"{algorithm}_s{scale}_d{degree}"
        
        print(f"\n=== Analyzing {benchmark_name} ===")
        print(f"Algorithm: {algorithm}, Scale: {scale}, Average Degree: {degree}")
        
        # Parse trace
        parser = GAPTraceParser(file_path)
        gap_patterns = parser.parse_trace()
        
        if not gap_patterns:
            print(f"No usable patterns found in {file_path}")
            continue
        
        # Analyze each memory block with memory-appropriate algorithms
        results = []
        for pattern_name, data in gap_patterns:
            # Multi-scale entropy analysis
            entropies = compute_multi_scale_entropy(data)

            # Adaptive policy prediction
            from adaptive_policy import adaptive_compression_policy
            predicted_method, net_gain, all_gains = adaptive_compression_policy(data, gamma=1.0)
            
            # Memory-appropriate compression ratios
            ratios = {
                'huffman': measure_compression_ratio(data, 'zlib'),
                'rle': measure_compression_ratio(data, 'rle'), 
                'bdi': measure_compression_ratio(data, 'bdi'),
                'fpc': measure_compression_ratio(data, 'fpc'),
                'zero': measure_compression_ratio(data, 'zero'),
                'cpack': measure_compression_ratio(data, 'cpack')
            }

            # Find actual best method
            best_actual = max(ratios.items(), key=lambda x: x[1])
            
            result = {
                'pattern': pattern_name,
                'block_type': pattern_name.split('_')[-1],
                'algorithm': algorithm,
                'scale': scale,
                'degree': degree,
                'predicted_method': predicted_method,
                'predicted_gain': net_gain,
                'actual_best_method': best_actual[0],
                'actual_best_ratio': best_actual[1],
                'prediction_correct': predicted_method == best_actual[0],
                **entropies,
                **ratios
            }
            results.append(result)
        
        all_results[benchmark_name] = results
        print_gap_summary(benchmark_name, results)
    
    # Save results to CSV
    csv_filename = f"gap_analysis_results_{output_suffix}.csv" if output_suffix else "gap_analysis_results.csv"
    save_results_to_csv(all_results, csv_filename)
    
    # Generate GAP-specific analysis with separate plots
    analyze_gap_trends(all_results)
    plot_gap_compression_analysis(all_results, output_suffix)
    gap_accuracy = analyze_gap_adaptive_accuracy(all_results)
    
    # Save the two specific plots separately
    plot_gap_method_selection(all_results, output_suffix)
    plot_gap_entropy_distribution(all_results, output_suffix)
    
    return all_results

def print_gap_summary(benchmark_name, results):
    """Print summary for GAP benchmark with memory-appropriate algorithms"""
    print(f"\n{benchmark_name} Memory Block Analysis:")
    print(f"{'Block Type':<20} {'Count':<8} {'Avg Entropy':<12} {'Best Compression':<15} {'Best Method':<12}")
    print("-" * 80)
    
    # Group by block type
    by_type = {}
    for result in results:
        block_type = result['block_type']
        if block_type not in by_type:
            by_type[block_type] = []
        by_type[block_type].append(result)
    
    for block_type, blocks in by_type.items():
        if not blocks:
            continue
            
        avg_entropy = np.mean([b['1_byte'] for b in blocks])
        
        # Find best compression method for this type
        best_ratios = []
        best_methods = []
        for block in blocks:
            block_ratios = {
                'huffman': block['huffman'],
                'rle': block['rle'], 
                'bdi': block['bdi'],
                'fpc': block['fpc'],
                'zero': block['zero'],
                'cpack': block['cpack']
            }
            best_method = max(block_ratios.items(), key=lambda x: x[1])
            best_ratios.append(best_method[1])
            best_methods.append(best_method[0])
        
        avg_best_ratio = np.mean(best_ratios)
        most_common_method = max(set(best_methods), key=best_methods.count)
        
        print(f"{block_type:<20} {len(blocks):<8} {avg_entropy:<12.2f} {avg_best_ratio:<15.2f} {most_common_method:<12}")

def analyze_gap_trends(all_results):
    """Analyze trends across different GAP benchmark configurations"""
    print("\n=== GAP Benchmark Trends (Memory-Appropriate Algorithms) ===")
    
    # Group by algorithm
    by_algorithm = {}
    for benchmark_name, results in all_results.items():
        for result in results:
            alg = result['algorithm']
            if alg not in by_algorithm:
                by_algorithm[alg] = []
            by_algorithm[alg].append(result)
    
    print(f"{'Algorithm':<10} {'Blocks':<8} {'Avg Entropy':<12} {'Best Compression':<15} {'Preferred Method':<15}")
    print("-" * 70)
    
    for algorithm, blocks in by_algorithm.items():
        avg_entropy = np.mean([b['1_byte'] for b in blocks])
        best_ratios = []
        best_methods = []
        
        for block in blocks:
            ratios = {
                'huffman': block['huffman'], 
                'rle': block['rle'], 
                'bdi': block['bdi'], 
                'fpc': block['fpc'], 
                'zero': block['zero'],
                'cpack': block['cpack']
            }
            best_method = max(ratios.items(), key=lambda x: x[1])
            best_ratios.append(best_method[1])
            best_methods.append(best_method[0])
        
        avg_best_ratio = np.mean(best_ratios)
        preferred_method = max(set(best_methods), key=best_methods.count)
        
        print(f"{algorithm:<10} {len(blocks):<8} {avg_entropy:<12.2f} {avg_best_ratio:<15.2f} {preferred_method:<15}")

def plot_gap_compression_analysis(all_results, output_suffix=""):
    """Generate GAP-specific compression analysis plots with proper naming"""
    os.makedirs('plots', exist_ok=True)
    
    # Flatten all results
    all_blocks = []
    for benchmark_name, results in all_results.items():
        all_blocks.extend(results)
    
    if not all_blocks:
        return
    
    # Create filename
    algorithms = list(set([b['algorithm'] for b in all_blocks]))
    scales = list(set([b['scale'] for b in all_blocks]))
    degrees = list(set([b['degree'] for b in all_blocks]))
    
    filename_parts = []
    if len(algorithms) == 1:
        filename_parts.append(f"alg_{algorithms[0]}")
    else:
        filename_parts.append(f"algs_{'-'.join(sorted(algorithms))}")
    
    if len(scales) == 1:
        filename_parts.append(f"scale_{scales[0]}")
    else:
        filename_parts.append(f"scales_{min(scales)}-{max(scales)}")
        
    if len(degrees) == 1:
        filename_parts.append(f"deg_{degrees[0]}")
    else:
        filename_parts.append(f"degs_{min(degrees)}-{max(degrees)}")
    
    if output_suffix:
        filename_parts.append(output_suffix)
    
    filename = "_".join(filename_parts)
    
    # Plot 1: Memory algorithm comparison
    plt.figure(figsize=(12, 8))
    
    entropies = [b['1_byte'] for b in all_blocks]
    huffman_ratios = [b['huffman'] for b in all_blocks]
    bdi_ratios = [b['bdi'] for b in all_blocks]
    fpc_ratios = [b['fpc'] for b in all_blocks]
    zero_ratios = [b['zero'] for b in all_blocks]
    cpack_ratios = [b['cpack'] for b in all_blocks]

    plt.scatter(entropies, huffman_ratios, alpha=0.6, label='Huffman', s=50)
    plt.scatter(entropies, bdi_ratios, alpha=0.6, label='BDI', s=50)
    plt.scatter(entropies, fpc_ratios, alpha=0.6, label='FPC', s=50)
    plt.scatter(entropies, zero_ratios, alpha=0.6, label='Zero-Compression', s=50)
    plt.scatter(entropies, cpack_ratios, alpha=0.6, label='C-Pack', s=50)

    plt.xlabel('Shannon Entropy (bits/symbol)')
    plt.ylabel('Compression Ratio')
    plt.title(f'GAP Memory Traces: Memory-Appropriate Algorithm Performance\n{len(algorithms)} algorithms, {len(all_blocks)} blocks')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.yscale('log')
    plt.savefig(f'plots/gap_memory_algorithms_{filename}.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved GAP memory algorithm analysis plot: gap_memory_algorithms_{filename}.png")

def save_results_to_csv(all_results, filename="gap_analysis_results.csv"):
    """Save all GAP analysis results to CSV file"""
    os.makedirs('data', exist_ok=True)
    
    # Flatten all results into a single list
    flattened_results = []
    for benchmark_name, results in all_results.items():
        for result in results:
            # Add benchmark identifier
            result['benchmark'] = benchmark_name
            flattened_results.append(result)
    
    if not flattened_results:
        print("No results to save to CSV")
        return
    
    # Convert to DataFrame
    df = pd.DataFrame(flattened_results)
    
    # Reorder columns for better readability
    column_order = [
        'benchmark', 'algorithm', 'scale', 'degree', 'pattern', 'block_type',
        '1_byte', '2_byte', '4_byte',  # Entropy columns
        'predicted_method', 'actual_best_method', 'prediction_correct', 
        'predicted_gain', 'actual_best_ratio',
        'huffman', 'rle', 'bdi', 'fpc', 'zero', 'cpack'  # All compression ratios
    ]
    
    # Only include columns that exist
    available_columns = [col for col in column_order if col in df.columns]
    remaining_columns = [col for col in df.columns if col not in available_columns]
    final_columns = available_columns + remaining_columns
    
    df = df[final_columns]
    
    # Save to CSV
    filepath = f'data/{filename}'
    df.to_csv(filepath, index=False)
    
    print(f"\nSaved {len(df)} results to {filepath}")
    print(f"Columns: {list(df.columns)}")
    
    # Print summary statistics
    print(f"\nSummary Statistics:")
    print(f"Total blocks analyzed: {len(df)}")
    print(f"Unique algorithms: {df['algorithm'].nunique()} ({list(df['algorithm'].unique())})")
    print(f"Scale range: {df['scale'].min()}-{df['scale'].max()}")
    print(f"Degree range: {df['degree'].min()}-{df['degree'].max()}")
    print(f"Overall prediction accuracy: {df['prediction_correct'].mean()*100:.1f}%")
    print(f"Entropy range: {df['1_byte'].min():.2f}-{df['1_byte'].max():.2f} bits/symbol")
    
    return filepath

def compare_gap_vs_synthetic(gap_trace_files):
    """Compare GAP real-world results with synthetic patterns"""
    from data_generation import generate_diverse_entropy_patterns
    
    # Get synthetic results with memory algorithms
    print("Analyzing synthetic patterns with memory-appropriate algorithms...")
    synthetic_patterns = generate_diverse_entropy_patterns()
    synthetic_results = []
    
    for pattern_name, data in synthetic_patterns:
        entropies = compute_multi_scale_entropy(data)
        ratios = {
            'huffman': measure_compression_ratio(data, 'zlib'),
            'rle': measure_compression_ratio(data, 'rle'),
            'bdi': measure_compression_ratio(data, 'bdi'),
            'fpc': measure_compression_ratio(data, 'fpc'),
            'zero': measure_compression_ratio(data, 'zero'),
            'cpack': measure_compression_ratio(data, 'cpack')
        }
        
        synthetic_results.append({
            'pattern': pattern_name,
            'source': 'synthetic',
            **entropies,
            **ratios
        })
    
    # Get GAP results
    gap_results_all = analyze_gap_benchmarks(gap_trace_files)
    
    # Flatten GAP results
    gap_results = []
    for benchmark, results in gap_results_all.items():
        for result in results:
            result['source'] = 'gap_real'
            result['benchmark'] = benchmark
            gap_results.append(result)
    
    # Combined analysis
    if gap_results:
        plot_real_vs_synthetic_comparison(synthetic_results, gap_results)

def plot_real_vs_synthetic_comparison(synthetic_results, gap_results):
    """Plot comparison between real GAP data and synthetic patterns"""
    os.makedirs('plots', exist_ok=True)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    # Plot 1: Entropy distribution
    synthetic_entropies = [r['1_byte'] for r in synthetic_results]
    gap_entropies = [r['1_byte'] for r in gap_results]
    
    ax1.hist(synthetic_entropies, bins=20, alpha=0.7, label='Synthetic', color='blue', density=True)
    ax1.hist(gap_entropies, bins=20, alpha=0.7, label='GAP Real', color='red', density=True)
    ax1.set_xlabel('Shannon Entropy (bits/symbol)')
    ax1.set_ylabel('Density')
    ax1.set_title('Entropy Distribution: Synthetic vs Real')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Best compression effectiveness with memory algorithms
    synthetic_best = []
    gap_best = []
    
    for result in synthetic_results:
        best_ratio = max(result['huffman'], result['rle'], result['bdi'], result['fpc'], result['zero'], result['cpack'])
        synthetic_best.append(best_ratio)
    
    for result in gap_results:
        best_ratio = max(result['huffman'], result['rle'], result['bdi'], result['fpc'], result['zero'], result['cpack'])
        gap_best.append(best_ratio)
    
    ax2.scatter(synthetic_entropies, synthetic_best, alpha=0.7, label='Synthetic', s=50)
    ax2.scatter(gap_entropies, gap_best, alpha=0.7, label='GAP Real', s=50, color='red')
    ax2.set_xlabel('Shannon Entropy (bits/symbol)')
    ax2.set_ylabel('Best Compression Ratio (Memory Algorithms)')
    ax2.set_title('Compression Effectiveness: Synthetic vs Real')
    ax2.set_yscale('log')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('plots/real_vs_synthetic_memory_comparison.png', dpi=300, bbox_inches='tight')
    #plt.show()
    print("Saved real vs synthetic memory algorithm comparison plot")

def analyze_gap_adaptive_accuracy(all_results):
    """Analyze adaptive policy accuracy on GAP real-world data"""
    print("\n=== GAP Adaptive Policy Accuracy Analysis ===")
    
    all_blocks = []
    for benchmark_name, results in all_results.items():
        all_blocks.extend(results)
    
    if not all_blocks:
        return
    
    # Overall accuracy
    correct_predictions = sum(1 for b in all_blocks if b['prediction_correct'])
    total_blocks = len(all_blocks)
    accuracy = correct_predictions / total_blocks * 100
    
    print(f"Overall GAP Accuracy: {accuracy:.1f}% ({correct_predictions}/{total_blocks})")
    
    # Accuracy by graph algorithm
    by_algorithm = {}
    for block in all_blocks:
        alg = block['algorithm']
        if alg not in by_algorithm:
            by_algorithm[alg] = {'correct': 0, 'total': 0}
        by_algorithm[alg]['total'] += 1
        if block['prediction_correct']:
            by_algorithm[alg]['correct'] += 1
    
    print(f"\n{'Algorithm':<12} {'Accuracy':<10} {'Correct/Total':<15}")
    print("-" * 40)
    for alg, stats in by_algorithm.items():
        alg_accuracy = stats['correct'] / stats['total'] * 100
        print(f"{alg:<12} {alg_accuracy:<10.1f}% {stats['correct']}/{stats['total']}")
    
    return accuracy


def analyze_gap_gamma_sensitivity(trace_files_with_info, gamma_values=[0.1, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0]):
    """Analyze how gamma parameter affects GAP workload prediction accuracy"""
    from adaptive_policy import adaptive_compression_policy
    
    print(f"=== GAP Gamma Sensitivity Analysis ===")
    
    all_gamma_results = {}
    
    for gamma in gamma_values:
        print(f"\nTesting gamma = {gamma}")
        gamma_results = {}
        
        for trace_file, info in trace_files_with_info:
            # Parse trace for this gamma value
            parser = GAPTraceParser(trace_file)
            patterns = parser.parse_trace()
            
            benchmark_results = []
            correct_predictions = 0
            total_predictions = 0
            
            for pattern_name, data in patterns:
                if len(data) >= 64:  # Minimum block size
                    # Multi-scale entropy
                    entropies = compute_multi_scale_entropy(data)
                    
                    # Adaptive policy with this gamma
                    predicted_method, net_gain, all_gains = adaptive_compression_policy(data, gamma=gamma)
                    
                    # Actual compression ratios
                    actual_ratios = {}
                    for method in ['rle', 'huffman', 'bdi', 'fpc', 'zero', 'cpack']:
                        actual_ratios[method] = measure_compression_ratio(data, method)
                    
                    # Find actual best method
                    actual_best = max(actual_ratios.items(), key=lambda x: x[1])
                    actual_best_method = actual_best[0]
                    
                    # Check prediction accuracy
                    prediction_correct = (predicted_method == actual_best_method)
                    if prediction_correct:
                        correct_predictions += 1
                    total_predictions += 1
                    
                    benchmark_results.append({
                        'pattern': pattern_name,
                        'algorithm': info['algorithm'],
                        'scale': info['scale'], 
                        'degree': info['degree'],
                        'entropy': entropies.get('1_byte', 0),
                        'predicted_method': predicted_method,
                        'actual_best_method': actual_best_method,
                        'prediction_correct': prediction_correct,
                        'predicted_ratio': actual_ratios.get(predicted_method, 1.0),
                        'actual_best_ratio': actual_best[1],
                        'net_gain': net_gain,
                        'all_gains': all_gains
                    })
            
            # Calculate accuracy for this benchmark
            if total_predictions > 0:
                accuracy = correct_predictions / total_predictions * 100
                gamma_results[f"{info['algorithm']}_s{info['scale']}_d{info['degree']}"] = {
                    'accuracy': accuracy,
                    'correct': correct_predictions,
                    'total': total_predictions,
                    'results': benchmark_results
                }
        
        all_gamma_results[gamma] = gamma_results
    
    return all_gamma_results

def plot_gap_gamma_sensitivity(gamma_results):
    """Plot GAP gamma sensitivity analysis"""
    import matplotlib.pyplot as plt
    import numpy as np
    import os
    
    os.makedirs('plots', exist_ok=True)
    
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
    
    # Extract data for plotting
    gamma_values = list(gamma_results.keys())
    
    # Plot 1: Overall accuracy vs gamma
    overall_accuracies = []
    for gamma in gamma_values:
        total_correct = 0
        total_predictions = 0
        for benchmark_name, results in gamma_results[gamma].items():
            total_correct += results['correct']
            total_predictions += results['total']
        
        overall_accuracy = total_correct / total_predictions * 100 if total_predictions > 0 else 0
        overall_accuracies.append(overall_accuracy)
    
    ax1.plot(gamma_values, overall_accuracies, 'bo-', linewidth=2, markersize=8)
    ax1.set_xlabel('γ (Latency Sensitivity)')
    ax1.set_ylabel('Overall Prediction Accuracy (%)')
    ax1.set_title('GAP: Overall Prediction Accuracy vs γ')
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim(0, 100)
    
    # Plot 2: Accuracy by algorithm type
    algorithms = set()
    for gamma in gamma_values:
        for benchmark_name in gamma_results[gamma].keys():
            alg = benchmark_name.split('_')[0]
            algorithms.add(alg)
    
    algorithms = sorted(list(algorithms))
    colors = plt.cm.Set1(np.linspace(0, 1, len(algorithms)))
    
    for i, alg in enumerate(algorithms):
        alg_accuracies = []
        for gamma in gamma_values:
            alg_correct = 0
            alg_total = 0
            for benchmark_name, results in gamma_results[gamma].items():
                if benchmark_name.startswith(alg + '_'):
                    alg_correct += results['correct']
                    alg_total += results['total']
            
            alg_accuracy = alg_correct / alg_total * 100 if alg_total > 0 else 0
            alg_accuracies.append(alg_accuracy)
        
        ax2.plot(gamma_values, alg_accuracies, 'o-', label=alg, color=colors[i], linewidth=2, markersize=6)
    
    ax2.set_xlabel('γ (Latency Sensitivity)')
    ax2.set_ylabel('Prediction Accuracy (%)')
    ax2.set_title('GAP: Accuracy by Graph Algorithm')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Method selection frequency vs gamma
    method_counts = {}
    for gamma in gamma_values:
        method_counts[gamma] = {}
        for benchmark_name, results in gamma_results[gamma].items():
            for result in results['results']:
                method = result['predicted_method']
                method_counts[gamma][method] = method_counts[gamma].get(method, 0) + 1
    
    methods = set()
    for gamma_dict in method_counts.values():
        methods.update(gamma_dict.keys())
    methods = sorted(list(methods))
    
    x = np.arange(len(gamma_values))
    width = 0.8 / len(methods)
    
    for i, method in enumerate(methods):
        counts = [method_counts[gamma].get(method, 0) for gamma in gamma_values]
        ax3.bar(x + i * width, counts, width, label=method, alpha=0.7)
    
    ax3.set_xlabel('γ (Latency Sensitivity)')
    ax3.set_ylabel('Selection Frequency')
    ax3.set_title('GAP: Method Selection vs γ')
    ax3.set_xticks(x + width * (len(methods) - 1) / 2)
    ax3.set_xticklabels([f'{gamma}' for gamma in gamma_values])
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # Plot 4: Average compression ratio vs gamma
    avg_compression_ratios = []
    for gamma in gamma_values:
        total_ratio = 0
        count = 0
        for benchmark_name, results in gamma_results[gamma].items():
            for result in results['results']:
                total_ratio += result['predicted_ratio']
                count += 1
        
        avg_ratio = total_ratio / count if count > 0 else 1.0
        avg_compression_ratios.append(avg_ratio)
    
    ax4.plot(gamma_values, avg_compression_ratios, 'ro-', linewidth=2, markersize=8)
    ax4.set_xlabel('γ (Latency Sensitivity)')
    ax4.set_ylabel('Average Compression Ratio')
    ax4.set_title('GAP: Average Compression vs γ')
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('plots/gap_gamma_sensitivity.png', dpi=300, bbox_inches='tight')
    print("Saved GAP gamma sensitivity analysis: plots/gap_gamma_sensitivity.png")
    
    # Print summary
    print(f"\n=== GAP Gamma Sensitivity Summary ===")
    print(f"{'γ':<6} {'Accuracy':<10} {'Avg Compression':<15}")
    print("-" * 35)
    for i, gamma in enumerate(gamma_values):
        print(f"{gamma:<6} {overall_accuracies[i]:<10.1f} {avg_compression_ratios[i]:<15.2f}")
    
    optimal_gamma_idx = np.argmax(overall_accuracies)
    optimal_gamma = gamma_values[optimal_gamma_idx]
    print(f"\nOptimal γ for GAP workloads: {optimal_gamma} (accuracy: {overall_accuracies[optimal_gamma_idx]:.1f}%)")
    
    return optimal_gamma