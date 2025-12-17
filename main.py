import os
import numpy as np
import glob
from entropy_analysis import entropy_compression_experiment, compute_multi_scale_entropy
from evaluation import compare_adaptive_vs_fixed, gamma_sensitivity_analysis, analyze_optimal_gamma, diagnose_prediction_accuracy
from visualization import (plot_entropy_compression_correlation, plot_comparison_results, 
                         plot_algorithm_performance_by_entropy, plot_gamma_analysis, 
                         plot_gamma_efficiency_tradeoff)
from gap_analysis import analyze_gap_benchmarks, compare_gap_vs_synthetic


def main():
    print("=== Extended Entropy-Compression Analysis ===")
    
    # Phase 1: Synthetic analysis with memory-appropriate algorithms
    print("Running synthetic entropy-compression experiment...")
    extended_results = entropy_compression_experiment()
    
    # Print detailed results
    print("\n=== Multi-Scale Entropy Analysis (Memory-Appropriate Algorithms) ===")
    print(f"{'Pattern':<18} {'1-byte':<8} {'2-byte':<8} {'4-byte':<8} {'Huffman':<8} {'RLE':<8} {'BDI':<8} {'FPC':<8} {'Zero':<8}")
    print("-" * 105)
    
    for result in extended_results:
        entropy_1 = result.get('1_byte', 0)
        entropy_2 = result.get('2_byte', 0) 
        entropy_4 = result.get('4_byte', 0)
        
        print(f"{result['pattern']:<18} {entropy_1:<8.2f} {entropy_2:<8.2f} {entropy_4:<8.2f} "
              f"{result['ratio_huffman']:<8.2f} {result['ratio_rle']:<8.2f} "
              f"{result['ratio_bdi']:<8.2f} {result['ratio_fpc']:<8.2f} "
              f"{result['ratio_zero']:<8.2f} {result['ratio_cpack']:<8.2f}")
    
    # Phase 2: Plot the EXTENDED results
    print("Plotting extended algorithm performance...")
    plot_extended_algorithm_performance(extended_results)

    # Phase 2.5: Adaptive policy evaluation
    print("\n=== Adaptive Policy Evaluation ===")
    adaptive_results = compare_adaptive_vs_fixed()
    
    print(f"{'Pattern':<18} {'Entropy':<8} {'Adaptive':<10} {'Choice':<8} {'Huffman':<8} {'RLE':<8} {'BDI':<8} {'FPC':<8} {'Zero':<8}")
    print("-" * 95)
    
    for result in adaptive_results:
        print(f"{result['pattern']:<18} {result['entropy']:<8.2f} {result['adaptive_ratio']:<10.2f} "
              f"{result['adaptive_choice']:<8} {result['fixed_huffman']:<8.2f} {result['fixed_rle']:<8.2f} "
              f"{result['fixed_bdi']:<8.2f} {result['fixed_fpc']:<8.2f} {result['fixed_zero']:<8.2f}"
              f"{result['fixed_cpack']:<8.2f}")
    
    # Plot adaptive comparison
    plot_comparison_results(adaptive_results)
    plot_algorithm_performance_by_entropy(adaptive_results)

    # NEW: Phase 2.6: Gamma Sensitivity Analysis
    print("\n=== Gamma Sensitivity Analysis ===")
    sensitivity_results = gamma_sensitivity_analysis()
    
    # NEW: Phase 2.7: Find Optimal Gamma
    print("\n=== Finding Optimal Gamma ===")
    gamma_scores = analyze_optimal_gamma()
    
    # NEW: Plot gamma analysis results
    plot_gamma_analysis(sensitivity_results, gamma_scores)


    print("\n=== Diagnostic Analysis ===")
    mismatches = diagnose_prediction_accuracy()

    # Phase 3: GAP Real-World Analysis - Auto-discover files
    print("\n=== GAP Benchmark Analysis ===")
    gap_trace_files = discover_gap_traces('./GAP/')
    
    if gap_trace_files:
        print(f"Found {len(gap_trace_files)} GAP trace files:")
        for trace_file, info in gap_trace_files:
            print(f"  {os.path.basename(trace_file)} -> {info['algorithm']}, scale={info['scale']}, degree={info['degree']}")
        
        # Create descriptive suffix for this run
        algorithms = list(set([info['algorithm'] for _, info in gap_trace_files]))
        scales = [info['scale'] for _, info in gap_trace_files]
        degrees = [info['degree'] for _, info in gap_trace_files]
        
        suffix_parts = []
        if len(algorithms) == 1:
            suffix_parts.append(algorithms[0])
        else:
            suffix_parts.append(f"{len(algorithms)}algs")
        
        suffix_parts.append(f"s{min(scales)}-{max(scales)}")
        suffix_parts.append(f"d{min(degrees)}-{max(degrees)}")
        output_suffix = "_".join(suffix_parts)
        
        gap_results = analyze_gap_benchmarks(gap_trace_files, output_suffix)

        print("\n=== GAP Gamma Sensitivity Analysis ===")
        from gap_analysis import analyze_gap_gamma_sensitivity, plot_gap_gamma_sensitivity
        gap_gamma_results = analyze_gap_gamma_sensitivity(gap_trace_files)
        optimal_gap_gamma = plot_gap_gamma_sensitivity(gap_gamma_results)
        
        # Phase 4: Compare real vs synthetic
        print("\n=== Real vs Synthetic Comparison ===")
        compare_gap_vs_synthetic(gap_trace_files)
    else:
        print("No GAP trace files found in ./GAP/ directory.")

    
# Phase 4: Algorithm performance analysis
    print("\n=== Algorithm Performance by Entropy Level ===")
    
    # Group results by entropy ranges
    entropy_ranges = [
        ("Very Low (0-2)", lambda r: r.get('1_byte', 0) <= 2),
        ("Low (2-4)", lambda r: 2 < r.get('1_byte', 0) <= 4),
        ("Medium (4-6)", lambda r: 4 < r.get('1_byte', 0) <= 6), 
        ("High (6-8)", lambda r: 6 < r.get('1_byte', 0) <= 8),
        ("Very High (>8)", lambda r: r.get('1_byte', 0) > 8)
    ]
    
    for range_name, condition in entropy_ranges:
        matching = [r for r in extended_results if condition(r)]
        if matching:
            print(f"\n{range_name} Entropy:")
            avg_huffman = np.mean([r['ratio_huffman'] for r in matching])
            avg_rle = np.mean([r['ratio_rle'] for r in matching])
            avg_bdi = np.mean([r['ratio_bdi'] for r in matching])
            avg_fpc = np.mean([r['ratio_fpc'] for r in matching])
            avg_zero = np.mean([r['ratio_zero'] for r in matching])
            
            print(f"  Average Ratios - Huffman: {avg_huffman:.2f}, RLE: {avg_rle:.2f}, BDI: {avg_bdi:.2f}, FPC: {avg_fpc:.2f}, Zero: {avg_zero:.2f}")
            best_algo = max([('Huffman', avg_huffman), ('RLE', avg_rle), ('BDI', avg_bdi), ('FPC', avg_fpc), ('Zero', avg_zero)], key=lambda x: x[1])
            print(f"  Best Algorithm: {best_algo[0]} ({best_algo[1]:.2f}x)")

def discover_gap_traces(gap_directory):
    """Automatically discover GAP trace files and parse their metadata"""
    import re
    
    # Pattern to match GAP trace files: algorithm_scale##_deg##_trace.bin
    pattern = r'(\w+)_scale(\d+)_deg(\d+)_trace\.bin'
    
    trace_files = []
    
    # Search for .bin files in GAP directory
    search_pattern = os.path.join(gap_directory, "*.bin")
    for file_path in glob.glob(search_pattern):
        filename = os.path.basename(file_path)
        match = re.match(pattern, filename)
        
        if match:
            algorithm = match.group(1)
            scale = int(match.group(2))
            degree = int(match.group(3))
            
            trace_info = {
                'algorithm': algorithm,
                'scale': scale,
                'degree': degree,
                'filename': filename
            }
            
            trace_files.append((file_path, trace_info))
        else:
            print(f"Warning: File {filename} doesn't match expected pattern")
    
    # Sort by algorithm, then scale, then degree
    trace_files.sort(key=lambda x: (x[1]['algorithm'], x[1]['scale'], x[1]['degree']))
    
    return trace_files

def plot_extended_algorithm_performance(results):
    """Plot algorithm performance using memory-appropriate algorithms"""
    import matplotlib.pyplot as plt
    import os
    
    os.makedirs('plots', exist_ok=True)
    
    # Sort by 1-byte entropy for cleaner plot
    sorted_results = sorted(results, key=lambda x: x.get('1_byte', 0))
    
    entropies = [r.get('1_byte', 0) for r in sorted_results]
    huffman_ratios = [r['ratio_huffman'] for r in sorted_results]
    rle_ratios = [r['ratio_rle'] for r in sorted_results]
    bdi_ratios = [r['ratio_bdi'] for r in sorted_results]
    fpc_ratios = [r['ratio_fpc'] for r in sorted_results]
    zero_ratios = [r['ratio_zero'] for r in sorted_results]
    
    plt.figure(figsize=(14, 10))
    plt.plot(entropies, huffman_ratios, 'o-', label='Huffman', linewidth=2, markersize=8)
    plt.plot(entropies, rle_ratios, 's-', label='RLE', linewidth=2, markersize=8)
    plt.plot(entropies, bdi_ratios, '^-', label='BDI', linewidth=2, markersize=8)
    plt.plot(entropies, fpc_ratios, 'd-', label='FPC', linewidth=2, markersize=8)
    plt.plot(entropies, zero_ratios, 'v-', label='Zero-Compression', linewidth=2, markersize=8)
    
    plt.xlabel('Shannon Entropy (bits/symbol)')
    plt.ylabel('Compression Ratio')
    plt.title('Memory-Appropriate Algorithm Performance vs Data Entropy')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.yscale('log')
    plt.savefig('plots/memory_algorithm_performance.png', dpi=300, bbox_inches='tight')
    # plt.show()
    print("Saved memory-appropriate algorithm performance plot")

if __name__ == "__main__":
    main()