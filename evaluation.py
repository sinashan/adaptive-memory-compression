from data_generation import generate_realistic_patterns
from entropy_analysis import compute_shannon_entropy
from compression import measure_compression_ratio
from adaptive_policy import adaptive_compression_policy

def compare_adaptive_vs_fixed():
    """Evaluate adaptive policy with memory-appropriate algorithms"""
    from data_generation import generate_cache_line_patterns
    
    results = []
    test_patterns = generate_cache_line_patterns()
    
    for pattern_name, data in test_patterns:
        entropy = compute_shannon_entropy(data)
        
        # Enhanced adaptive policy with memory algorithms
        selected_method, net_gain, all_gains = adaptive_compression_policy(data, gamma=1.0)
        
        # Map to actual compression measurement
        if selected_method == 'huffman':
            adaptive_ratio = measure_compression_ratio(data, 'zlib')
        elif selected_method in ['rle', 'bdi', 'fpc', 'zero']:
            adaptive_ratio = measure_compression_ratio(data, selected_method)
        else:
            adaptive_ratio = 1.0
        
        # Compare with fixed memory-appropriate schemes
        fixed_ratios = {
            'huffman': measure_compression_ratio(data, 'zlib'),
            'rle': measure_compression_ratio(data, 'rle'),
            'bdi': measure_compression_ratio(data, 'bdi'),
            'fpc': measure_compression_ratio(data, 'fpc'),
            'zero': measure_compression_ratio(data, 'zero'),
            'cpack': measure_compression_ratio(data, 'cpack'),
            'none': 1.0
        }
        
        # Find optimal choice
        best_fixed = max(fixed_ratios.items(), key=lambda x: x[1])
        efficiency = adaptive_ratio / best_fixed[1] * 100 if best_fixed[1] > 0 else 100
        
        results.append({
            'pattern': pattern_name,
            'entropy': entropy,
            'adaptive_choice': selected_method,
            'adaptive_ratio': adaptive_ratio,
            'net_gain': net_gain,
            'all_gains': all_gains,
            'best_fixed': best_fixed,
            'efficiency': efficiency,
            'fixed_huffman': fixed_ratios['huffman'],
            'fixed_rle': fixed_ratios['rle'],
            'fixed_bdi': fixed_ratios['bdi'],
            'fixed_fpc': fixed_ratios['fpc'],
            'fixed_zero': fixed_ratios['zero'],
            'fixed_cpack': fixed_ratios['cpack'],
            'fixed_none': fixed_ratios['none']
        })
    
    return results

def gamma_sensitivity_analysis():
    """Analyze how γ parameter affects algorithm selection"""
    from data_generation import generate_cache_line_patterns
    
    gamma_values = [0.1, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0]
    test_patterns = generate_cache_line_patterns()
    
    print("=== Gamma Sensitivity Analysis ===")
    print(f"{'Pattern':<18} {'Entropy':<8}", end='')
    for gamma in gamma_values:
        print(f"γ={gamma:<4}", end='')
    print()
    print("-" * (26 + len(gamma_values) * 6))
    
    sensitivity_results = {}
    
    for pattern_name, data in test_patterns:
        entropy = compute_shannon_entropy(data)
        choices = []
        
        for gamma in gamma_values:
            selected_method, net_gain, all_gains = adaptive_compression_policy(data, gamma=gamma)
            choices.append(selected_method[:3])  # Abbreviate method names
        
        sensitivity_results[pattern_name] = {
            'entropy': entropy,
            'choices': choices
        }
        
        print(f"{pattern_name:<18} {entropy:<8.2f}", end='')
        for choice in choices:
            print(f"{choice:<6}", end='')
        print()
    
    return sensitivity_results

def analyze_optimal_gamma():
    """Find γ value that maximizes correct algorithm selection"""
    from data_generation import generate_cache_line_patterns
    
    gamma_values = [0.1, 0.2, 0.5, 0.8, 1.0, 1.2, 1.5, 2.0]
    test_patterns = generate_cache_line_patterns()
    
    # First, determine "ground truth" optimal choices based on actual compression ratios
    ground_truth = {}
    for pattern_name, data in test_patterns:
        actual_ratios = {
            'huffman': measure_compression_ratio(data, 'zlib'),
            'rle': measure_compression_ratio(data, 'rle'), 
            'bdi': measure_compression_ratio(data, 'bdi'),
            'fpc': measure_compression_ratio(data, 'fpc'),
            'zero': measure_compression_ratio(data, 'zero'),
            'cpack': measure_compression_ratio(data, 'cpack'),
            'none': 1.0
        }
        best_actual = max(actual_ratios.items(), key=lambda x: x[1])
        ground_truth[pattern_name] = best_actual[0]
    
    # Test each γ value
    gamma_scores = {}
    for gamma in gamma_values:
        correct_choices = 0
        total_compression_ratio = 0
        
        for pattern_name, data in test_patterns:
            selected_method, net_gain, all_gains = adaptive_compression_policy(data, gamma=gamma)
            
            # Check if choice matches ground truth
            if selected_method == ground_truth[pattern_name]:
                correct_choices += 1
            
            # Measure actual compression achieved
            if selected_method == 'huffman':
                actual_ratio = measure_compression_ratio(data, 'zlib')
            elif selected_method in ['rle', 'bdi', 'fpc', 'zero']:
                actual_ratio = measure_compression_ratio(data, selected_method)
            else:
                actual_ratio = 1.0
            total_compression_ratio += actual_ratio
        
        accuracy = correct_choices / len(test_patterns) * 100
        avg_compression = total_compression_ratio / len(test_patterns)
        
        gamma_scores[gamma] = {
            'accuracy': accuracy,
            'avg_compression': avg_compression,
            'correct_choices': correct_choices,
            'total_patterns': len(test_patterns)
        }
        
        print(f"γ={gamma:<4}: {accuracy:>5.1f}% accuracy, {avg_compression:>5.2f}x avg compression")
    
    # Find optimal γ
    best_gamma = max(gamma_scores.items(), key=lambda x: x[1]['accuracy'])
    print(f"\nOptimal γ = {best_gamma[0]} (accuracy: {best_gamma[1]['accuracy']:.1f}%)")
    
    return gamma_scores

def diagnose_prediction_accuracy():
    """Debug function to see where adaptive policy predictions fail"""
    from data_generation import generate_cache_line_patterns
    
    test_patterns = generate_cache_line_patterns()
    
    print("=== Prediction vs Reality Analysis ===")
    print(f"{'Pattern':<18} {'Entropy':<8} {'Predicted':<10} {'Actual_Best':<12} {'Pred_Ratio':<10} {'Real_Ratio':<10} {'Match':<6}")
    print("-" * 90)
    
    mismatches = []
    
    for pattern_name, data in test_patterns:
        entropy = compute_shannon_entropy(data)
        
        # Get adaptive policy prediction
        predicted_method, net_gain, all_gains = adaptive_compression_policy(data, gamma=1.0)
        
        # Get actual compression ratios
        actual_ratios = {
            'huffman': measure_compression_ratio(data, 'zlib'),
            'rle': measure_compression_ratio(data, 'rle'), 
            'bdi': measure_compression_ratio(data, 'bdi'),
            'fpc': measure_compression_ratio(data, 'fpc'),
            'zero': measure_compression_ratio(data, 'zero'),
            'cpack': measure_compression_ratio(data, 'cpack'),
            'none': 1.0
        }
        
        # Find actual best
        actual_best = max(actual_ratios.items(), key=lambda x: x[1])
        
        # Get predicted ratio for chosen method
        predicted_ratio = actual_ratios[predicted_method]
        
        match = "✓" if predicted_method == actual_best[0] else "✗"
        if match == "✗":
            mismatches.append((pattern_name, predicted_method, actual_best[0], entropy))
        
        print(f"{pattern_name:<18} {entropy:<8.2f} {predicted_method:<10} {actual_best[0]:<12} "
              f"{predicted_ratio:<10.2f} {actual_best[1]:<10.2f} {match:<6}")
    
    # Analysis of mismatches
    print(f"\n=== Mismatch Analysis ({len(mismatches)} errors) ===")
    for pattern, predicted, actual, entropy in mismatches:
        print(f"{pattern}: Predicted {predicted}, Actually {actual} (H={entropy:.2f})")
    
    return mismatches