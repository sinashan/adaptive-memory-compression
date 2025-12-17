import numpy as np
from collections import Counter
from compression import measure_compression_ratio 

def compute_shannon_entropy(data, symbol_size=1):
    """
    Compute Shannon entropy with configurable symbol size
    symbol_size=1: bits per byte (max 8)
    symbol_size=2: bits per 2-byte word (max 16) 
    symbol_size=4: bits per 4-byte word (max 32)
    """
    if not data or len(data) < symbol_size:
        return 0
    
    # Create symbols by grouping bytes
    symbols = []
    for i in range(0, len(data), symbol_size):
        if i + symbol_size <= len(data):
            symbol = data[i:i+symbol_size]
            symbols.append(symbol)
    
    if not symbols:
        return 0
    
    symbol_counts = Counter(symbols)
    total_symbols = len(symbols)
    entropy = 0
    
    for count in symbol_counts.values():
        p = count / total_symbols
        if p > 0:
            entropy -= p * np.log2(p)
    
    return entropy

def compute_multi_scale_entropy(data):
    """Compute entropy at different symbol scales"""
    entropies = {}
    
    # Single byte entropy (traditional)
    entropies['1_byte'] = compute_shannon_entropy(data, 1)
    
    # 2-byte word entropy
    if len(data) >= 2:
        entropies['2_byte'] = compute_shannon_entropy(data, 2)
    
    # 4-byte word entropy  
    if len(data) >= 4:
        entropies['4_byte'] = compute_shannon_entropy(data, 4)
        
    return entropies

def entropy_compression_experiment():
    """Enhanced experiment with memory-appropriate compression algorithms"""
    from data_generation import generate_cache_line_patterns
    
    results = []
    test_patterns = generate_cache_line_patterns()  # Now using ALL 19 patterns
    
    for pattern_name, data in test_patterns:
        # Multi-scale entropy analysis
        entropies = compute_multi_scale_entropy(data)
        
        # Memory-appropriate compression ratios
        ratio_huffman = measure_compression_ratio(data, 'zlib')
        ratio_rle = measure_compression_ratio(data, 'rle')
        ratio_bdi = measure_compression_ratio(data, 'bdi')
        ratio_fpc = measure_compression_ratio(data, 'fpc')
        ratio_zero = measure_compression_ratio(data, 'zero')
        ratio_cpack = measure_compression_ratio(data, 'cpack')
        
        result = {
            'pattern': pattern_name,
            'data_size': len(data),
            **entropies,  # Include all entropy scales
            'ratio_huffman': ratio_huffman,
            'ratio_rle': ratio_rle,
            'ratio_bdi': ratio_bdi,
            'ratio_fpc': ratio_fpc,
            'ratio_zero': ratio_zero,
            'ratio_cpack': ratio_cpack
        }
        results.append(result)
    
    return results