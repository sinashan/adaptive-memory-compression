import zlib
from collections import Counter

def simple_rle_encode(data):
    """Simple run-length encoding"""
    if not data:
        return b''
    
    result = []
    current_byte = data[0]
    count = 1
    
    for byte in data[1:]:
        if byte == current_byte and count < 255:
            count += 1
        else:
            result.extend([count, current_byte])
            current_byte = byte
            count = 1
    
    result.extend([count, current_byte])
    return bytes(result)

def simple_rle_size(data):
    """Estimate RLE compressed size without actually encoding"""
    if not data:
        return 0
    
    size = 0
    current_byte = data[0]
    count = 1
    
    for byte in data[1:]:
        if byte == current_byte and count < 255:
            count += 1
        else:
            size += 2  # count + byte
            current_byte = byte
            count = 1
    
    size += 2  # Final count + byte
    return size

def bdi_compress_ratio(data, word_size=8):
    """Base-Delta-Immediate compression ratio estimation"""
    if len(data) < word_size * 2:
        return 1.0
        
    words = []
    for i in range(0, len(data), word_size):
        if i + word_size <= len(data):
            try:
                word = int.from_bytes(data[i:i+word_size], byteorder='little', signed=False)
                words.append(word)
            except:
                return 1.0
    
    if len(words) < 2:
        return 1.0
    
    base = words[0]
    deltas = [w - base for w in words[1:]]
    
    # Find maximum delta magnitude
    max_delta = max(abs(d) for d in deltas) if deltas else 0
    
    if max_delta == 0:
        # All words same as base - store only base + metadata
        compressed_size = word_size + 1  # base + compression flag
        return len(data) / compressed_size
    elif max_delta < 2**7:
        # 8-bit signed deltas
        compressed_size = word_size + len(deltas) * 1 + 1  # base + deltas + flag
        return len(data) / compressed_size
    elif max_delta < 2**15:
        # 16-bit signed deltas  
        compressed_size = word_size + len(deltas) * 2 + 1  # base + deltas + flag
        return len(data) / compressed_size
    elif max_delta < 2**31:
        # 32-bit signed deltas
        compressed_size = word_size + len(deltas) * 4 + 1  # base + deltas + flag
        return len(data) / compressed_size
    else:
        return 1.0  # No compression benefit

def fpc_compress_ratio(data):
    """Frequent Pattern Compression ratio estimation"""
    if len(data) < 8:
        return 1.0
        
    # Common memory patterns (8-byte aligned)
    common_patterns = {
        b'\x00\x00\x00\x00\x00\x00\x00\x00': 'zero',
        b'\xff\xff\xff\xff\xff\xff\xff\xff': 'ones',
        b'\x00\x00\x00\x00\x00\x00\x00\x01': 'small_int',
    }
    
    # Add dynamic patterns - find repeated 8-byte sequences
    pattern_counts = Counter()
    for i in range(0, len(data) - 7, 8):
        word = data[i:i+8]
        pattern_counts[word] += 1
    
    # Add frequent patterns to dictionary (appearing >2 times)
    dynamic_patterns = {}
    pattern_id = len(common_patterns)
    for word, count in pattern_counts.items():
        if count > 2 and word not in common_patterns:
            dynamic_patterns[word] = f'freq_{pattern_id}'
            pattern_id += 1
    
    # Combine all patterns
    all_patterns = {**common_patterns, **dynamic_patterns}
    
    if not all_patterns:
        return 1.0
    
    # Calculate compressed size
    compressed_bits = 0
    pattern_hits = 0
    total_words = 0
    
    for i in range(0, len(data) - 7, 8):
        word = data[i:i+8]
        total_words += 1
        
        if word in all_patterns:
            # Pattern ID encoding (need log2(num_patterns) bits)
            import math
            pattern_id_bits = max(1, math.ceil(math.log2(len(all_patterns))))
            compressed_bits += pattern_id_bits
            pattern_hits += 1
        else:
            compressed_bits += 64  # Full 8-byte word
    
    # Add overhead for pattern dictionary
    pattern_dict_bits = len(all_patterns) * 64  # Store each pattern
    
    total_compressed_bits = compressed_bits + pattern_dict_bits
    original_bits = len(data) * 8
    
    # Only beneficial if we get significant compression
    ratio = original_bits / total_compressed_bits if total_compressed_bits > 0 else 1.0
    return ratio if ratio > 1.1 else 1.0  # Minimum 10% benefit threshold

def zero_compression_ratio(data):
    """Zero-based compression - simple but effective for sparse data"""
    if not data:
        return 1.0
    
    zero_count = data.count(0)
    non_zero_count = len(data) - zero_count
    
    if zero_count == 0:
        return 1.0  # No compression benefit
    
    # Store: (position, value) pairs for non-zero bytes + length
    if non_zero_count == 0:
        # All zeros - just store length
        return len(data) / 4  # 4 bytes to store length
    else:
        # Store positions and values of non-zero bytes
        compressed_size = 4 + non_zero_count * 3  # length + (pos:2bytes + val:1byte) pairs
        return len(data) / compressed_size if compressed_size < len(data) else 1.0
    
def cpack_compress_ratio(data, cache_line_size=64):
    """
    C-Pack compression algorithm implementation
    Based on "C-Pack: A High-Performance Microprocessor Cache Compression Algorithm"
    Uses dictionary-based compression with pattern matching
    """
    if len(data) < cache_line_size:
        return 1.0
    
    # C-Pack operates on 32-bit words (4 bytes)
    word_size = 4
    words = []
    
    # Convert data to 32-bit words
    for i in range(0, len(data), word_size):
        if i + word_size <= len(data):
            try:
                word = int.from_bytes(data[i:i+word_size], byteorder='little', signed=False)
                words.append(word)
            except:
                return 1.0
    
    if len(words) < 4:  # Need at least 4 words for meaningful compression
        return 1.0
    
    # C-Pack dictionary patterns (common cache line patterns)
    dictionary = {
        0x00000000: 0,  # Zero
        0xFFFFFFFF: 1,  # All ones
        0x00000001: 2,  # Small integers
        0x80000000: 3,  # Sign bit patterns
        0x7FFFFFFF: 4,  # Max positive int
    }
    
    # Add frequent patterns from the data itself
    word_freq = Counter(words)
    pattern_id = len(dictionary)
    for word, count in word_freq.most_common(8):  # Top 8 frequent patterns
        if count >= 2 and word not in dictionary:  # Must appear at least twice
            dictionary[word] = pattern_id
            pattern_id += 1
    
    # Compression encoding
    compressed_bits = 0
    dictionary_hits = 0
    
    # Pattern matching with run-length encoding
    i = 0
    while i < len(words):
        current_word = words[i]
        
        if current_word in dictionary:
            # Check for run-length of same pattern
            run_length = 1
            while (i + run_length < len(words) and 
                   words[i + run_length] == current_word and 
                   run_length < 16):  # Max run length of 16
                run_length += 1
            
            # Encode: pattern_id + run_length
            pattern_bits = 4  # 4 bits for pattern ID (supports 16 patterns)
            run_bits = 4      # 4 bits for run length (1-16)
            compressed_bits += pattern_bits + run_bits
            
            dictionary_hits += run_length
            i += run_length
        else:
            # Store uncompressed word
            compressed_bits += 32  # Full 32-bit word
            i += 1
    
    # Dictionary overhead (store each pattern once)
    dictionary_overhead = len(dictionary) * 32  # 32 bits per pattern
    
    # Total compressed size
    total_compressed_bits = compressed_bits + dictionary_overhead
    original_bits = len(words) * 32
    
    # Only beneficial if significant compression achieved
    compression_ratio = original_bits / total_compressed_bits if total_compressed_bits > 0 else 1.0
    
    # C-Pack effectiveness depends on pattern frequency
    pattern_effectiveness = dictionary_hits / len(words)
    
    # Apply effectiveness factor (C-Pack works best with >30% pattern coverage)
    if pattern_effectiveness < 0.3:
        compression_ratio = max(compression_ratio * 0.7, 1.0)  # Reduce effectiveness
    
    return min(compression_ratio, 8.0) if compression_ratio > 1.1 else 1.0  # Cap at 8x, minimum 10% benefit

def measure_compression_ratio(data, method='zlib'):
    """Measure compression ratio using memory-appropriate methods"""
    original_size = len(data)
    
    try:
        if method == 'zlib':
            compressed = zlib.compress(data)
            compressed_size = len(compressed)
        elif method == 'rle':
            compressed_size = simple_rle_size(data)
        elif method == 'bdi':
            return bdi_compress_ratio(data)
        elif method == 'fpc':
            return fpc_compress_ratio(data)
        elif method == 'zero':
            return zero_compression_ratio(data)
        elif method == 'cpack':
            return cpack_compress_ratio(data)
        else:
            return 1.0  # No compression
    except Exception:
        return 1.0  # If compression fails, return no benefit
    
    return original_size / compressed_size if compressed_size > 0 else 1.0

