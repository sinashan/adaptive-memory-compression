import numpy as np
from collections import Counter

def generate_controlled_entropy_block(size_bytes=64, bit_prob=0.5):
    """Generate block with controlled bit probability - default to 64B cache line size"""
    bits = np.random.choice([0, 1], size=size_bytes*8, p=[1-bit_prob, bit_prob])
    return np.packbits(bits).tobytes()

def generate_diverse_entropy_patterns():
    """Generate 64-byte blocks with entropy ranging from ~0 to >8 bits/symbol"""
    patterns = []
    block_size = 64  # Cache line size
    
    # Very low entropy patterns (0-2 bits)
    # Pattern 1: All zeros (theoretical entropy = 0)
    all_zeros = b'\x00' * block_size
    patterns.append(('all_zeros', all_zeros))
    
    # Pattern 2: Two alternating bytes (entropy = 1 bit)
    alternating = (b'\x00\xFF' * (block_size // 2))
    patterns.append(('alternating_2', alternating))
    
    # Pattern 3: Four repeating bytes (entropy = 2 bits)
    four_pattern = (b'\x00\x01\x02\x03' * (block_size // 4))
    patterns.append(('four_pattern', four_pattern))
    
    # Pattern 4: Eight-byte repeated pattern (common cache line pattern)
    eight_pattern = (b'\x00\x01\x02\x03\x04\x05\x06\x07' * (block_size // 8))
    patterns.append(('eight_pattern', eight_pattern))
    
    # Pattern 5: Sparse cache line (entropy ~1-3 bits)
    sparse_block = np.zeros(block_size, dtype=np.uint8)
    sparse_indices = np.random.choice(block_size, size=4, replace=False)  # 4 non-zero values
    sparse_block[sparse_indices] = np.random.randint(1, 255, size=4)
    patterns.append(('sparse', sparse_block.tobytes()))
    
    # Pattern 6: Instruction-like pattern (x86 instructions have patterns)
    # Simulate instruction opcodes and operands
    instruction_pattern = np.array([
        0x48, 0x89, 0xe5,  # mov %rsp,%rbp
        0x48, 0x83, 0xec, 0x10,  # sub $0x10,%rsp
        0xc7, 0x45, 0xfc, 0x00, 0x00, 0x00, 0x00,  # movl $0x0,-0x4(%rbp)
    ] * (block_size // 14))[:block_size]  # Repeat to fill block
    patterns.append(('instruction_like', instruction_pattern.astype(np.uint8).tobytes()))
    
    # Pattern 7: Pointer array (8-byte pointers)
    pointer_base = 0x7fff0000
    pointers = []
    for i in range(block_size // 8):
        pointer = pointer_base + i * 8
        pointers.extend(list(pointer.to_bytes(8, byteorder='little')))
    patterns.append(('pointer_array', bytes(pointers[:block_size])))
    
    # Pattern 8: Counter/index pattern (BDI-friendly)
    counter_pattern = np.array([i for i in range(block_size // 4)] * 4)[:block_size]
    patterns.append(('counter_pattern', counter_pattern.astype(np.uint8).tobytes()))
    
    # Pattern 9: Text-like data (entropy ~4.7 bits)
    text_chars = np.random.choice(list(b'abcdefghijklmnopqrstuvwxyz '), size=block_size)
    patterns.append(('text_like', bytes(text_chars)))
    
    # Pattern 10: 64 different values (entropy ~6 bits)
    medium_entropy = np.random.choice(64, size=block_size).astype(np.uint8)
    patterns.append(('medium_64vals', medium_entropy.tobytes()))
    
    # Pattern 11: 128 different values (entropy ~7 bits)
    high_entropy = np.random.choice(128, size=block_size).astype(np.uint8)
    patterns.append(('high_128vals', high_entropy.tobytes()))
    
    # Pattern 12: Random bytes (entropy ~8 bits)
    random_bytes = np.random.randint(0, 256, size=block_size, dtype=np.uint8)
    patterns.append(('random_256vals', random_bytes.tobytes()))
    
    # Pattern 13: Mixed entropy - structured prefix + random suffix
    mixed = np.concatenate([
        np.zeros(block_size // 2, dtype=np.uint8),  # Low entropy part
        np.random.randint(0, 256, size=block_size // 2, dtype=np.uint8)  # High entropy part
    ])
    patterns.append(('mixed_entropy', mixed.tobytes()))
    
    # Pattern 14: Float array pattern (common in scientific computing)
    float_values = np.array([1.0, 2.0, 3.0, 4.0] * (block_size // 32))
    float_bytes = float_values.astype(np.float64).tobytes()[:block_size]
    patterns.append(('float_array', float_bytes))
    
    # Pattern 15: Bit vector pattern (common in databases)
    bit_vector = np.packbits(np.random.choice([0, 1], size=block_size*8, p=[0.9, 0.1]))[:block_size]
    patterns.append(('bit_vector', bit_vector.tobytes()))
    
    return patterns

def generate_memory_realistic_patterns():
    """Generate patterns specifically designed for memory system evaluation"""
    patterns = []
    cache_line_size = 64
    
    # Cache-friendly patterns
    
    # Pattern 1: Zero page (common in OS)
    zero_page = b'\x00' * cache_line_size
    patterns.append(('zero_page', zero_page))
    
    # Pattern 2: Page table entries (8-byte aligned)
    pte_pattern = []
    base_addr = 0x1000
    for i in range(cache_line_size // 8):
        pte = (base_addr + i * 0x1000) | 0x3  # Present + writable
        pte_pattern.extend(list(pte.to_bytes(8, byteorder='little')))
    patterns.append(('page_table', bytes(pte_pattern)))
    
    # Pattern 3: Struct array (common in applications)
    struct_pattern = []
    for i in range(cache_line_size // 16):  # 16-byte structs
        struct_data = [
            i & 0xFF, (i >> 8) & 0xFF,  # ID (2 bytes)
            0, 0,  # Padding (2 bytes)
            *list((i * 1000).to_bytes(4, byteorder='little')),  # Value (4 bytes)
            *list((i * 100).to_bytes(8, byteorder='little'))   # Pointer (8 bytes)
        ]
        struct_pattern.extend(struct_data)
    patterns.append(('struct_array', bytes(struct_pattern[:cache_line_size])))
    
    # Pattern 4: Hash table bucket (mix of pointers and data)
    hash_bucket = []
    for i in range(cache_line_size // 32):  # 32-byte bucket entries
        entry = [
            *list((0x7f0000000000 + i * 32).to_bytes(8, byteorder='little')),  # Next pointer
            *list(hash(f"key_{i}").to_bytes(8, byteorder='little', signed=True)),  # Hash value
            *list(f"key_{i:04d}".encode()[:8]),  # Key (8 bytes)
            *list(f"val_{i:04d}".encode()[:8])   # Value (8 bytes)
        ]
        hash_bucket.extend(entry)
    patterns.append(('hash_bucket', bytes(hash_bucket[:cache_line_size])))
    
    return patterns

def generate_realistic_patterns():
    """Keep original function for compatibility"""
    return generate_diverse_entropy_patterns()

def generate_cache_line_patterns():
    """Generate realistic 64B cache line patterns for memory system research"""
    return generate_diverse_entropy_patterns() + generate_memory_realistic_patterns()