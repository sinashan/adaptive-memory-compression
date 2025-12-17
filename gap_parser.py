import re
from collections import defaultdict
import numpy as np
from entropy_analysis import compute_multi_scale_entropy
from compression import measure_compression_ratio

class GAPTraceParser:
    def __init__(self, trace_file):
        self.trace_file = trace_file
        self.memory_blocks = {}
        self.access_pattern = []
        
    def parse_trace(self):
        """Parse GAP benchmark trace file"""
        print(f"Parsing trace file: {self.trace_file}")
        
        with open(self.trace_file, 'rb') as f:
            for line_num, line in enumerate(f):
                try:
                    # Decode binary line
                    line_str = line.decode('utf-8', errors='ignore').strip()
                    if not line_str:
                        continue
                        
                    # Parse: address R/W size data
                    parts = line_str.split()
                    if len(parts) < 4:
                        continue
                        
                    address = parts[0]
                    rw_type = parts[1] 
                    size = int(parts[2])
                    data_hex = parts[3]
                    
                    # Skip TOOLARGE entries
                    if data_hex == 'TOOLARGE':
                        continue
                        
                    # Convert hex data to bytes
                    if len(data_hex) % 2 == 0:  # Valid hex string
                        try:
                            data_bytes = bytes.fromhex(data_hex)
                            if len(data_bytes) == size:
                                self.process_memory_access(address, rw_type, size, data_bytes)
                        except ValueError:
                            # Invalid hex data, skip
                            continue
                            
                except Exception as e:
                    # Skip malformed lines
                    continue
                    
                if line_num % 100000 == 0:
                    print(f"Processed {line_num} lines...")
        
        print(f"Parsed {len(self.memory_blocks)} unique memory blocks")
        return self.aggregate_blocks()
    
    def process_memory_access(self, address, rw_type, size, data_bytes):
        """Process individual memory access"""
        # Convert address to block address (64B blocks to match synthetic data)
        block_size = 64  # Match synthetic cache line size
        addr_int = int(address, 16)
        block_addr = addr_int & ~(block_size - 1)
        block_offset = addr_int - block_addr
        
        # Initialize block if not seen
        if block_addr not in self.memory_blocks:
            self.memory_blocks[block_addr] = {
                'data': bytearray(block_size),
                'coverage': [False] * block_size,
                'access_count': 0
            }
        
        # Update block data
        block = self.memory_blocks[block_addr]
        end_offset = min(block_offset + len(data_bytes), block_size)
        
        if block_offset < block_size:
            # Copy data into block
            copy_len = end_offset - block_offset
            block['data'][block_offset:end_offset] = data_bytes[:copy_len]
            
            # Mark as covered
            for i in range(block_offset, end_offset):
                block['coverage'][i] = True
                
        block['access_count'] += 1
        
        # Store access pattern for analysis
        self.access_pattern.append({
            'address': block_addr,
            'offset': block_offset, 
            'size': size,
            'type': rw_type,
            'data_sample': data_bytes[:8]  # Store first 8 bytes for pattern analysis
        })
    
    def aggregate_blocks(self):
        """Convert memory blocks to analysis format"""
        patterns = []
        
        for block_addr, block_info in self.memory_blocks.items():
            # Only analyze blocks with reasonable coverage
            coverage_ratio = sum(block_info['coverage']) / len(block_info['coverage'])
            
            if coverage_ratio > 0.1:  # At least 10% coverage
                # Fill uncovered areas with zeros (common in sparse memory)
                final_data = bytes(block_info['data'])
                
                # Classify the block type
                block_type = self.classify_gap_block(final_data, block_info)
                
                patterns.append((
                    f"gap_block_{block_addr:016x}_{block_type}", 
                    final_data
                ))
        
        return patterns
    
    def classify_gap_block(self, data, block_info):
        """Classify GAP memory block type"""
        zero_ratio = data.count(0) / len(data)
        unique_bytes = len(set(data))
        access_count = block_info['access_count']
        
        # GAP-specific patterns
        if zero_ratio > 0.8:
            return "sparse_graph"
        elif unique_bytes < 16:
            return "structured_graph" 
        elif access_count > 100:
            return "hot_graph_data"
        elif self.is_pointer_like(data):
            return "pointer_array"
        elif unique_bytes > 200:
            return "mixed_graph_data"
        else:
            return "unknown_graph"
    
    def is_pointer_like(self, data):
        """Detect pointer-like patterns (8-byte aligned, high addresses)"""
        if len(data) < 8:
            return False
            
        # Check for 8-byte patterns that look like pointers
        pointer_count = 0
        for i in range(0, len(data) - 7, 8):
            value = int.from_bytes(data[i:i+8], byteorder='little')
            # Typical user space pointers on x64
            if 0x400000 <= value <= 0x7fffffffffff:
                pointer_count += 1
                
        return pointer_count > len(data) // 16  # >50% look like pointers