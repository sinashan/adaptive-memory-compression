# Adaptive Memory Compression

Adaptive compression algorithm selection for memory systems using entropy-based cost modeling. Includes C-Pack implementation, GAP benchmark analysis, and γ parameter optimization.

## Overview

This project implements an adaptive compression policy that automatically selects the best compression algorithm for memory blocks based on their entropy characteristics and latency constraints. The system evaluates multiple memory-appropriate compression algorithms and uses a mathematical cost model to optimize the trade-off between compression ratio and latency overhead.

## Features

- **6 Memory Compression Algorithms**: RLE, Huffman, BDI, FPC, Zero-Compression, C-Pack
- **Entropy-Based Analysis**: Multi-scale Shannon entropy computation (1-byte, 2-byte, 4-byte)
- **Adaptive Policy**: Mathematical cost model G_i(H) = R_i(H) - γ * λ_i
- **Real-World Evaluation**: GAP benchmark suite analysis (BFS, PageRank, Connected Components, etc.)
- **Parameter Optimization**: γ sensitivity analysis for latency vs. compression trade-offs
- **Comprehensive Visualization**: Performance plots, entropy distributions, accuracy analysis

## Algorithms Implemented

### Core Compression Methods
- **RLE**: Run-Length Encoding for highly repetitive data
- **Huffman**: Variable-length encoding via zlib
- **BDI**: Base-Delta-Immediate for numerical data patterns
- **FPC**: Frequent Pattern Compression for common memory patterns
- **Zero**: Sparse data compression for zero-heavy blocks
- **C-Pack**: Dictionary-based compression from Xi Chen et al. paper

### Adaptive Policy
```
G_i(H) = R_i(H) - γ * λ_i
```
Where:
- `R_i(H)`: Entropy-dependent compression ratio function
- `λ_i`: Relative latency overhead (L_i/L_0)
- `γ`: Latency sensitivity parameter

## Installation

```bash
git clone https://github.com/sinashan/adaptive-memory-compression.git
cd adaptive-memory-compression
pip install -r requirements.txt
```

### Dependencies
- Python 3.8+
- NumPy, Matplotlib, Pandas, SciPy

## Usage

### Quick Start
```bash
python main.py
```

### GAP Benchmark Setup
Download GAP benchmark trace files and organize in GAP directory:
```
GAP/
├── bc_scale16_deg4_trace.bin
├── bfs_scale16_deg4_trace.bin
├── cc_scale16_deg4_trace.bin
└── pr_scale16_deg4_trace.bin
```

### Individual Components

**Entropy Analysis:**
```python
from entropy_analysis import compute_multi_scale_entropy
entropies = compute_multi_scale_entropy(data)
```

**Compression Measurement:**
```python
from compression import measure_compression_ratio
ratio = measure_compression_ratio(data, 'cpack')
```

**Adaptive Policy:**
```python
from adaptive_policy import adaptive_compression_policy
method, gain, all_gains = adaptive_compression_policy(data, gamma=1.0)
```

## Project Structure

```
adaptive-memory-compression/
├── main.py                 # Main analysis pipeline
├── compression.py          # Compression algorithms implementation
├── adaptive_policy.py      # Cost model and algorithm selection
├── entropy_analysis.py     # Shannon entropy computation
├── evaluation.py           # Performance evaluation and metrics
├── visualization.py        # Plotting and analysis visualization
├── gap_analysis.py         # GAP benchmark suite analysis
├── gap_parser.py          # GAP trace file parser
├── data_generation.py     # Synthetic data pattern generation
├── requirements.txt       # Python dependencies
├── data/                  # Generated analysis results (CSV)
├── plots/                 # Generated visualizations
└── GAP/                   # GAP benchmark trace files
```

## Results

### Key Findings
- **Optimal γ**: Synthetic patterns achieve best accuracy at γ=1.2, GAP workloads at γ=1.5
- **Algorithm Performance**: BDI dominates low-entropy data (H<3), Huffman for medium entropy (3<H<6)
- **Real vs. Synthetic**: GAP workloads show different entropy distributions than synthetic patterns
- **Prediction Accuracy**: 53.6% overall accuracy on GAP benchmarks, varying by algorithm type

### Algorithm Effectiveness by Data Type
| Entropy Range | Best Algorithm | Typical Ratio |
|---------------|----------------|---------------|
| 0-2 bits | RLE | 7.6x |
| 2-4 bits | BDI | 2.0x |
| 4-6 bits | Huffman | 1.9x |
| >6 bits | None | 1.0x |

## Research Applications

This framework supports research in:
- **Memory System Design**: Cache compression policy optimization
- **Data Characterization**: Entropy-based workload analysis
- **Algorithm Selection**: Adaptive compression in storage systems
- **Performance Modeling**: Latency vs. compression trade-off analysis

## License

MIT License - see LICENSE file for details.

---

**Note**: GAP benchmark trace files are not included in this repository due to size constraints. Download them separately from the GAP benchmark suite.