# ALVe Benchmarks

This directory will contain benchmark scripts and results for ALVe.

## Metrics Tracked

| Metric | Description |
|--------|-------------|
| p50 / p99 token latency | Median and tail latency per token |
| Tokens per second | Generation throughput |
| VRAM usage | Peak GPU memory consumption |
| RAM usage | Peak system memory consumption |
| Memory bandwidth utilization | How efficiently bandwidth is used |
| Cache miss ratio | KV cache tier miss rates |
| Energy consumption | Watt-hours per inference (edge critical) |

## Planned Test Scenarios

- 8B model on 8GB RAM
- 13B model on consumer laptop (16GB RAM)
- 32k context length stress test
- Multi-session concurrent load
- Long-running session stability (1hr+)

## Running Benchmarks

```bash
# Coming soon
python benchmarks/run_benchmark.py --model path/to/model.gguf --scenario edge_8b
```
