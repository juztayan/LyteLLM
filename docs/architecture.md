# ALVe Architecture

## System Overview

```mermaid
graph TB
    subgraph "ALVe Inference Engine"
        E[Engine Orchestrator]

        subgraph "Memory Management"
            WS[Predictive Weight Streamer]
            KV[Hierarchical KV Cache Manager]
            CP[Semantic Context Pager]
        end

        subgraph "Compute Optimization"
            PM[Dynamic Precision Manager]
            TP[Token & Attention Pruner]
            SD[Speculative Decoding Engine]
            KL[Edge Kernel Layer]
        end

        subgraph "Scheduling"
            LS[Multi-Request Layer Scheduler]
        end

        E --> WS
        E --> KV
        E --> PM
        E --> LS
        E --> TP
        E --> CP
        E --> SD
        E --> KL
    end

    subgraph "KV Cache Tiers"
        HOT[Hot Tier — GPU/SRAM]
        WARM[Warm Tier — System RAM]
        COLD[Cold Tier — Disk/Compressed]
        HOT --> WARM --> COLD
    end

    KV --> HOT

    subgraph "External"
        MODEL[(Model File — GGUF)]
        DISK[(Disk Storage)]
    end

    WS --> MODEL
    COLD --> DISK
```

## Inference Pipeline

```mermaid
sequenceDiagram
    participant User
    participant Engine
    participant WeightStreamer
    participant KVCache
    participant Scheduler
    participant Kernels

    User->>Engine: generate(tokens, max_tokens)
    Engine->>Scheduler: submit(request)

    loop For each layer
        Engine->>WeightStreamer: prefetch(layer + 2)
        Engine->>WeightStreamer: load_layer(layer)
        WeightStreamer-->>Engine: LayerWeights
        Engine->>Scheduler: form_batch(layer)
        Scheduler-->>Engine: LayerBatch
        Engine->>Kernels: attention(Q, K, V)
        Engine->>Kernels: fused_ffn(hidden)
        Engine->>KVCache: store(keys, values)
        Engine->>WeightStreamer: release(layer - 2)
        Engine->>Scheduler: advance_layer()
    end

    loop Token generation
        Engine->>Kernels: sample(logits)
        Kernels-->>Engine: next_token
    end

    Engine-->>User: InferenceResult
```

## Memory Flow

```mermaid
graph LR
    subgraph "Weight Lifecycle"
        DISK_W[Disk] -->|mmap/async| PREFETCH[Prefetch Buffer]
        PREFETCH -->|load| ACTIVE[Active Layer]
        ACTIVE -->|release| FREE[Freed]
    end

    subgraph "KV Cache Lifecycle"
        NEW_KV[New KV Pair] --> HOT_KV[Hot Tier]
        HOT_KV -->|evict + quantize| WARM_KV[Warm Tier]
        WARM_KV -->|evict + compress| COLD_KV[Cold Tier]
        COLD_KV -->|rehydrate| HOT_KV
    end
```

## Module Dependencies

```mermaid
graph TD
    CONFIG[config.py] --> WS[weight_streamer.py]
    CONFIG --> KVC[kv_cache.py]
    CONFIG --> PM[precision_manager.py]
    CONFIG --> LS[layer_scheduler.py]
    CONFIG --> TP[token_pruner.py]
    CONFIG --> CP[context_pager.py]
    CONFIG --> SD[speculative_decoder.py]
    CONFIG --> KL[kernels.py]

    ENGINE[engine.py] --> WS
    ENGINE --> KVC
    ENGINE --> PM
    ENGINE --> LS
    ENGINE --> TP
    ENGINE --> CP
    ENGINE --> SD
    ENGINE --> KL
    ENGINE --> CONFIG

    style ENGINE fill:#ff6b6b,color:#fff
    style CONFIG fill:#4ecdc4,color:#fff
```

## Design Principles

1. **Memory-First** — Every decision optimizes memory hierarchy
2. **Toggleable** — All features via config flags; no hardcoded behaviors
3. **Modular** — Subsystems are independent; no circular dependencies
4. **Graceful** — Features degrade safely; never crash on disable
5. **Measurable** — Every subsystem exposes stats for benchmarking
