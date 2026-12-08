# 3 gguf模型文件格式、mmap加载和量化原理

## gguf文件格式
使用 llama.cpp 自带的 gguf_dump.py 可以拆解gguf文件结构
```bash
python3 llama.cpp/gguf-py/gguf/scripts/gguf_dump.py \
  --no-tensors llama.cpp/models/qwen2.5-3b-instruct-q4_k_m.gguf
```
![qwen2.5-3B的gguf文件内容](../images/3-gguf.png)
这里记录比较重要的参数:
| 序号 | 字段名 | 值 | 说明 |
| ---- | ---- | ---- | ---- |
| 1 | GGUF.version | 3 | GGUF 文件格式版本号（v3），加载器据此校验格式兼容性 |
| 2 | GGUF.tensor_count | 435 | 文件内包含的权重张量总数 |
| 3 | GGUF.kv_count | 26 | 文件头中元数据键值对（KV）的数量（不含前 3 项文件头基础字段） |
| 4 | general.architecture | 'qwen2' | 关键的路由键，llama.cpp根据该键映射张量名称并在llama_decode中选择对应的构图函数 |
| 9 | general.size_label | '3.4B' | 模型参数规模标签（Qwen2.5-3B 实际参数约 3.4B） |
| 10 | qwen2.block_count | 36 | Transformer 层数（共 36 层），对应 `-ngl` 可卸载到 GPU 的最大层数与 KV Cache 层数 |
| 11 | qwen2.context_length | 32768 | 模型原生支持的最大上下文长度（32K），决定 `-c` 的默认上限 |
| 12 | qwen2.embedding_length | 2048 | 隐藏层维度（d_model = 2048），每个注意力头维度为 2048 / 16 = 128 |
| 13 | qwen2.feed_forward_length | 11008 | FFN（SwiGLU）中间层维度，是单层权重参数量的主要来源 |
| 14 | qwen2.attention.head_count | 16 | 注意力机制的 Query 头数（n_head = 16） |
| 15 | qwen2.attention.head_count_kv | 2 | KV 头数（n_kv = 2）；采用 GQA（每 8 个 Q 头共享 1 组 KV 头），相比 MHA 将 KV Cache 显存压缩至 1/8 |
| 16 | qwen2.rope.freq_base | 1000000.0 | RoPE 旋转位置编码基频（10^6），较大的基频用于支撑 32K 长上下文 |
| 17 | qwen2.attention.layer_norm_rms_epsilon | 9.999999974752427e-07 | RMSNorm 防止除零的平滑系数（约 1e-6） |
| 18 | general.file_type | 15 | 量化类型枚举值，`15` 对应 `LLAMA_FTYPE_MOSTLY_Q4_K_M`（绝大多数二维张量为 Q4_K_M 量化） |
| 19 | tokenizer.ggml.model | 'gpt2' | 分词器基础算法类型，这里表示字节级 BPE（Byte-level BPE） |
| 20 | tokenizer.ggml.pre | 'qwen2' | 预分词规则，决定文本送入 BPE 合并前的切分方式 |
| 21 | tokenizer.ggml.tokens | 长度 151936 的数组 | 完整词表（词表大小 151936），直接内嵌在 GGUF 中，无需外部 `tokenizer.json` |
| 23 | tokenizer.ggml.merges | 长度 151387 的数组 | BPE 合并规则表，共 151387 条 |
| 24 | tokenizer.ggml.eos_token_id | 151645 | 结束符（EOS）Token ID，解码生成该 token 时停止输出 |
| 26 | tokenizer.ggml.bos_token_id | 151643 | 起始符（BOS）Token ID（结合序号 27 `add_bos_token = False`，推理时不自动前置添加 BOS） |
| 28 | tokenizer.chat_template | Jinja2 模板字符串 | 内嵌的对话模板，对应 `llama-server --jinja` 参数，用于按模型规范拼接多轮对话与工具调用格式 |
| 29 | general.quantization_version | 2 | 量化格式版本号，供推理引擎按对应版本解析量化块结构 |

可以看到，GGUF 是一个**自包含**的单文件格式：除了 435 个权重张量外，还将模型架构超参、量化元信息、完整词表与 BPE 合并规则、以及 Jinja2 对话模板全部打包在文件头部的元数据区，因此 `llama.cpp` 只需加载单个 `.gguf` 文件即可完成分词、构图、对话模板渲染和推理全流程。

## 量化块内存布局与bpw
接下来开始深入源码分析（量化块结构体定义在 `ggml/src/ggml-common.h` 中）。

### 全局常量
`ggml/src/ggml-common.h L89-L90`
```c
#define QK_K 256
#define K_SCALE_SIZE 12
```
- `QK_K = 256`：K-Quant 的**超级块（Super-block）**大小，每 256 个权重打包成一个大包。
- `K_SCALE_SIZE = 12`：用于 `block_q4_K` 和 `block_q5_K` 的 `scales` 数组字节长度。超级块内 256 个权重分为 8 个子块（每子块 32 个权重），非对称量化下每个子块需要 1 个 `scale` 和 1 个 `min`，共 $8 \times 2 = 16$ 个参数；将这 16 个参数各自再量化为 6-bit 无符号整数（范围 `0~63`），总计 $16 \times 6 = 96\text{ bit} = 12\text{ 字节}$。

### bpw
`bpw`（bits per weight）：每个权重平均占用的**比特数（bit）**。  
该指标可用于精确估算量化后模型文件的体积，也直接决定 Decode 阶段的理论显存带宽吞吐上限。
> **计算方式**：$\text{bpw} = \frac{\text{sizeof(block)} \times 8}{\text{块内权重数}}$

### block_q8_0 对称分组量化
`ggml/src/ggml-common.h L251-L256`
```c
#define QK8_0 32
typedef struct {
    ggml_half d;       // delta (FP16, 2B)
    int8_t  qs[QK8_0]; // quants (32 * 1B = 32B)
} block_q8_0;
```
- 每块包含 32 个权重，总大小：$2 + 32 = 34\text{ 字节}$。
- **$\text{bpw} = \frac{34 \times 8}{32} = 8.5$**
- 笔记 1 中使用 `-ctk q8_0 -ctv q8_0` 对 KV Cache 做量化时，底层采用的正是这个结构。

### block_q4_0 4-bit 对称量化
`ggml/src/ggml-common.h L194-L199`
```c
#define QK4_0 32
typedef struct {
    ggml_half d;           // delta (FP16, 2B)
    uint8_t qs[QK4_0 / 2]; // nibbles / quants (16B，每字节存 2 个 4-bit 权重)
} block_q4_0;
```
- 每块包含 32 个权重，总大小：$2 + 16 = 18\text{ 字节}$。
- **$\text{bpw} = \frac{18 \times 8}{32} = 4.5$**
- 对照同文件的 `block_q4_1`（`ggml-common.h L201-L212`）：在 `block_q4_0` 基础上增加了一个 FP16 最小值偏置 `ggml_half m`（改为非对称量化），结构体变为 $2 + 2 + 16 = 20\text{ 字节}$，对应 $\text{bpw} = \frac{20 \times 8}{32} = 5.0$。

### block_q4_K 超级块 + 双重量化
`ggml/src/ggml-common.h L323-L338`
```c
// 4-bit quantization
// 8 blocks of 32 elements each
// weight is represented as x = a * q + b
// Effectively 4.5 bits per weight
typedef struct {
    GGML_EXTENSION union {
        struct {
            ggml_half d;    // super-block scale for quantized scales (2B)
            ggml_half dmin; // super-block scale for quantized mins   (2B)
        } GGML_COMMON_AGGR_S;
        ggml_half2 dm;
    } GGML_COMMON_AGGR_U;
    uint8_t scales[K_SCALE_SIZE]; // scales and mins, quantized with 6 bits (12B)
    uint8_t qs[QK_K/2];           // 4-bit quants (128B)
} block_q4_K;
```
- 每超级块包含 256 个权重（拆成 8 个 32 元素子块），总大小：$2 + 2 + 12 + 128 = 144\text{ 字节}$。
- **$\text{bpw} = \frac{144 \times 8}{256} = 4.5$**

**`scales[12]` 的 6-bit 紧凑打包方式**（对应写入 `ggml-quants.c L1598-L1609` 与读取 `get_scale_min_k4` `L889-L896`）：  
将 8 个子块的 6-bit scale 记作 `s0..s7`，6-bit min 记作 `m0..m7`：

| 字节区间 | 高 2 位 (`bit 7..6`) | 中间 2 位 (`bit 5..4`) | 低 4 位 (`bit 3..0`) |
| ---- | ---- | ---- | ---- |
| `scales[0..3]` | `s4..s7` 的高 2 位 | `s0..s3` 的高 2 位 | `s0..s3` 的低 4 位 |
| `scales[4..7]` | `m4..m7` 的高 2 位 | `m0..m3` 的高 2 位 | `m0..m3` 的低 4 位 |
| `scales[8..11]` | `m4..m7` 的低 4 位（占高半字节 `bit 7..4`） | ← 同左 | `s4..s7` 的低 4 位（占低半字节 `bit 3..0`） |

> **核心洞察**：`block_q4_K` 与 `block_q4_0` 同样是 **4.5 bpw**（文件体积完全一致，且 144B 刚好是 16 字节对齐）。但如果给每 32 个权重直接存 FP16 的 `d` 和 `m`（如 `block_q4_1`）需要 5.0 bpw；`Q4_K` 通过**对子块的 `scale` 和 `min` 做二次量化（压到 6-bit）**，用 `Q4_0` 的存储开销换来了非对称量化的表示能力，这是 K-Quant 精度远优于老式 `Q4_0` 的根本原因。

### block_q6_K 6-bit 超级块量化
`ggml/src/ggml-common.h L358-L368`
```c
// 6-bit quantization
// weight is represented as x = a * q
// 16 blocks of 16 elements each
// Effectively 6.5625 bits per weight
typedef struct {
    uint8_t ql[QK_K/2];      // quants, lower 4 bits (128B)
    uint8_t qh[QK_K/4];      // quants, upper 2 bits (64B)
    int8_t  scales[QK_K/16]; // scales, quantized with 8 bits (16B)
    ggml_half d;             // super-block scale (2B)
} block_q6_K;
```
- 每超级块包含 256 个权重（拆成 16 个 16 元素子块），每个权重由 4-bit 低位 `ql` + 2-bit 高位 `qh` 拼接成 6-bit。
- 总大小：$128 + 64 + 16 + 2 = 210\text{ 字节}$。
- **$\text{bpw} = \frac{210 \times 8}{256} = 6.5625$**
- 在 `Q4_K_M` 混合精度方案中，`output.weight` 以及部分敏感层的 `attn_v.weight`、`ffn_down.weight` 会升档使用 `Q6_K`。

### 常见量化块内存布局汇总
| 量化类型 | 块内权重数 | 结构体大小 | 理论 bpw | 量化方式 | 典型用途 |
| ---- | ---- | ---- | ---- | ---- | ---- |
| `block_q8_0` | 32 | 34 B | 8.5 | 对称分组 | 高精度权重量化、KV Cache 量化 |
| `block_q4_0` | 32 | 18 B | 4.5 | 对称分组 | 早期 4-bit 基准量化 |
| `block_q4_1` | 32 | 20 B | 5.0 | 非对称分组（FP16 d + m） | 早期非对称 4-bit 量化 |
| `block_q4_K` | 256（8×32） | 144 B | 4.5 | 非对称超级块 + 双重量化 | `Q4_K_M` 主体权重 |
| `block_q6_K` | 256（16×16） | 210 B | 6.5625 | 对称超级块 + 8-bit 子块 scale | `Q4_K_M` 敏感层升精度 |

## 反量化
量化降低了模型文件的大小，并截断了高精度浮点数权重的尾数。在读取完权重后，在处理器内部要把量化后的权重反量化还原成浮点数

### 反量化函数的参数
`x` : 一行量化块数组，包含`nb = k / qk`个连续结构体  
`y` : 该行反量化完成后输出的FP32权重数组  
`k` : 该行的权重总数  

### 4-bit Q4_0反量化
`ggml-quants.c L462-L480`
```c
void dequantize_row_q4_0(const block_q4_0 * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k) {
    static const int qk = QK4_0;

    assert(k % qk == 0);

    const int nb = k / qk;

    for (int i = 0; i < nb; i++) {
        const float d = GGML_FP16_TO_FP32(x[i].d);

        for (int j = 0; j < qk/2; ++j) {
            const int x0 = (x[i].qs[j] & 0x0F) - 8;
            const int x1 = (x[i].qs[j] >>   4) - 8;

            y[i*qk + j + 0   ] = x0*d;
            y[i*qk + j + qk/2] = x1*d;
        }
    }
}
```
**Q4_0**中每个权重块的数据类型是**8bit的无符号整数**，前4bit和后4bit分别为两个权重
> 假设这是一个权重块`10010001`, 包含两个权重`1001`和`0001`

由于是无符号数，分离出来的4bit 无符号数需要减去偏移量8再乘缩放因子d 得到权重  
并且在存放权重时，低4位的权重放到`[0, k/2 - 1]`, 高4位的权重放到`[k/2, k - 1]`上，而不是相邻放置，解包后不需要再进行交错洗牌进行整理  
![Q4_0反量化](../images/3-dequantize-q4_0.png)

### Q4_K 反量化
#### 6bit 位打包解码
`ggml-quants.c L889-L896`
```c
static inline void get_scale_min_k4(int j, const uint8_t * GGML_RESTRICT q, uint8_t * GGML_RESTRICT d, uint8_t * GGML_RESTRICT m) {
    if (j < 4) {
        *d = q[j] & 63; *m = q[j + 4] & 63;
    } else {
        *d = (q[j+4] & 0xF) | ((q[j-4] >> 6) << 4);
        *m = (q[j+4] >>  4) | ((q[j-0] >> 6) << 4);
    }
}
```
该函数从`scales[12]`中解出6bit 的 `sc` 和 `m`  
> 假设这是一个块`10010001`, 对于scales[0..7]而言, 低6位储存sc/m，高2位储存scales[8..11]的前两位，即`10` 和 `010001`。
![前八个块](../images/3-scale_min_k4-1.png)
> 而对于scales[8..11]而言，这个块的内容是`1001`和`0001`,需要和前8个块储存的首2位拼接
![后四个块](../images/3-scale_min_k4-2.png)  