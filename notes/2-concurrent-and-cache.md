# 2 并发推理、Continuous Batching、动态批处理和共享
本实验均使用qwen2.5-3B模型

## 并发推理
在启动llama-server时添加 -np N 的参数可以设定服务并发数量  
```bash
./build/bin/llama-server -m models/qwen2.5-3b-instruct-q4_k_m.gguf \
          -ngl 99 -c 8192 -cb --port 8080 -np 1
```
然后启动并发压测脚本 bench_concurrent.py，根据并发数同步修改-c的参数
```bash
python3 bench_concurrent.py -c 1 --max-tokens 256
```
并发数1 -> 4 -> 8  
![不同并发数下的单路速度与总速度](../images/2-concurrent-bench.png)

可以看到随着并发数的增加，单路速度下降但是总吞吐速度近乎翻倍  
这是因为在单并发时，decode阶段读取一次完整的权重参数只计算出一个token  
而在多并发时，decode阶段读取一次完整的权重参数会计算出多个token，每次吞吐量相比单并发或者少并发数都翻倍  

| 并发数 | 平均TTFT | 平均延迟 | 单路吞吐 | 总吞吐 |
| ---- | ---- | ---- | ---- | ---- |
| 1 | 0.059s | 2.420s | 105.79 tok/s | 105.70 tok/s |
| 2 | 0.053s | 2.548s | 100.49 tok/s | 200.89 tok/s |
| 4 | 0.067s | 2.737s | 93.53 tok/s | 373.87 tok/s |
| 8 | 0.108s | 3.182s | 80.47 tok/s | 642.57 tok/s |
| 16 | 0.187s | 4.114s | 61.47 tok/s | 960.99 tok/s |
| 32 | 0.283s | 4.920s | 41.05 tok/s | 1309.12 tok/s |
| 64 | 0.545s | 8.294s | 24.36 tok/s | 1552.44 tok/s |

> 注：表中“单路吞吐”为该并发数下所有请求单路速度的均值。`c=16` 时有 2 路请求分别生成 228、229 tokens 后提前结束（总输出 4041 tokens）；`c=32` 和 `c=64` 时每路均生成 202 tokens（总输出分别为 6464、12928 tokens）。从 1 并发扩展到 64 并发，系统总吞吐由 `105.70 tok/s` 提升到 `1552.44 tok/s`，同时平均 TTFT 从 `0.059s` 增至 `0.545s`、单路吞吐从 `105.79 tok/s` 降至 `24.36 tok/s`。


## KV 内存分配
使用命令启动 llama-server 多并发服务 
```bash
./build/bin/llama-server -m models/qwen2.5-3b-instruct-q4_k_m.gguf -ngl 99 -fa 1 -c 8192 -np 4 --port 8080
```
在启动日志可以看到这样一行:
```
I srv    load_model: initializing, n_slots = 4, n_ctx_slot = 2048, kv_unified = 'false'
```
在不添加 -kvu(kv_unified kv内存共享)参数时，8192的上下文大小会被四路并发的slot平分，每路2048，显存占用为2.3G  
而添加 -kvu 参数开启共享后，日志的同一行变成了这样
```
I srv    load_model: initializing, n_slots = 4, n_ctx_slot = 8192, kv_unified = 'true'
```
现在8192的上下文大小由四路并发的slot共享，kv_unified处于开启状态，显存占用仍为2.3G

## Continuous Batching
多并发llama的decode阶段是分批次进行的，动态批处理下如果批次中有空的slot，新请求可以直接插入，而静态批处理下必须等待这一批处理完成
在之前命令的基础上，添加 -nocb 参数开启静态批处理，并发数设定为4, 继续使用脚本同时开8路进行并发压测
```bash
python ./bench_concurrent.py \
            --max-tokens-list 512,32,32,32,32,32,32,32 \
            --stagger 0.02 \
            --prompt "请非常详尽地讲解操作系统中虚拟内存、分页、分段、TLB、缺页中断与页面置换算法的工作原理，不少于1200字。"
```
这里指定了八个请求分别为一个长请求和七个短请求，并加入0.02秒的错峰发送间隔使第一个长请求能够进入第一个批次  
静态批处理的压测结果:
![静态批处理八路压测](../images/2-nocb.png)
开启动态批处理(-cb)后:
![动态批处理八路压测](../images/2-cb.png)
对比可以发现，短请求其实在一秒内就能完成，但是静态批处理下短请求处理了五秒多，这是因为512的长请求进入了当前批次运行后，即使存在3个slot空位短请求也不能插入，等待长请求所在的批次结束并释放后下一批才进入    
对于在线LLM服务，动态批处理显然是更优方案

## Prefix Caching 共享长前缀
共享长前缀时，会复用KV Cache显著降低 TTFT  

启动llama-server服务，设定并发数为1,确保两次请求都会命中同一个slot  
然后启动两次测试脚本(--no-cache时禁用缓存复用)，一次带 --no-cache 参数，一次不带参数直接启动
```bash
python test_prefix_cache.py --no-cache
```
禁用缓存复用:
![禁用缓存复用](../images/2-no-cache.png)
启用缓存复用:
![启用缓存复用](../images/2-cache.png)
可以看到共享长前缀时同一会话的第二次对话TTFT显著降低,从0.688下降到0.021