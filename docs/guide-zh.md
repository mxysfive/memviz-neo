# 显存分析与实测

## 启动

本项目支持 PyTorch CUDA、torch_npu 原生分配器的 `.pickle` 快照。可直接使用静态构建查看快照和比较两组训练。AI 分析需要可选的本地服务。

在仓库根目录使用 Node 22+、pnpm 10、Rust 和 wasm-pack 构建。已有与 Cargo.lock 匹配的 wasm-bindgen CLI 也可以完成构建。

```bash
rustup target add wasm32-unknown-unknown
pnpm --dir web install --frozen-lockfile
pnpm --dir web build
python3 -m pip install ./python
python3 -m memviz_neo.serve
```

打开终端打印的完整地址。服务绑定本机 127.0.0.1，默认端口 8765。地址中的会话令牌可调用本机 AI 服务，请勿分享。远程开发可转发同一端口。每次重启都会生成新令牌。

## 采集一个训练步

在训练环境安装 `./python`，保留现有 PyTorch 和驱动版本。Ascend 需要匹配的 torch_npu。先设置当前设备，每个进程采集一个 rank。

```python
import os
from memviz_neo import MemoryCapture

rank = int(os.environ.get("RANK", "0"))
optimizer.zero_grad(set_to_none=True)
with MemoryCapture(f"trace/rank{rank}.pickle", backend="npu",
                   max_entries=150_000) as capture:
    with capture.region("Forward"):
        loss = model(**batch).loss
    with capture.region("Backward"):
        loss.backward()
    with capture.region("Optimizer"):
        optimizer.step()
```

GPU 使用 `backend="cuda"`。区域会同时发出 PyTorch `record_function`，启用 PyTorch profiler 时可在采集结果中查看同名范围。快照增加可选的 `memviz_ranges` 字段，原有字段保留。区域边界对应首尾分配器事件。没有分配器事件的范围不画色条。时间戳缺失时改用事件序号，不能由此推断耗时。多个同名区域按名字汇总，嵌套区域可重复计入同一分配。

该接口使用 PyTorch 私有分配器 API，独占进程级内存历史记录。每个边界都会读取一次快照，建议只标记少量关键阶段。采集会影响耗时，请单独进行性能计时。历史环形缓冲区触及上限时，接口发出警告并省略可能错位的区间，可缩短窗口或增大 `max_entries` 后重采。

## 从差异定位到堆栈

1. 每轮训练使用独立目录，文件名包含 `rank0`、`rank_0` 或 `rank-0` 等编号。没有编号的单文件按 R0 处理。同一轮有重复编号时会提示重新选择。
2. 打开 A 后进入 **Overview · AI**。卡片给出最大值、最小值及其差额。Reserved 和 Allocated 是快照结束值，Peak 从事件窗口重建。分池说明比较一对最大、最小 rank。点列头排序，点左侧 rank 切换阶段统计，点表格中的 rank 返回 A 的时间线。
3. 用 **Compare run B** 多选另一轮的文件。按编号匹配，差值为 B 减 A，百分比以 A 为分母。缺失显示横线，A 为零时不计算百分比。可切换 A/B 的极差。阶段表统计 `alloc` 事件的累计分配量，包含释放后再分配的字节。A/B 只比较显存快照，不导入算子耗时数据库。
4. 打开文件前选 **Detail → Region** 可先看聚合轮廓。在时间线上拖选横向范围，点 **Load stacks**，或点训练阶段色条。先筛选区间内存活过的分配，再按大小取最多 20,000 个。选 **all** 展开当前范围全部匹配。未展开部分显示灰色聚合块。**Full trace** 清除区间限制。详细堆栈与火焰图按需生成，原始 pickle 仍需完整读取、解析、配对。分配器历史保留全窗以便回放。
5. 时间线获得焦点后，W/S 缩放，A/D 或左右键平移，上下键纵移，Ctrl/Cmd 拖动平移，Ctrl/Cmd 滚轮缩放，Alt 拖动放大，Shift+Z 聚焦选区，K 保存区间至当前 rank，Ctrl/Cmd+0 复位，Ctrl/Cmd+F 搜索堆栈。保留 R/T 拖动标尺。参考 [MindStudio Insight 时间线快捷键](https://mindstudio-docs-master.readthedocs.io/zh-cn/latest/msinsight/docs/zh/best_practices/Keyboard_Shortcuts/)。

![反向传播区间按需加载的显存块](screenshots/region.png)

## 可选 AI 分析

| 选择 | 服务端配置 |
| --- | --- |
| Codex · CLI login | 在本机运行 `codex login`，服务进程可执行 `codex exec` |
| Claude Code · CLI login | 在本机登录 Claude Code，服务进程可执行 `claude -p` |
| Codex · OpenAI API | `OPENAI_API_KEY`，可选 `OPENAI_MODEL`、`OPENAI_BASE_URL`，使用 [Responses](https://developers.openai.com/api/reference/resources/responses/methods/create) |
| Claude · Anthropic API | `ANTHROPIC_API_KEY`，可选 `ANTHROPIC_MODEL`、`ANTHROPIC_BASE_URL`，使用 [Messages](https://platform.claude.com/docs/en/api/messages/create) |
| DeepSeek · API | `DEEPSEEK_API_KEY`，可选 `DEEPSEEK_MODEL`、`DEEPSEEK_BASE_URL`，使用 [Chat Completions](https://api-docs.deepseek.com/) |

在启动服务前设置环境变量。OpenAI 和 Anthropic 的默认根地址含 `/v1`，DeepSeek 默认使用 `https://api.deepseek.com`。自定义根地址不包含最终接口路径。按账号权限选择可用模型。

可在 A 中先选中色块，再进入总览。**Preview request** 显示待发送的问题、各 rank 字节数、阶段名、当前范围和选中块信息。函数名默认关闭。请检查自定义阶段名和问题是否包含敏感内容。只有点击 **Send for analysis** 才会调用服务，可能产生 API 费用。CLI 模式使用临时工作目录。原始快照不上传。模型给出的原因需要用堆栈或额外实验验证。

## HyperParallel 验证

使用 [训练示例](../examples/hyperparallel_capture.py) 运行 HyperParallel `4144bb24` 的 HyperAutoModelForCausalLM 和 TextTrainer。8 张 Ascend 950DT，PyTorch 2.9.0、torch_npu 2.9.0.post9、Transformers 5.25.1。完整 Qwen3-30B-A3B 48 层，离线 Wiki 数据，BF16，FSDP8，EP1，完整激活重算，global batch 8，micro batch 1。两轮各从同一权重执行一个优化器步，关闭检查点保存。

该组合在 meta 初始化后出现非持久化 RoPE 缓冲区为 NaN 的情况。示例仅在显式设置下用模型原生构造函数重新生成频率，不改模型权重。正常环境不需要设置这个变量。

```bash
# HP 指向已安装的 HyperParallel 源码，MODEL 为完整权重目录
# DATA 为离线索引数据前缀，旁边应有同名 .bin 和 .idx
export MEMVIZ_RESTORE_QWEN_ROPE=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
script="$PWD/examples/hyperparallel_capture.py"
for seq in 512 4096; do
  mkdir -p "qwen$seq"
  (cd "qwen$seq" && torchrun --standalone --nproc_per_node=8 "$script" \
    "$HP/examples/training_demo/qwen3_moe/train_parallel_full_offline.yaml" \
    --model.pretrained_model_name_or_path="$MODEL" \
    --dataset.model_assets.tokenizer.pretrained_model_name_or_path="$MODEL" \
    --dataset.data_path="$DATA" --dataset.data_config.seq_length="$seq" \
    --training.train_iters=1 --checkpoint.save_ckpt=false)
done
```

| 序列长度 | Loss | 梯度范数 | Allocated，MiB | Peak，MiB | R0–3 Reserved，MiB | R4–7 Reserved，MiB |
| --- | --- | --- | --- | --- | --- | --- |
| 512 | 2.29652 | 13.75 | 14,711.50 | 22,388.19 | 23,058 | 23,060 |
| 4096 | 2.29139 | 9.0625 | 14,711.50 | 22,389.99 | 23,156 | 23,162 |

4096 组各 rank 大块池均为 23,140 MiB，小块池分别为 16 和 22 MiB。6 MiB 极差来自小块池。两组末尾已分配字节数一致。反向累计分配量从 237.1 增至 347.2 GiB，不能把这个增量解释为同时占用的显存。单步结果只验证采集和展示，不能说明长期收敛、泄漏或加速比。
