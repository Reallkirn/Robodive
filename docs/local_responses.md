# 让 Robodive 原版客户端调用本地视觉语言模型

此分支只替换推理端点。`src/` 与基础提交 `86b6f09` 完全一致。原来的感知、模型提示词、工具定义、流式解析、改令和运动控制逻辑继续生效。

```text
Robodive AstraVLMClient   →   http://127.0.0.1:<port>/v1/responses   →   本地模型
Robodive 动作解析器       ←   SSE 工具参数增量                       ←   模型生成的工具调用
```

## 1. 准备环境

- 运行原版 Robodive 的 Python 环境用作客户端。下文用 `$SIM_PY` 指定它。
- 模型服务使用 `$VLM_PY`。实测环境为 Linux、单张 A800、Python 3.11、PyTorch 2.6.0+cu124、Transformers 4.57.6、Accelerate 1.14.0 和 Pillow。服务以 BF16 加载单个本地模型。
- 权重目录需包含本地可用的处理器、分词器和支持工具调用的聊天模板。模型应能按 Qwen 的 `<tool_call>` JSON 格式回复。服务不下载权重，不需要云端密钥。

从仓库根目录运行。将以下路径换成本机目录并选用分配好的 GPU。

```bash
export SIM_PY=/path/to/robodive-env/bin/python
export VLM_PY=/path/to/model-env/bin/python
export MODEL_DIR=/path/to/Qwen3-VL-4B-Instruct
```

若已准备同格式的其他权重，只需更新 `MODEL_DIR`。

## 2. 原样运行现有命令

在客户端命令前加上 [启动脚本](../scripts/with_local_responses.sh)。它在回环地址上选用临时端口，生成一次性本地令牌，只对该次命令设置 `ASTRA_RESPONSES_URL`、`ASTRA_MODEL`、`ASTRA_API_KEY` 和 `ASTRA_PROXY=off`。命令结束后回收模型服务。

先用上游的实时测试。它使用测试图片和预设场景，验证客户端能否收到足够的动作段、是否有缓存命中以及中途取消的行为，不驱动机械臂。

```bash
RUN_LIVE_VLM=1 bash scripts/with_local_responses.sh \
  "$SIM_PY" -m pytest -s -q tests/test_vlm_client.py::test_live_api
```

也可以直接运行原版改令 Demo。此命令仍需原版 LIBERO 环境及视觉服务。使用 `src/eval_libero.py` 时要显式传入本地模型名，该脚本自带的 `--model` 默认值会覆盖环境变量。

```bash
bash scripts/with_local_responses.sh "$SIM_PY" src/intent_override_demo.py
bash scripts/with_local_responses.sh "$SIM_PY" src/eval_libero.py \
  --model "$(basename "$(realpath "$MODEL_DIR")")" \
  --mode single --suite libero_object --tasks 0 --trials 1 --loop-mode async_3clock \
  --output-dir "outputs/local-$(date +%s)"
```

若已有兼容服务，可以跳过启动脚本，直接给原客户端设置上述四个环境变量。URL 应包含完整路径 `/v1/responses`。仅提供 `/v1/chat/completions` 的服务缺少这里使用的 Responses 事件格式。

## 3. 先单独检查一次请求

如有一帧 RGB 图像，可以直接让原客户端发送一次请求。下面的例子没有提供 3D 场景，机器人位姿是用于检查传输的示例值。不要把输出当成已验证的动作。

```bash
bash scripts/with_local_responses.sh "$SIM_PY" - frame.png <<'PY'
import sys
from PIL import Image
from vlm_client import AstraVLMClient

with AstraVLMClient() as client:
    handle = client.plan_stream(
        task_instruction="pick up the black bowl and place it on the plate",
        robot_tcp=[0.40, 0.0, 0.25, 3.1416, 0.0, 0.0],
        gripper_width_m=0.0795,
        images={"third_person": Image.open(sys.argv[1]).convert("RGB")},
    )
    while (event := handle.pop_phase(timeout=60)) is not None:
        print(event.index, event.phase, flush=True)
    plan = handle.final_plan.result(timeout=60)
    print(plan.raw_model, plan.tool, plan.parse_ok, plan.first_phase_ms, plan.latency_ms)
    print(plan.args)
PY
```

## 4. 验收范围

[服务端](../scripts/serve_local_responses.py) 只实现原客户端使用的 Responses API 子集。

- 保留开发者指令的原文，按模型聊天模板映射为 system，按原顺序传入文本、内嵌 JPEG 或 PNG 和函数定义。服务不访问外部图片 URL。
- 单请求单工具，支持普通 JSON 响应和 SSE。工具名来自模型，参数增量直接取自模型解码。服务不生成抓取坐标、不代选物体、不补动作。格式不合规时保留失败结果。
- `stream_phases()` 和 `plan_stream()` 都走上游同一条流式通道。客户端 `abort()` 断开时，服务在解码回调检测连接并退出本次生成。模型串行处理请求，正在执行的 GPU 运算不能保证立刻结束。
- 本地模型沿用自身的推理配置，遵守输出令牌上限。云端的推理强度和跨请求前缀缓存没有实现。上游实时测试第一轮要求至少 6 段动作，第二轮还要求至少 12 段及真实缓存命中。传输正常不代表能通过这些断言，也无法据此报告 LIBERO 成功率。
- 离线接口测试使用受控输出，检查首段提前到达、中断后重新请求、三类工具、截断和非法输入。它不需要模型权重。

```bash
"$SIM_PY" -m pytest -q tests/test_local_responses.py tests/test_vlm_client.py -k 'not live'
git diff 86b6f09 -- src/
```
