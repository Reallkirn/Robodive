# 在 LIBERO 中使用本地 Qwen3-VL 并测试中途改令

这份实验先让 Panda 机械臂去抓番茄酱，在接近物体的第 4 个控制步改成抓字母汤。两种策略共用同一个模型、同一套几何规划和同一批初始布局。主要观察新计划接手之前夹爪会多走多远。

## 这次更新改了哪里

| 模块 | 作用 |
| --- | --- |
| [LIBERO 环境](../src/libero_env.py) 和 [控制器](../src/fast_controller.py) | 获取 Panda 的实际夹爪前缀，兼容 robosuite 1.5 的按臂控制器和旧接口 |
| [本地推理服务](../src/local_qwen/worker.py) 和 [规划接口](../src/local_qwen/bridge.py) | 在本机 Unix socket 上传递图像与增量文本，实现 Robodive 的 `plan_stream` |
| [场景几何](../src/local_qwen/scene.py) | 把深度投影到机器人坐标系，生成候选物体、尺寸和裁图 |
| [三时钟控制循环](../src/harness_loop.py) | 新增默认关闭的 `HarnessConfig.slow_on_approach_override` 和减速事件 |
| [评估](../src/local_qwen/evaluate.py) 和 [统计](../src/local_qwen/summarize.py) | 注入可重复的指令变更，保留等待录像，记录切换耗时和末端偏移 |

原有的云端评估入口继续保留。下文的对照只使用本地实验入口。

## 复现

在 Linux 仓库根目录运行。准备好 LIBERO 资产、已有的仿真环境、带 libx264 的 ffmpeg 及本地 Qwen3-VL-4B-Instruct 权重。脚本不会下载模型，也无需 API Key。指向虚拟环境的 Python 时要保留虚拟环境路径。

| 进程 | 本次使用的环境 |
| --- | --- |
| 仿真 | LIBERO-Object、MuJoCo 3.3.0、robosuite 1.5.2、NumPy 1.26.4、OpenCV 4.11、SciPy、Pillow、requests |
| 推理 | 单张 A800、PyTorch 2.6.0 CUDA 12.4、Transformers 4.57.6、Accelerate 1.14.0、Pillow、BF16 |

以下路径为示例。使用分配给自己的 GPU，按本机配置选择相应的 EGL 设备。如果两个进程使用同一个环境，可以把两个 Python 路径设成同一个文件。

```bash
export SIM_PY=/path/to/libero-env/bin/python
export VLM_PY=/path/to/qwen-env/bin/python
export QWEN_DIR=/path/to/Qwen3-VL-4B-Instruct
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
bash scripts/run_local_qwen.sh --task 0 --states 0 --modes pair
```

对照改令时，在 `approach` 阶段首次满足 `step >= 4` 时由回调发出新指令。最终任务来自 LIBERO，因此可以直接用 `env.check_success()` 判定是否把新目标放入篮子。

```bash
old='pick up the tomato sauce and place it in the basket'
bash scripts/run_local_qwen.sh --task 0 --states 0 1 2 --start-with "$old" --on-change stock
bash scripts/run_local_qwen.sh --task 0 --states 0 1 2 --start-with "$old" --on-change slow
```

单独测试解码打断。这个实验让第一轮模型直接生成轨迹，从而在它还在输出后续动作时触发改令。第一段坐标可能出错，只用于仿真诊断。

```bash
bash scripts/run_local_qwen.sh --start-with "$old" --start-direct --on-change slow
```

只跑 CPU 单元测试时，无需仿真器、权重或 GPU。安装 NumPy、OpenCV、requests 等基础依赖后执行 `python tests/test_local_qwen.py -v`。

## 动作规划怎么工作

1. 取一帧桌面 RGB-D，利用标定内外参还原三维点。将桌面上方的点投影到水平网格，找连通区域，估计每个物体的顶部中心、高度和占地尺寸。规划器只读相机和机器人状态，`allow_sim_oracle=False`。
2. 默认 `pair` 会请求模型两次。第一次只看物品名称，推测包装属于罐头、高瓶或纸盒、扁包装中的哪类。程序用高度与占地长边的比例筛选，分界值为 0.5 和 1.9。宽容器作为篮子，要求场景中只有一个。
3. 第二次让模型查看放大的 RGB 裁图。双候选时回答 `left` 或 `right`，单候选时必须回答 `yes`。这里的左右表示裁图顺序。候选数量不满足要求、无法识别答复或编号无效时，本轮不发出轨迹。
4. `compile_pick` 从选中物体和篮子的坐标构造八段 `execute_trajectory`。夹爪的 1 表示张开，0 表示闭合。模型输出经过解析后，Robodive 继续负责预检、轨迹插值和逐步控制。

| 顺序 | 动作 | 夹爪 |
| --- | --- | --- |
| 1–2 | 到物体上方，垂直下降 | 张开 |
| 3–5 | 抓取、抬升、平移到篮子上方 | 闭合 |
| 6–8 | 降到释放高度、松爪、向上撤离 | 先闭合，释放后保持张开 |

例如物体高度 8 cm，场景最高物体与篮子均为 15 cm。抓取高度按物体高度的 55% 取 4.4 cm，最低为 1.9 cm。搬运高度为 15 + 4.4 + 4.6 = 24 cm，释放高度为 15 + 4.4 + 2.9 = 22.3 cm。以上高度以桌面为零点。这组经验参数适用于当前桌面仿真。

另有三种对照模式。`rgb` 从全景和编号裁图中选两个编号，`select` 额外向模型提供测量尺寸。二者沿用同一套几何动作。`direct` 直接生成坐标和夹爪指令，允许解析出第一段时就交给控制器预检。前三种选物模式都必须等待目标选择结束。

## 取消推理之后，机械臂做什么

`poll_override` 接受改令，`redirect` 处理旧推理和旧动作队列，再向规划器提交新指令。若旧请求仍在生成，`StreamingPlanHandle.abort()` 会关闭本次连接，服务端在后续写入时发现断开。取消函数耗时只代表调用返回，GPU 何时结束计算没有单独计时。

- **stock** 保留正在执行的接近段，丢弃尚未执行的旧后续动作。新段通过预检后，轨迹生成器接入新目标。如果接近段先完成，就会等待。已经进入接触保护的动作由上游控制器处理。
- **slow** 复用上述流程。仅当当前段为 `approach`、没有接触锁、夹爪命令至少为 0.9、实测开度至少 6 cm 且没有持物记录时，把临时目标改成当前实测末端位姿，使用 `precise` 速度，解除旧物体跟踪绑定。保留段编号和轨迹生成器状态，让夹爪逐渐减速。收到新轨迹后继续运动。等待较长时会有停顿。

这项改动只针对空夹爪接近阶段。夹持搬运、抓取和释放阶段的控制行为仍由原逻辑决定。此处由程序回调模拟人改口，没有接入语音或连续视频模型。

## 复测记录

单张 A800，LIBERO-Object 任务 0，初始状态 0、1、2，每个设置各跑一次。两组逐一核对首帧一致。以下是本次移植后的实测中位数，样本量不足以外推到其它任务或真机。

| 模式 | 最终任务通过 | 改令到新计划首条命令 | 等待期最大偏移 |
| --- | --- | --- | --- |
| stock | 3/3 | 285 ms | 23.83 cm |
| slow | 3/3 | 310 ms | 3.19 cm |

这六次在改令时已经完成旧推理，旧动作仍在执行。另一次 `--start-direct --on-change slow` 在模型仍生成时打断，`calls[0].aborted` 为真，约 301 ms 后新命令接手，最大偏移 2.53 cm，最终通过。这个单次案例用于验证取消路径。

## 如何读结果

默认输出在 `outputs/local_qwen/run-*/`。汇总全部运行可用 `"$SIM_PY" src/local_qwen/summarize.py outputs/local_qwen`。

- `summary.csv` 中的 `passed` 来自 LIBERO 终局判定。对照实验还要检查 `overrides=1` 和 `slowed`，确认真的发生过改令、减速。检查 `old_decoding`、`result.json` 中的 `calls[].aborted` 可以区分动作切换和推理取消。
- `next_cmd_ms` 从回调触发计到新计划的首条控制命令。实际速度方向的变化可能更晚。`peak_cm` 是这段期间实测末端离改令位置的最大三维直线距离，`net_cm` 是最后一条旧控制步的偏移。仿真步进和墙钟没有锁定，等待时仿真可能暂停推进。
- `wall.mp4` 按 25 fps 保留规划、等待与控制耗时。模型加载、预热、环境重置和编码在计时之外。`result.json` 中保留模型答复、分段动作、改令事件及逐步轨迹。
- 本例依赖分离良好的桌面物体、一个篮子、一个或两个符合包装类型的候选和固定英文任务句式。没有运行持续 ROI 跟踪和巡航预取。模型可能猜错包装，也可能受左右顺序影响。
