# 本地漫画出图 + 本地校对工作流（省云端 TOKEN）

把已经跑通的《三界之门》流程整理成可重复使用的一套脚本：

1. 用 **WAI-Illustrious-SDXL v17** 纯文生图出格子和设定图，两张 RTX 3080 各跑一个 ComfyUI，并行出图。
2. 出图全部结束后，用本机 **Ollama 视觉模型 qwen3.6:35b** 按每张图的结构检查项做**初筛**。
3. 生成文字版报告和「待重画 / 人工复核」清单。云端助手只读报告，不用逐张看图。
4. 可选：对本地判「不通过」的图，用同一套纯文生图换种子重画，再校对。轮数有上限，默认不自动重画。

全部脚本只用 Python 标准库。

## 为什么省 TOKEN

- 以前每张候选图都要交给云端助手看图判断，图片会占大量视觉 TOKEN，候选越多越贵。
- 现在看图这一步在本机完成：每张图由 qwen3.6:35b 读，输出一段 JSON（结论、看到了什么、理由）。
- 云端助手只需要读 \`qc_*.md\` / \`roundN_todo.md\` 这类文字表格，就能知道哪些图要重画、哪些要人工看。
- 需要云端或人工看图的，只剩「存疑」「无法判断」和抽查「初筛通过」的图，数量少很多。

> **本地校对只是初筛，不能当最终验收。** 2026-12-23 用 9 张图试用，本地结论和人工一致 7 张。两次漏判：
> - 第一版 P06_03：车灯与前叉脱开、像漂浮的独立物件，本地判了「通过」。
> - 第一版 15 内饰：驾驶椅能否旋转看不清，人工判「存疑」，本地判了「通过」，还写了图里并不存在的旋转结构。
>
> 所以报告里本地「通过」一律写成 **「初筛通过」**，意思是「暂时没发现问题，仍需人工或用户确认」。
> 「不通过」进待重画清单，「存疑」和「无法判断」（JSON 解析失败、缺图、请求出错）进人工复核清单。

## 出图基准（锁定）

| 项目 | 值 |
|---|---|
| 模型 | \`waiIllustriousSDXL_v170.safetensors\` |
| 方式 | 纯文生图，\`EmptyLatentImage\`，batch 1 |
| denoise | 1.0 |
| steps / CFG | 28 / 6 |
| sampler / scheduler | \`euler_ancestral\` / \`normal\` |
| CLIP skip | -2（\`CLIPSetLastLayer\`） |
| 风格前缀 | \`masterpiece, best quality, very aesthetic, monochrome, greyscale, manga, seinen, comic, ink, screentone, halftone, hatching, high contrast, traditional media, paper texture, \` |
| 负面提示词 | 沿用《三界之门》\`wai_jobs.json\` 的 \`neg\` 和 \`neg_sheet\`，包含禁止文字和对话气泡 |
| 输出 | 原生 WAI 输出，不加 handink 后处理 |

- 这些值写在 \`config/wai_v17_baseline.json\`，采样参数在脚本里锁定。jobs 里如果出现 \`denoise\`、\`image\`、\`init_image\`、\`steps\` 等字段，脚本直接报错。
- 不用更早的原图做图生图，也不为贴住旧原图降低 denoise。重画也是同一套纯文生图，只换提示词或种子。
- 对白后期排版，不烤进生成图。
- 已核对：用 \`_wai_v17_redraw/wai_jobs.json\` 的 98 个任务生成的 ComfyUI 工作流，与原 \`run_wai.py\` 完全一致。
- 注意：\`_wai_v17_baseline_v2/jobs_r3.json\` 自带的负面提示词比基准多了禁止巨球、隧道等词。jobs 文件里写了 \`neg\` 就用文件里的；想用基准负面词，就把 jobs 里的 \`neg\` / \`neg_sheet\` 删掉。

## 硬件和双卡顺序

- Charls_AIPC：Ryzen 7 5700X，64GB 内存，两张 RTX 3080（各 20GB）。两张卡的显存不会合并。
- 出图：两个独立 ComfyUI。启动脚本把 **8188 绑到 CUDA 设备 0**，**8189 绑到 CUDA 设备 1**。一张卡算一张图，任务队列分给两个端口。
- 桌面占用哪一张卡，以当时的 \`nvidia-smi\` 为准，不要写死。2026-12-23 上午这次运行里，显示器在 GPU 1。
- 校对：qwen3.6:35b 约 22GB，Ollama 会把它拆到两张卡上。更早一次试用、ComfyUI 未叠显存时，峰值 GPU0 约 12.0GB、GPU1 约 13.2GB，\`ollama ps\` 显示 100% GPU。
- **出图和校对不要同时占显存。** 2026-12-23 上午实测：出图结束后 ComfyUI 仍占着 WAI，大约 6.9GB 和 8.6GB；接着校对时峰值到 GPU0 18963 MiB、GPU1 19890 MiB，接近 20GB 上限。
- 校对加载 qwen 之前，脚本会对仍在运行的 ComfyUI 发 \`POST /free\`（\`unload_models\` 和 \`free_memory\`），只卸载模型，不结束 ComfyUI 进程。然后再校对，结束后 \`ollama stop qwen3.6:35b\`（只卸载，不删除模型）。

## 安装前提

- 在 Charls_AIPC 上运行。ComfyUI 在 \`C:\Users\16627\Desktop\ComfyUI\`，模型 \`waiIllustriousSDXL_v170.safetensors\` 放在 ComfyUI 的 checkpoints 目录。
- Python：\`C:\Users\16627\miniconda3\envs\comfyui\python.exe\`（或 \`C:\Users\16627\miniconda3\python.exe\`）。
- Ollama：\`C:\Users\16627\AppData\Local\Programs\Ollama\ollama.exe\`，已拉取 \`qwen3.6:35b\`（\`ollama list\` 可查）。
- 把本仓库放到例如 \`C:\Users\16627\Desktop\comic\manga-ai-project\manga-local-workflow\`。

### 启动两个 ComfyUI

\`scripts/start_comfy8188.py\` 和 \`scripts/start_comfy8189.py\` 来自已有项目工具，已经在用的端口不会重复启动，也不会关掉另一个端口。

~~~powershell
C:\Users\16627\miniconda3\envs\comfyui\python.exe scripts\start_comfy8188.py
C:\Users\16627\miniconda3\envs\comfyui\python.exe scripts\start_comfy8189.py
~~~

等价的手动启动（各开一个窗口）：

~~~bat
cd /d C:\Users\16627\Desktop\ComfyUI
set CUDA_VISIBLE_DEVICES=0
C:\Users\16627\miniconda3\envs\comfyui\python.exe -u main.py --port 8188 --listen 127.0.0.1

cd /d C:\Users\16627\Desktop\ComfyUI
set CUDA_VISIBLE_DEVICES=1
C:\Users\16627\miniconda3\envs\comfyui\python.exe -u main.py --port 8189 --listen 127.0.0.1
~~~

检查服务（只读，不启动也不停止任何进程）。端口或校对模型不可用时退出码非 0：

~~~powershell
C:\Users\16627\miniconda3\envs\comfyui\python.exe scripts\check_services.py
~~~

## 目录

~~~
manga-local-workflow/
  README.md
  .gitignore
  config/wai_v17_baseline.json          出图基准、端口、Ollama 地址和校对模型
  scripts/generate_wai.py               通用出图：读 jobs JSON，双端口并行，已存在的输出默认跳过
  scripts/local_qc.py                   通用本地校对：读 checks JSON，写 json / csv / markdown 报告
  scripts/run_pipeline.py               总控：检查服务 -> 出图 -> 校对 -> 清单 ->（可选）换种子重画
  scripts/check_services.py             只读检查 8188 / 8189 / Ollama
  scripts/start_comfy8188.py            启动 GPU0 上的 ComfyUI 8188
  scripts/start_comfy8189.py            启动 GPU1 上的 ComfyUI 8189
  examples/jobs_sample.json             《三界之门》6 个任务的小样例
  examples/checks_sample.json           对应的结构检查项
  examples/checks_qc_trial_regression.json  2026-12-23 试用 9 张的检查项和人工结论（图片不随仓库分发）
  tests/test_workflow.py                不依赖 GPU 的命令行行为检查
~~~

运行输出写到 \`runs/<名字>/\`（已被 .gitignore 忽略）：

~~~
runs/sanjie_sample/
  round0/panels|designs/*.png
  round0/qc/qc_qwen3.6_35b.json|.csv|.md|.log
  round0/round0_todo.md
  round1/jobs_round1.json, checks_round1.json, images/*.png, qc/..., round1_todo.md
  pipeline_summary.json
~~~

## 命令

以下在仓库根目录、PowerShell 中执行，\`PY\` 指 \`C:\Users\16627\miniconda3\envs\comfyui\python.exe\`。

### 1. 出图

~~~powershell
& $PY scripts\generate_wai.py --jobs examples\jobs_sample.json --out runs\sanjie_sample\round0 --dry-run
& $PY scripts\generate_wai.py --jobs examples\jobs_sample.json --out runs\sanjie_sample\round0
~~~

- 图片写到 \`<out>/<dir>/<out_name 或 id.png>\`。已存在的输出默认跳过；要重出加 \`--overwrite\`。
- \`--only P06_03,P09_02\` 只出指定 id 或 out_name。总控脚本的 \`--only\` 同时过滤出图和校对。\`--ports 8188\` 只用一张卡。
- \`--dry-run\` 只打印计划、参数和提示词，不连接 ComfyUI，不写文件。

### 2. 本地校对

~~~powershell
& $PY scripts\local_qc.py --checks examples\checks_sample.json --images runs\sanjie_sample\round0 --out runs\sanjie_sample\round0\qc --dry-run
& $PY scripts\local_qc.py --checks examples\checks_sample.json --images runs\sanjie_sample\round0 --out runs\sanjie_sample\round0\qc
~~~

- 调用 \`http://127.0.0.1:11434/api/chat\`，默认 \`qwen3.6:35b\`，\`think: false\`，\`format: json\`，\`temperature: 0\`。
- 输出 \`qc_qwen3.6_35b.json\`（完整原始输出、每张耗时、峰值显存、\`ollama ps\`）、\`.csv\`、\`.md\`（表格）。
- JSON 解析失败时，报告里照原样写出原始输出，并记为「无法判断」，进人工复核。
- checks 里写了 \`human\` 时，报告会给出与人工结论的一致率。
- 校对开始前如果 ComfyUI 还在跑，先 \`POST /free\` 卸载出图模型，再加载 qwen。
- 缺图或请求出错时，报告仍记「无法判断」，进程退出码非 0。
- 不写 \`--out\` 时，报告默认写到 \`runs/qc/\`，不会写进 \`examples/qc\`。
- 校对结束后自动卸载模型。要保留模型加 \`--keep-model\`。找不到 \`ollama\` 命令时，改用 API（\`keep_alive: 0\`）卸载。
- 回归检查：把试用的 9 张图放到 \`examples/images/\`，运行 \`local_qc.py --checks examples\checks_qc_trial_regression.json --images examples\images --out runs\qc_regression\`，看一致率是否仍是 7/9。提示词里已有「不要根据常识补全图里看不到的结构；看不清就说看不清。」2026-12-23 上午用打包脚本复跑，一致率仍是 7/9，两次漏判没有消失。

### 3. 总控

~~~powershell
& $PY scripts\run_pipeline.py --jobs examples\jobs_sample.json --checks examples\checks_sample.json --out runs\sanjie_sample --dry-run
& $PY scripts\run_pipeline.py --jobs examples\jobs_sample.json --checks examples\checks_sample.json --out runs\sanjie_sample
& $PY scripts\run_pipeline.py --jobs examples\jobs_sample.json --checks examples\checks_sample.json --out runs\sanjie_sample --max-redraw-rounds 1
~~~

- \`--only\` 同时限制出图任务和对应检查项。
- 默认 \`--max-redraw-rounds 0\`：只出图、校对、出清单，不自动重画。
- \`--max-redraw-rounds N\`（最大 5）：只对本地「不通过」的图换种子重画，第 N 轮种子 = 原始种子 + 1000×N（\`--seed-offset\` 可改）。重画结果写到 \`roundN/\`，不覆盖上一轮。「存疑」「无法判断」不自动重画，留给人工。
- \`--skip-generate\` 只校对 \`<out>/round0\` 里已有的图；\`--skip-qc\` 只出图。
- checks 里的 \`job_id\` 对应 jobs 里的 \`id\`，不写时默认等于检查项的 \`id\`。对不上的检查项即使不通过，也不能自动重画。

## jobs 和 checks 格式

jobs（与《三界之门》\`wai_jobs.json\` 相同；\`style\` / \`neg\` / \`neg_sheet\` 可省略，省略时用基准）：

~~~json
{"jobs": [
  {"id": "P06_03", "dir": "panels", "w": 1216, "h": 832, "sheet": false,
   "prompt": "close-up, ...", "seed": 2202056, "out_name": "P06_03.png", "neg_extra": "可选"}
]}
~~~

checks：

~~~json
{"items": [
  {"id": "P06_03", "job_id": "P06_03", "file": "panels/P06_03.png",
   "checks": ["这是摩托车车头/车灯的画面。", "圆形车头灯固定或连接在前叉上……", "若车灯悬空、漂浮……判不通过。"],
   "human": "可选，人工结论"}
]}
~~~

\`file\` 相对 \`--images\` 指定的目录。检查项要写成能看出来的结构事实，并写明什么情况判不通过。

## 已知限制

- 本地模型会漏判，也会编造图里没有的结构。**初筛通过不等于验收通过**，最终采用仍由人工或用户决定。
- 本地模型对细小连接关系（例如车灯是否接在前叉上）和「能否旋转」这类需要推断的结构不可靠。这类检查项建议人工复核。
- 它只看结构和逻辑，不评价画风。画风是否符合 WAI v17 基准仍需人看。
- 角色一致性、前后连戏不在这套校对范围内。
- 更早试用：9 张共约 216 秒，其中第一张约 195 秒（加载模型约 120 秒）。之后每张约 2 秒。
- 2026-12-23 上午在 Charls_AIPC 上用未改动的打包脚本实测：\`local_qc.py\` 筛这 9 张，退出码 0，24.4 秒，与人工一致 7/9。漏判仍是 \`02_v1_P06_03_fail\`（人工不通过，本地通过）和 \`08_v1_15_interior_doubt\`（人工存疑，本地通过）。\`generate_wai.py\` 画出 P06_03 和 P09_03，各约 22 秒，两张卡都用上了。工作流确认为 WAI v17、\`EmptyLatentImage\`、denoise 1.0、无 \`LoadImage\`。\`run_pipeline.py\` 对这两个任务完成了出图和校对，并写出文字报告。
- 该工作流位于 https://github.com/zcycharls/COMIC。
- 无 GPU 的检查：\`python tests/test_workflow.py\`。
