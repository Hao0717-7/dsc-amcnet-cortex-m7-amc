# STM32H723ZG 部署工程说明（可复现 / 可重建）

部署工程未纳入版本库，位于工作区根目录 `DSC_AMCNet_Deployment`（CubeMX 生成 + 手工补丁）。本文记录它由什么组成、打了哪些补丁、如何重建。

## 1. 工程结构

```
DSC_AMCNet_Deployment\
├── DSC_AMCNet_Deployment.ioc        # CubeMX 配置（USART3 PD8/PD9、MDK-ARM）
├── Src\
│   ├── main.c                       # ★ 手工补丁：550 MHz 时钟、BEACON、uart_printf、回放握手
│   ├── inference_main.c             # ★ 自研引擎的 benchmark / 分类主流程
│   ├── dsc_infer.c                  # ★ 自研 SMLAD INT8 引擎
│   ├── dwt_measure.c                # DWT 计时
│   └── retarget_keil.c              # $Sub$$_sys_open + fputc 重定向
├── Inc\
│   ├── dsc_infer.h / dsc_model_data.h   # 引擎接口 + 量化参数（权重在 .c 里）
│   ├── uart_printf.h / dwt_measure.h / inference_main.h
├── Middlewares\ST\AI\
│   ├── Inc\                         # X-CUBE-AI 运行时头文件（从 pack 拷贝）
│   ├── Lib\NetworkRuntime1020_CM7_Keil.lib
│   └── App\                         # network.c / network_data*.c（仅作对照，正式路径用自研引擎）
└── MDK-ARM\
    ├── DSC_AMCNet_Deployment.uvprojx  # ★ pCCUsed 必须为 6070000::V6.7::ARMCLANG
    └── startup_stm32h723xx.s          # ★ Stack_Size / Heap_Size = 0x2000
```

### 1.1 仓库内收口的真实源码（2026-10-30）

板端 0.895/0.904 ms 的固件（C1 内核优化后）与本文描述的部署工程同源；为可复现，已把当时实际编译的关键文件原样收回
`stm32_deployment/custom_engine/`：

| 文件 | 来源 | 说明 |
|---|---|---|
| `dwt_measure.c` / `dwt_measure.h` | `DSC_AMCNet_Deployment` | 唯一能产生 0.895/0.904（及 C1 前 0.951/0.960）的计时实现：`uint32_t *_us_x100` 接口 + `SystemCoreClock` 按 550 MHz 换算。仓库 `stm32_deployment/firmware/dwt_measure.*` 是 X-CUBE-AI 时代旧版（`float*` + `HAL_RCC_GetHCLKFreq()` = HCLK 275 MHz），会把时间算成 2 倍，**两者不要混用** |
| `DSC_AMCNet_Deployment.uvprojx` | 同上 | Keil AC6 6.7 工程：`pCCUsed 6070000::V6.7::ARMCLANG`、Stack/Heap 各 0x2000，链接 `NetworkRuntime1020_CM7_Keil.lib`（X-CUBE-AI 10.2.0） |
| `DSC_AMCNet_Deployment.sct` | 同上 | 分散加载文件（默认分配，无特殊段） |
| `app_main.c` / `app_inference_main.c` | 与部署工程 `Src/main.c`、`Src/inference_main.c` 逐字一致 | uvprojx 按 `../Src`、`../Inc`、`../Drivers`、`../Middlewares/ST/AI` 相对路径引用，从仓库重建时需把这些文件放回部署工程对应位置 |

550 MHz 配置保存在 `stm32_deployment/custom_engine/DSC_AMCNet_Deployment.ioc`。若本地部署工程仍使用旧的 192 MHz 配置，先对比两份 `.ioc`，将快照里的 RCC 参数同步到本地工程，保留本地的其他配置。运行 `python stm32_deployment/tools/check_clock_config.py --deployment` 检查实际工程的 `.ioc` 和 `Src/main.c`。一键验收也会在编译和烧录前执行这项检查。重新 Generate 后，按 §2 恢复 `main.c` 中的 VOS0、Flash 等补丁，再检查一次。

**CubeMX 重新生成后必查清单**（也可直接跑 `python stm32_deployment/tools/check_clock_config.py`，失败会指回本节）：

1. `.ioc` 侧：PLL1 源 = HSI、`DIVM1=8`、`DIVN1=68`、`DIVP1=1` → SYSCLK 550 MHz；HPRE `/2` → HCLK 275 MHz；APB1-4 `/2` → 137.5 MHz。
2. `main.c` 侧：`HAL_PWREx_ConfigSupply(PWR_LDO_SUPPLY)`、`__HAL_PWR_VOLTAGESCALING_CONFIG(PWR_REGULATOR_VOLTAGE_SCALE0)`、等待 `PWR_FLAG_VOSRDY`、`FLASH_LATENCY_4`、`MX_USART3_UART_Init()` 仍在。
3. 计时文件：必须是 `custom_engine/dwt_measure.h` 的 `uint32_t *_us_x100` 接口（`firmware/dwt_measure.h` 是旧 `float*` 版，会把时间算成 2 倍）。
4. `uvprojx`：`<pCCUsed>6070000::V6.7::ARMCLANG</pCCUsed>`、`<uAC6>1</uAC6>`、Stack/Heap 各 `0x2000`。
5. 串口：NUCLEO-H723ZG 用 `USART3 PD8/PD9`（ST-LINK VCP → COM3）；`USART1 PA9/PA10` 是另一块自制核心板 LXB723ZG-P1 的调试排针。
6. 烧录镜像路径：`DSC_AMCNet_Deployment/MDK-ARM/DSC_AMCNet_Deployment/DSC_AMCNet_Deployment.hex`（项目根那份 `firmware_DSC_AMCNet_INT8.hex` 是旧构建，不要用）。

## 2. CubeMX 重新生成会丢什么

`Project → Generate Code` 会**覆盖** `Src/main.c`，以下补丁必须重新打：

| 位置 | 补丁 |
|---|---|
| `SystemClock_Config()` | HSI 64 → PLL1 M=8 / N=68 + FRACN 6144/8192 → 550 MHz，VOS0，HPRE/2，APB /2，FLASH_LATENCY_4；`CPU_FREQ_BOOST` 已使能 |
| `main()` | `SystemCoreClockUpdate()`、`SCB_EnableICache()`、`SCB_EnableDCache()`、`MX_USART3_UART_Init()` 后调 `inference_main()` |
| `main()` 顶部 | `uart_printf()` 实现（stdio-free 格式化）、`BEACON()` 闪灯、回放握手（可选） |
| `uvprojx` | `<pCCUsed>6070000::V6.7::ARMCLANG</pCCUsed>` + `<uAC6>1</uAC6>` 放在 `<Target>` 层 |
| `startup_stm32h723xx.s` | `Stack_Size 0x2000`、`Heap_Size 0x2000` |

**建议**：改 `.ioc` 后不要直接 Generate，先备份 `Src/main.c`、`Src/inference_main.c`、`Src/dsc_infer.c`，生成后恢复。

## 3. 模型代码（仅作对照）

`Middlewares/ST/AI/App/` 里的 `network.c` 等由 `stedgeai generate` 生成（float32 I/O，`--optimization time`），用于和自研引擎对比。正式推理路径不再调用它。

生成命令：

```
stedgeai generate --target stm32h7 --name network ^
  --model D:\dsc-amcnet-cortex-m7-amc\quantization\outputs\dscamcnet_int8.onnx ^
  --input-data-type float32 --output-data-type float32 ^
  --compression none --optimization time --output <dir>
```

## 4. 构建与烧录

### 550 MHz 隔离重建验证

- 从 CubeMX 6.18.1 的安装目录运行 `STM32CubeMX.exe -q <脚本路径>`。脚本依次执行 `config load <隔离目录中的 .ioc>`、`project generate <隔离目录>` 和 `exit`。生成日志返回 `OK`，STM32Cube H7 软件包为 V1.13.0。
- 保留新生成的 HAL/CMSIS 驱动，将 `custom_engine/` 的应用源码、头文件、启动文件、散装载文件和 Keil 工程按 §1 放回对应位置，并补齐本地已有的 `Middlewares/ST/AI/`。对隔离工程运行时钟检查后，用 Keil AC6 6.7 执行全量重编译（`UV4.exe -r`）。
- 全量重编译结果为 **0 错误、481 条警告**，Code 60,844 B、RO 16,236 B、RW 8,452 B、ZI 39,972 B。生成 HEX 的 SHA-256 为 `4a030dd2b187329db6b5c35fcfbf19ec1083dd35d537399076f16bca8b9346de`，与此前部署工程的 HEX 一致。
- 移除外接调试下载器后，通过 Nucleo 板载 ST-LINK 烧录上述构建，Keil 报告 `Verify OK`。启动日志确认 550 MHz，DWT 各跑 1,000 次得到全零 0.895 ms、真实窗 0.904 ms。Golden 22/22 通过，300 窗回放 argmax 300/300 一致，UART 流式 20/20 窗，计算均值 916.6 µs、往返 7.4 ms。

### Keil 命令

```powershell
$uv = "D:\APP\Keil5\UV4\UV4.exe"
$proj = "DSC_AMCNet_Deployment/MDK-ARM/DSC_AMCNet_Deployment.uvprojx"

& $uv -b $proj -j0 -o build.log     # 编译（exit 1 仅代表有 warning）
& $uv -f $proj -o flash.log         # 烧录（ST-Link，Verify OK）
```

串口 `COM3`，115200 8N1。

## 4.1 一键验收 + 离线 CI（2026-10-31）

### 本机一键验收（需要板子 + Keil + 部署工程）

```powershell
powershell -ExecutionPolicy Bypass -File stm32_deployment\tools\verify_all.ps1            # 全流程，约 6-10 分钟
powershell ... verify_all.ps1 -LimitHost 4000 -SkipReport                                   # 快速冒烟
powershell ... verify_all.ps1 -SkipHost -Port COM5                                          # 只跑硬件侧
```

阶段 0–8（preflight + 8 个验收阶段），任一失败则退出码非 0：

| # | 阶段 | 做什么 | 失败判据 |
|---|---|---|---|
| 0 | preflight | 检查 UV4 / uvprojx / venv 解释器 / git commit | 缺文件 |
| 1 | host parity | 主机侧引擎 44k 窗与 QDQ ONNX 逐位对比（可 `-LimitHost`） | bit-exact < 95% 或 argmax < 99% |
| 2 | build | `UV4 -b` 增量编译，读 `Code=` / `Error(s)` | 有 Error |
| 3 | flash+boot | `UV4 -f` 烧录 + 串口抓 banner/`[DWT]`，`Verify OK` | 没有 `[DWT]`/`[AI] weights=`/Verify OK |
| 4 | golden | `golden_test.py` 22 条向量（±1 LSB + argmax） | 非 22/22 |
| 5 | replay | `p0_replay.py --n 300` | n_ok≠300 或 argmax≠300 |
| 6 | stream | `live_stream.py --n 20`（921600 流式） | 20 个窗未全部返回 |
| 7 | latency | 复位后 `measure_latency.py` 抓 `[DWT]` → `docs/evidence/latency_dscamcnet_int8.csv` | CSV 少于 2 行 |
| 8 | report | `gen_report.py` 重生成 `docs/REPORT.html` + figs | 脚本失败 |

产物：8 份日志在 `stm32_deployment/results/evidence/`，机器可读汇总在
`stm32_deployment/results/verify_last.json`（schema `dsc-amcnet-verify-v1`）。

> 解释器说明：脚本统一用 `D:\APP\Pytorch\Scripts\python.exe`（含 numpy / onnx / onnxruntime /
> pyserial / matplotlib / ziglang），不再依赖 PATH 里的 `python`——后者在不同终端会解析到不同
> 解释器，曾导致 `ModuleNotFoundError: serial`。

### 离线 CI（无板子，GitHub Actions）

`.github/workflows/ci.yml` 在每次 push / PR 跑四项（ubuntu，约 2 分钟）：

1. `check_clock_config.py`：校验 `.ioc` 的 550 MHz 分频 + `main.c` 里 CubeMX 不保存的补丁；
2. `compare_engine.py --golden stm32_deployment/results/golden_vectors.json`：用 zig 现场编译主机侧引擎，
   对提交进仓库的 22 条 golden 向量做 ±1 LSB + argmax 比对（**不需要 225 MB 数据集**）；
3. `compileall`：全部 Python 脚本语法检查；
4. `check_docs_consistency.py`：文档口径 ↔ `measured_latest.json` 一致性巡检
   （必含当前数字、禁止陈旧数字、JSON 内部三段自洽）。

带板子的完整流程走 `hardware` job（`workflow_dispatch` + 仓库变量 `HW_CI=true` + self-hosted Windows runner）。

## 5. 验收清单

1. 串口出现 `[UART] formatter test: int=-42 ...`
2. `[AI] weights=5804 B (flash) | activations=4488 B | io=1024+44 B`
3. `[DWT] N=1000 mean=0.895 ms`（全零）与 `[RESULT-SAMPLE] Mean : 0.904 ms`
5. 回放模式：上电 1.5 s 内发 `R`，出现 `[REPLAY] ready`
