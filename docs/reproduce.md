# 从干净检出复现

## 环境和结果核验

按照 [README](../README.md) 的快速复核步骤安装。原环境为 Linux x86_64、Python 3.10.12、pip 24.3.1、PyTorch 2.5.1、NumPy 1.26.4、SciPy 1.13.1、Matplotlib 3.8.4，CPU 单线程。锁定清单包含 PyTorch 的 CUDA 运行库依赖，安装需要数 GB 磁盘，训练无需显卡。完整绘图另需 Droid Sans Fallback、DejaVu Sans 与 Poppler 的 pdfinfo、pdffonts、pdftotext。LaTeX 表可配合 ctex、booktabs、xcolor 和 adjustbox 使用。

有离线安装包时，先核对 `docs/wheels.sha256`。在未创建 .venv 的新检出中可用以下方法代替在线安装。BOOT 指向独立的 pip 24.3.1 引导环境，WHEELS 指向依赖包目录。两者仅供安装使用。

```bash
source env.sh
(cd "$WHEELS" && sha256sum -c "$ROOT/docs/wheels.sha256")
python3.10 -m venv --without-pip .venv
"$BOOT" -m pip --python .venv/bin/python install --no-index --find-links "$WHEELS" -r requirements.lock
"$BOOT" -m pip --python .venv/bin/python check
hash -r
python -m unittest -v
python -m study.check_release
```

快速复核不读取 runs 下的文件。results/records 中 56 份 JSON 包含离线评价，decisions.jsonl 每行对应一个双分支轮次，保留父模型指纹、物理验证值、策略更新前后状态和分支选择，省略逐步训练损失。policy.csv 的 p0、p1、p2 依次对应 α 为 0.2、0.5、0.8 的抽样概率。branches.csv 和 trajectory.csv 分别给出候选与保留模型的离线误差。swap_actions.csv 保存 96 次独立候选训练的指标，swap_expectation.csv 保存控制器交换的期望值。完整校验从 results 目录运行 `sha256sum -c SHA256SUMS`。

## 小规模运行、续训与重放

以下命令从仓库根目录执行。每个新终端先执行 `source env.sh`。为避免检查点冲突，示例输出名只在新目录使用一次。

```bash
python -m study.run smoke 2026 F --out demo --stop 1
python -m study.run smoke 2026 F --out demo --resume
python -m study.run smoke 2026 F --out demo --replay 2
```

重放读取前一轮的模型、Adam 和策略状态，对比本轮日志与候选参数指纹。日志比较排除计时及内存。使用一致的硬件与依赖，浮点计算和概率阈值可能受平台影响。只加载自己生成的检查点。

## 定位历史案例

先查 [首次分叉](../results/first_divergence.csv)，按 seed、group、k 关联 [策略](../results/policy.csv)、[分支](../results/branches.csv)和 [保留轨迹](../results/trajectory.csv)。

- 成功案例为种子 2032 第 9 轮。F 提议 0.2 并被接受，误差从 0.305735 降至 0.116718。G 提议 0.5 后回退。
- 失败案例为种子 2031 第 7 轮。F 的 0.2 获得正奖励 0.039662，误差从 0.249966 增至 0.250603。G 回退。该例说明物理验证的改善仍可能与真实误差矛盾。

若要重新生成这两轮模型，必须从头生成对应前缀。以下为独立的单组训练、重放与续训示例，会产生实际训练开销。

```bash
for g in F G; do
  python -m study.run formal 2032 "$g" --out example --stop 9
  python -m study.run formal 2032 "$g" --out example --replay 9
  python -m study.run formal 2031 "$g" --out example --stop 7
  python -m study.run formal 2031 "$g" --out example --replay 7
done
python -m study.run formal 2032 F --out example --resume
```

## 从头复现完整流程

这些步骤会重新训练，快速核验无需执行。先在干净检出中生成预实验、离线诊断和开发检查点。完整图表与 study.verify 会读取这些文件。

```bash
bash scripts/pilot.sh
for p in float64 float32; do
  bash scripts/evaluate.sh "runs/pilot-$p"
done
bash scripts/recover.sh
python -m study.feedback
for s in 2026 2027 2028; do
  for g in F G; do
    python -m study.run develop "$s" "$g" --resume
  done
done
```

随后执行正式七组、交换和分析。使用 WORKERS 控制并发。批处理自动跳过完成的轮次，重启时复用同一输出名。不要同时向同一个实验写入。

```bash
sha256sum -c docs/protocol.sha256
WORKERS=2 bash scripts/batch.sh formal ABCDEFG
SWAP_WORKERS=1 bash scripts/swap.sh
bash scripts/finish.sh
```

正式七组已含消融。仅单独运行消融时使用 `WORKERS=2 bash scripts/batch.sh independent-ablation DEFG`。默认离线分析读取 runs/study/formal，单独消融输出不会替换该目录。

若只重建正式实验与交换，可跳过预实验和开发步骤，把最后的 finish.sh 换成以下命令。完整制表和验收另需预实验与开发数据。

```bash
python -m study.offline
python -m study.exchange
python -m study.stats
python -m study.figures
python -m study.cases
mkdir -p runs/study/analysis/tables
python -m study.contrast
```

完整流程在 study.stats 之后还执行 study.tables 和 study.pilot_fig，最后执行 study.verify。分析结果位于 runs/study/analysis。与 results 对照时，按种子比较误差、实际动作及接受情况，耗时和内存随主机负载变化。

## 发布历史

为移除旧版 README 中的服务器账户路径，发布副本对六次原始提交中的五次重建了历史。首次提交保持不变，后续各提交的文件差异仅为 README 路径脱敏。原始实验所在仓库未改写。发布版标签 v1-pilot 和 formal-frozen 分别标记预实验和正式冻结版本。可以在当前版本运行以下命令，确认冻结清单覆盖的内容保持一致。

```bash
sha256sum -c docs/protocol.sha256
git diff --exit-code formal-frozen HEAD -- $(awk '{print $2}' docs/protocol.sha256) docs/protocol.sha256
```
