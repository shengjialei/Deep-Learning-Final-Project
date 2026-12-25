# RSI-PINN | 基于历史策略收益的 Burgers 自适应采样

本仓库研究采样控制器能否从历史收益中学到可用的决策偏好。只调整残差混合比例。参考解只出现在正确性测试和离线分析中。

## 环境

服务器项目根目录为 /path/to/RSI-PINN。使用 Bash 和 Python 3.10。先在新终端执行

    cd /path/to/RSI-PINN
    source env.sh
    python -m pip check
    python -m unittest -v

env.sh 将 HOME、缓存和临时路径限定在仓库内，默认禁用 GPU，设置单线程，取消本进程代理变量。退出该终端即可结束这些设置。现有 .venv 可直接使用。使用 python -m pip 避免调用系统 pip。

requirements.txt 为四个直接依赖，requirements.lock 为本机锁定的依赖清单。本地 .cache/wheelhouse 存有 Linux x86_64、CPython 3.10 的离线包，不入 Git。核验离线包可执行

    (cd .cache/wheelhouse && sha256sum -c ../../docs/wheels.sha256)
    python -m pip install --dry-run --ignore-installed --no-index -f .cache/wheelhouse -r requirements.lock

如需在项目中另建环境，以具备 pip 24.3.1 的 Python 为引导，指定从未使用过的目标路径。下例使用现有项目的 pip 安装，重建目录不会自动激活。

    python3 -m venv --without-pip .venv-repro
    python -m pip --python .venv-repro/bin/python install --no-index -f .cache/wheelhouse -r requirements.lock
    .venv-repro/bin/python -m unittest -v

具备 ensurepip 的同平台新机器也可先建立含 pip 的 .venv 再离线安装。不要把运行结果或安装包提交到 Git。没有配置任何远程仓库。

## 复现

以下命令使用新输出位置，先运行上述环境设置。在已有结果上训练必须显式使用 --resume。不要同时写入同一个种子、同一组目录。

    python -m src.run configs/debug.json --out runs/check-debug
    bash scripts/evaluate.sh runs/check-debug
    nice -n 10 python -m src.run configs/pilot.json --out runs/repro64
    bash scripts/evaluate.sh runs/repro64
    nice -n 10 python -m src.run configs/pilot.json --precision float32 --out runs/repro32
    bash scripts/evaluate.sh runs/repro32

原始实验分别位于 runs/debug、runs/pilot-float64、runs/pilot-float32。scripts/pilot.sh 是本次 CPU 批处理命令，每个精度与种子组合一个低优先级进程，组别循环轮换。该脚本使用原目录名，已有实验请用上述新目录命令。Float64 是主实验。每种精度内部共享预训练起点。不同 dtype 下 PyTorch 即使同种子也可能产生不同初始化，不做严格跨精度因果推断。

训练入口也支持单张 GPU。在确认卡可用之后，执行 source env.sh，再单独对训练命令设置 CUDA_VISIBLE_DEVICES 为目标物理卡编号并添加 --device cuda。使用独立输出目录。离线评价默认 CPU。当前实验未验证 CUDA 实际训练性能。

按轮恢复或重放，以下为独立示例

    python -m src.run configs/debug.json --groups D --seed 2026 --out runs/restart --stop 1
    python -m src.run configs/debug.json --groups D --seed 2026 --out runs/restart --resume
    python -m src.run configs/pilot.json --groups D --seed 2027 --out runs/pilot-float64 --replay 2

每轮先写 JSON，再原子提交 .pt。恢复从首个未完成轮开始。重放从上一轮检查点恢复参数、Adam 和控制器，比较除时间、显存外的记录，不覆盖原结果。精确重放应使用相同硬件和依赖。随机流按种子、轮数和用途编号派生，当前模型无随机层。

## 核心实现

- src/physics.py 定义 Tanh 网络、Xavier Normal 初始化、时间归一化、自动微分和 PDE、初始条件、边界条件损失。黏性为 0.01/π，初值为 −sin(πx)，两端为零。
- src/sampling.py 用共同均匀候选池和随机分位数进行有放回逆 CDF 采样，记录不同点数、16×16 分区覆盖率及有效样本量。
- src/control.py 计算相对奖励、折扣统计、Softmax 和接受规则。
- src/engine.py 管理相同父模型与 Adam 的候选试训。src/run.py 负责预算、恢复和检查点。
- src/reference.py 实现 Cole–Hopf 数值积分与 256/512 阶一致性检查。
- src/analyze.py 核验每轮状态并离线评价全部保留模型。src/diagnose.py 区分退化约束与整体损失造成的回退。src/plot.py 生成对比图、配点图、控制器轨迹、训练损失和解场图。

五组共享种子、预训练、固定的初边值点和全批 Adam 学习率 0.001。A 始终使用最初均匀配点。B 每轮重抽均匀点。C 固定 α=0.5。D 根据历史选择 α。E 每轮重置记忆。B、C、D、E 使用相同大小的候选池，B 不计算无用的残差。β=1。不同候选共用同一轮独立验证点。采样只改变配点分布，不做逆概率损失修正。

对 D、E，分支 U 表示均匀，分支 A 表示控制器提议的自适应分支，P 表示恢复父版本。分支 A 与实验组 A 含义不同。两分支都从同一份父模型和完整 Adam 开始。验证 J 为 PDE、初始和边界均方误差之和。需严格降低 J，且初值、边界各自不高于父值的 1.25 倍加 1e-5，合格者中 J 最小的胜出。均不合格时恢复父模型和 Adam。有效试训即使回退仍产生相对奖励。

    R = log((J_U + 1e-12)/(J_A + 1e-12))
    S ← 0.9 S + onehot(action) tanh(R / 0.1)
    N ← 0.9 N + onehot(action)
    Q = S/(N+0.5)
    p = 0.85 softmax(Q/0.25) + 0.15/3

动作顺序 [0.2,0.5,0.8]。选择概率由收益记忆决定，残差空间分布决定所选比例下具体抽哪些点。非有限值会中止并保留最后已提交检查点，避免隐去失败成本。若异常中断，重跑开销应从进程日志另计。

## 数据与指标

每个 runs/批次/种子/组 下 config.json 保存实际配置，000 为预训练，001 起为迭代。每轮 .pt 保存网络、Adam、策略及该轮日志。JSON 的 before、draw、action、alpha、branches、valid、chosen、reward、scaled、after 能还原决策。loss 每行依次为累计更新数、PDE、初值、边界 MSE，记录第一步、每 10 步和最后一步。训练损失在更新前采集，val 在该分支更新结束后计算。未保留的模型可由父版本重放。

Pilot 每组每种子 1000 + 10×200 = 3000 次更新。D/E 每轮两条各 100 步的路径，回退不退还预算。A/B/C 每轮 200 步。总步数相同，评价开销和保留路径长度不同。seconds 包括预训练、分支训练、采样、轮内评价和决策，排除初始化、写盘及事后分析。peak_MiB 为 CUDA 分配峰值，CPU 运行记 0。

- metrics/final.csv 逐种子终点，trajectory.csv 所有轮次，summary.json 包含均值和样本标准差。
- metrics/controller.csv 保存两组控制器轨迹。decisions.csv 和 decisions.json 对照同一随机分位数在清空记忆后的动作。E 的 after 只是该轮更新结果，下一轮丢弃。
- metrics/paired.csv 的 X_Y 表示 log(L2_X/L2_Y)，正值表示 Y 误差小。
- 参考解在含端点的等距测试网格上评价。模型权重统一转为双精度离线计算。pde 是固定独立均匀审计点上的残差均方，ic 和 bc 也是均方。local_rmse 对应 |x|≤0.1 且 t≥0.4。
- figures 下有跨组比较与各种子 D 组场图、候选配点图、策略图和 D/E 损失图。细线为单种子，粗线为均值。

所有组按最终轮评价，不按测试结果选择轮次、种子或动作。三个种子只用于预实验，不据此宣称统计显著性。

## 正式研究入口（保留上述 V1 入口和数据）

先使用前文的环境配置步骤。完整说明在 docs/study.md，冻结约定在 docs/frozen.md，正式新入口使用单线程 CPU。所有新增实验位于 runs/study。独立复现必须采用新目录名，或在另一个仅含本地仓库代码与离线依赖的项目内副本运行。现有训练结果请勿覆盖。

    source env.sh
    sha256sum -c docs/protocol.sha256
    python -m unittest -v
    bash scripts/recover.sh
    python -m study.feedback

后两条仅在有原始 Pilot 检查点时用于离线诊断。开发与单组、断点、重放示例

    nice -n 12 python -m study.run develop 2026 F --out example-dev
    nice -n 12 python -m study.run formal 2030 F --stop 3 --out example-one
    nice -n 12 python -m study.run formal 2030 F --resume --out example-one
    nice -n 12 python -m study.run formal 2030 F --replay 3 --out example-one

批量运行环境默认并发上限 8，可按资源调整。正式全量批处理自动跳过已经完成的组，并从首个未提交轮次继续。已有 A 到 G 包括全部消融。如单独再跑消融，指定另一个输出根名称。不要对同一实验重复提交并发作业。

    WORKERS=8 bash scripts/batch.sh formal ABCDEFG
    WORKERS=4 bash scripts/batch.sh independent-ablation DEFG
    bash scripts/progress.sh

在主实验完成后运行交换实验和全套离线分析

    SWAP_WORKERS=2 bash scripts/swap.sh
    nice -n 12 bash scripts/finish.sh

如果需要单独运行，按以下顺序执行。分析、绘图和制表会重新生成派生文件，原模型与原始 JSON 保持只读。

    python -m study.offline
    python -m study.exchange
    python -m study.stats
    python -m study.tables
    python -m study.pilot_fig
    python -m study.figures

独立绘图需要系统字体 Droid Sans Fallback、DejaVu Sans 和命令 pdffonts、pdftotext。V1 的预实验诊断图依赖 runs/study/diagnosis-float64。若只复现正式部分，跳过 study.pilot_fig；完整表格脚本末段附加两种精度的开发相关性表，依赖上述诊断目录。原始运行日志与校验清单位于 runs/study/log 及 runs/study/v1.sha256。

## 图表与完整性复核

运行完独立分析、交换、统计、三线表、预实验与正式绘图后，以下命令生成首次分叉记录、配对比较和附加表，并检查全部产物。scripts/finish.sh 已串联这些命令。study.verify 校验完整交付目录，要求已有 V1 重放和开发产物。

    python -m study.cases
    python -m study.contrast
    python -m study.verify
    sha256sum -c runs/study/v1.sha256

本次执行的计算成本、监测和异常修复记录见 docs/execution.md。交付物目录为 runs/study/analysis，快速查看 tables/matrix.csv、tables/l2_pairs.csv、swap_stats.csv、swap_differences.csv、first_divergence.csv 和 figures/13_contrasts.pdf。检查结果见 verification.txt。
