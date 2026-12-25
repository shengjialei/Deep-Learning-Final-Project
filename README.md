# 深度学习大作业

**基于物理反馈与跨轮策略记忆的 PINN 递归自我改进实验（RSI-PINN）**

在深度学习课程项目中，我们考察一个具体问题：当物理信息神经网络（PINN）反复调整训练点分布时，历史反馈能否帮助它在下一轮选到更好的采样比例？实验分别测量最终求解误差和控制器本身的决策能力。

[直接查看八种子结果](results/tables/matrix.csv) · [配对比较](results/tables/l2_pairs.csv) · [逐轮策略](results/policy.csv) · [控制器交换](results/swap_differences.csv) · [复现步骤](docs/reproduce.md)

## 方程与闭环

求解一维非稳态黏性 Burgers 方程，空间区间为 $[-1,1]$，时间区间为 $[0,1]$。

$$
u_t+u u_x-\frac{0.01}{\pi}u_{xx}=0,\qquad
u(x,0)=-\sin(\pi x),\qquad u(-1,t)=u(1,t)=0.
$$

网络为 4 个宽度 64 的 Tanh 隐藏层，使用 Xavier 正态初始化、Adam 和双精度 CPU。自动微分计算方程残差。训练损失是方程、初值、边界三项均方误差之和。Cole–Hopf 数值积分参考解仅用于测试和离线评估，训练、动作选择和接受规则均不读取真实解误差。

1. 从均匀点池计算残差。控制器从 0.2、0.5、0.8 中选择残差采样比例 α，其余比例均匀采样。
2. 复制同一个父模型和完整 Adam 状态，分别训练均匀分支 U 和自适应分支 A 各 250 步。两者共享候选池、随机分位数及验证点。
3. 根据物理验证指标选择 U、A，或回退到父模型 P。落选和回退的训练成本都计入预算。这里的分支 A 与实验组 A 分属不同概念。
4. 控制器用奖励更新动作价值 Q，通过带探索项的 Softmax 生成下一轮概率。无记忆组每轮重置策略统计量。记录中的 `before`、`draw`、`after` 可以追踪一次决策如何影响下一次选择。

记 $f,i,b$ 为三项物理验证均方误差，$\epsilon=10^{-12}$。两版保持相同的反向传播损失。

- **V1** 使用 $J=f+i+b$，要求 J 严格下降且初值和边界损失分别不超过父版的 1.25 倍加 $10^{-5}$。奖励 $r=\log((J_U+\epsilon)/(J_A+\epsilon))$。即使 A 被拒绝，也可能获得正奖励。
- **V2** 使用 $S=\sqrt{f}+2\sqrt{i}+\sqrt{b}$，奖励 $r=\log((\min(S_P,S_U)+\epsilon)/(S_A+\epsilon))$。正奖励要求 A 同时优于父版和 U。通常选择严格改善的最优分支，连续两轮回退后允许低于父分数 1.02 倍的候选，接受后重置计数。

详见[算法与指标](docs/study.md)、[冻结协议](docs/frozen.md)和[实现差异](study/scores.py)。

## 七组实验与主要结果

每组使用 2030 至 2037 八个配对种子，每种子 2048 个内部点，预训练 3000 步，再执行 24 轮，每轮预算 500 步。共 840000 次正式梯度更新。表中为最终相对 L2 误差，按种子计算均值和样本标准差，越低越好。

| 组别 | 采样与决策 | 均值 ± 标准差 |
| --- | --- | ---: |
| A · Vanilla PINN | 固定均匀配点 | 0.301278 ± 0.147815 |
| B · Random PINN | 逐轮均匀重采样 | 0.234804 ± 0.217643 |
| C · RAD-PINN | 固定 α = 0.5 | 0.450284 ± 0.238215 |
| D · RSI-PINN V1 | 原始反馈，有记忆 | 0.170631 ± 0.083012 |
| E · V1 消融 | 原始反馈，无记忆 | 0.170631 ± 0.083012 |
| F · RSI-PINN V2 | 改进反馈，有记忆 | 0.136418 ± 0.087182 |
| G · V2 消融 | 改进反馈，无记忆 | 0.152745 ± 0.098538 |

F 的平均误差最低。F−D 的配对均值差为 −0.034213，95% 自助法区间为 [−0.094033, 0.026324]。F−G 的差为 −0.016328，区间为 [−0.066389, 0.031402]。两个区间均包含零，样本不足以确认反馈改动或记忆能稳定降低终点误差。D 与 E 的保留模型轨迹完全一致。

交换实验把初始、中期、末期控制器放到相同 C 组父模型和 Adam 状态上，按动作概率加权四动作库中的三个非零动作，均匀动作作参照。跨种子时，V2 末期相对初始的提案期望对数改善量增加约 0.01032，仍低于中期水平。经过接受和回退后，增量约 0.00025，区间跨零。控制器的提案与实际保留模型需要分开评价。

![配对终点差和控制器交换结果](results/figures/13_contrasts.png)

## 快速复核

使用 Linux x86_64、Bash、Python 3.10 和 venv。在有仓库访问权限的环境中运行以下命令。推荐单独打开一个终端，`env.sh` 会把当前进程的 HOME、缓存和临时目录指向仓库，限制 CPU 线程并禁用 GPU。

```bash
git clone https://github.com/shengjialei/Deep-Learning-Final-Project.git
cd Deep-Learning-Final-Project
source env.sh
python3.10 -m venv .venv
hash -r
python -m pip install -r requirements.lock
python -m pip check
sha256sum -c docs/protocol.sha256
(cd results && sha256sum -c SHA256SUMS --quiet)
python -m unittest -v
python -m study.check_release
```

最后一条命令从仓库内的记录重算 768 次决策、288 组交换期望的核心指标和 10 份统计文件，无需下载模型或训练。它检查已保存的验证值及离线度量能否导出所列结果。重新验证网络预测和 PDE 残差需从头训练，详见[完整复现和关键轮次](docs/reproduce.md)。

## 文件导航

- [src](src) 提供 PDE、网络、采样、参考解和 V1 实现。[study](study) 提供正式协议、V2、交换、统计与绘图。
- [configs](configs) 保存实验参数。[tests](tests) 和 [scripts](scripts) 分别提供正确性测试与批处理入口。
- [results](results) 保存精简数据、[图](results/figures)和 [CSV 与 LaTeX 表](results/tables)。逐种子指标见 [final.csv](results/final.csv)，正反案例见 [first_divergence.csv](results/first_divergence.csv)。
- [docs](docs) 记录[预实验实现](docs/implementation.md)与[原始执行情况](docs/execution.md)。文档中的 `runs/` 指原运行目录或复现时生成的目录。虚拟环境、安装包、权重、缓存与运行日志不随代码分发。
