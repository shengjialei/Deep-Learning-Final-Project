# V1 诊断、V2 实现与统计口径

## 一、保留范围

v1-pilot 在发布历史中指向 2c9cf16。原 src/、原有的两套配置与运行记录保留，runs/study/v1.sha256 列出运行前 840 个原文件的校验值。新增研究入口在 study/。开发后冻结的 formal-frozen 在发布历史中指向 870826d，docs/protocol.sha256 覆盖主训练代码、配置、依赖版本以及 docs/frozen.md 的决策与统计约定。

## 二、怎样定位偏差

study/recover.py 继承 V1 Trial，只在候选训练后复制权重，每轮从原父版独立恢复，忽略耗时和内存后逐字段重放核对。两种精度各 3 个种子、2 个组、10 轮、2 个分支、每分支 100 步，重放共 24000 次更新，独立于主实验。

study/pilot.py 的 levels 表示固定审计集上逐轮保留模型的截面，delta 为同组同种子相邻保留模型之差，siblings 为同父、同轮验证的自适应减均匀。study/feedback.py 另算在线两候选及其相对父版的差值，避免跨轮随机验证点影响判断。配点重合、同一父版的重复轨迹以及回退产生的零差会影响相关系数。相关分析只作开发诊断。降幅及反向次数分别用严格小于和严格大于判断，未变化不算改善。回退原因针对各分支分别记录，汇总按每轮任一分支触发，多项可并存。

Float64 开发记录中，120 个双分支候选对父版的变化量与真实相对误差变化的 Pearson / Spearman 系数为 J 0.280 / 0.096，PDE −0.374 / −0.548，初值 0.905 / 0.899，边界 0.494 / 0.559。J 下降的 47 个候选有 29 个真实误差增大。D 组 11 个正奖落选提案中有 10 个存在下一轮，10 次相应选择概率都上升。D 组 17 次回退中有 16、11、10 次分别有分支触发综合损失、初值、边界条件限制。控制器会强化未通过验收的策略。三种子 D 的终点预测全场 L2 范数与参考比值平均约 0.778，初值幅值比约 0.765，提示幅值不足，不能据此判定网络已学到零解。

## 三、代码差异和依据

1. src/control.py 的 decision 使用 J=f+i+b，合格候选需降低 J 且 i、b 各不超过父值的 1.25 倍加 1e−5。使用 log((J_U+ε)/(J_A+ε)) 更新。f、i、b 均为验证 MSE。U 为均匀分支，A 在双分支中指自适应候选。
2. study/scores.py 的 score 和 choose 仅为 F、G 改变外层评价。三项取平方根以减弱极大平方残差的主导程度，初值增加到二倍权重，用 S=√f+2√i+√b 替代原综合分。系数 2 是依据开发诊断选取的简单超参数，没有求解最优系数，也不构成解误差上界。训练反传仍为 f+i+b。
3. 正常选择 S 较小且严格优于父版的候选。连续两轮全回退后可接受低于 1.02 S_P 的最小分数，直到接受任一分支后计数清零。未通过仍回退，无强制推进。初边值惩罚由 S 纳入，移除原来的逐项阈值。容差步允许暂时退化，需结合 relaxed 次数判断代价。
4. 新奖励 r=min(log((S_P+ε)/(S_A+ε)),log((S_U+ε)/(S_A+ε)))。由 log 的单调性，正奖励等价于 A 同时严格胜过父版及 U。因此正奖一定对应接受 A，单纯容差接受不获正奖。更新值 tanh(r/0.1)，折扣 0.9，先验 0.5，温度 0.25，探索比例 0.15。负奖励仍可能因折扣、历史均值和其他臂变化产生概率回升，须检查实际概率。
5. study/protocol.py 复用 src/engine.py 的模型、Adam、训练、采样与恢复。E、G 只在轮初清零 Bandit 的 S 与 N，G 与 F 共用回退计数；G 的 after 在下一轮丢弃。随机流和候选池共享规则保持 V1。新增所有组的父版评价、分项计时和落选候选参数保存。每轮 .pt 包含保留网络与 Adam、策略、候选权重和日志，.json 是可读的逐轮记录。恢复以上一轮已提交的 .pt 为准。

## 四、数据索引与指标

所有路径相对于 runs/study。

- diagnosis-float64 与 diagnosis-float32 下 correlation.csv、online_correlation.csv、branches.csv、positive_rejected.csv、rollback.csv、field.csv 和 budget.csv 分别给出相关性、候选、拒绝、场和预算。restored/ 仅含 V1 诊断重放结果。
- develop/ 只用于三种子数值与规则检查。formal/种子/组/000 至 024 中 000 为预训练后的父版。swap/ 是共享四动作库。
- analysis/ 各种子组 JSON 由 study/offline.py 独立生成。final.csv 一行一个种子组，trajectory.csv 含初始与每轮保留版本，branches.csv 含每个候选，policy.csv 记录双分支控制器轨迹。stats.csv 为组均值、样本标准差和中位数。paired.csv 和 differences.csv 保存配对统计及逐种子差值。差值为前者减后者；误差、时间和回退率越小越好。纯计数的胜数仅代表计数方向，不表示效果优劣。
- l2 为等距 1025×201 网格点欧氏误差比，mse/max_abs/local 分别为解均方、最大绝对误差、局部 RMSE（|x|≤0.1 且 t≥0.4），amp 为场幅值比。pde/ic/bc 为固定均匀独立物理审计点 MSE。在线验证点每轮更新。真实解只在离线诊断和冻结后的评估出现。
- seconds 含预训练、轮次训练、采样、评价和控制决策，排除进程初始化、写盘与离线评价。train_s 单列反向训练，预训练段含少量初始化指纹开销。sampling_s 包含构造候选池、残差图与抽样。validation_s 是父模型及分支物理评估时间。rss 是进程至该轮的高水位 MiB，不是所有并发进程之和。kept 为 Adam 实际继承更新数，lost 为所有丢弃的更新，discard_s 计丢弃分支纯训练时间。eff 是预训练后到终点的 L2 对数改善除以后续秒数。使用独立进程的内部用时比较时须考虑共享主机竞争。
- accept 为接受任一候选的轮次比例，adaptive_rate 为接受自适应的轮次比例。changed 为按相同分位数用均匀策略重抽时不同的次数，positive_rate 为原始奖励大于零的轮次比例。agree 是所有候选的版本分数改善与真实改善两个布尔值一致的比例；common_agree 用相同 J；kept_agree 限实际接受的分支。非双分支组没有 Bandit，相关计数不适用。不能把高一致率直接解释成更小终点误差。
- swap_actions.csv 每个父版四个真实训练结果。swap_expectation.csv 每个父版、控制器及版本的期望，按三个非零动作概率精确加权。J_gain、score_gain、l2_gain 为相对于父版的对数改善，absolute 为真实 L2 绝对下降，quality 为既胜过父版又胜过均匀的概率，best 为选择三个非零动作中真实误差最小者的概率，retained_gain 为套用各版本验收规则后的期望真实对数收益，relative_uniform 为相对均匀分支的真实对数收益。swap_seed.csv 先平均每种子的三个父阶段，swap_stats.csv 和 swap_differences.csv 分别为汇总和版本差。交叉模式以父版种子为索引，控制器从配对的另一种子取得。交叉只有四个独立配对块，置信区间较粗。
- 表格在 analysis/tables，LaTeX 导言区加载中文支持、xcolor、booktabs、adjustbox。图在 analysis/figures，输出为 PDF 和 360 dpi PNG，.check.json 记录文字几何与 PDF 字体审计。使用系统 Droid Sans Fallback、DejaVu Sans 和 Poppler 工具。
