"""CSV 与 booktabs 三线表。每张表限制行列数，完整长表自动分页。"""
import csv,math
from pathlib import Path
from .stats import OUT,read
from .run import ROOT

DEST=OUT/'tables'
names=dict(J='综合损失',l2='相对 L2',mse='解均方误差',max_abs='最大绝对误差',local='局部均方根误差',
           pde='残差均方',ic='初值均方',bc='边界均方',amp='幅值比',seconds='训练总秒数',
           train_s='纯训练秒数',sampling_s='采样秒数',validation_s='验证秒数',rss='峰值内存 MiB',
           kept='保留步数',discard_s='淘汰训练秒数',changed='记忆改变动作次数',rollback='回退次数',
           adaptive='接受自适应次数',uniform='接受均匀次数',positive='正奖励次数',conflict='正奖落选次数',
           relaxed='容差接受次数',steps='总步数',lost='淘汰步数',accept='候选轮接受率',
           rollback_rate='回退率',adaptive_rate='自适应接受率',positive_rate='正奖励比例',
           agree='版本反馈一致率',common_agree='综合损失一致率',kept_agree='保留分支一致率',
           eff='每秒对数改善',J_gain='综合损失改善',score_gain='对应分数改善',l2_gain='真实对数改善',
           absolute='真实绝对改善',quality='优质概率',best='最佳概率',retained_gain='保留后改善',
           relative_uniform='相对均匀改善')


def fmt(v):
    if v in (None,''):return '--'
    try:return f'{float(v):.5g}'
    except ValueError:return str(v).replace('_',r'\_').replace('%',r'\%')


def emit(key,title,headers,rows,limit=20):
    assert rows
    with (DEST/f'{key}.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(headers);w.writerows(rows)
    tex=[]
    for i in range(0,len(rows),limit):
        tag=f'（{1+i//limit}）' if len(rows)>limit else ''
        tex.extend([r'\begin{table}[htbp]',r'\centering\small\color{black}',r'\caption{'+title+tag+'}',
                    r'\begin{adjustbox}{max width=\linewidth}',r'\begin{tabular}{l'+'r'*(len(headers)-1)+'}',
                    r'\toprule',' & '.join(headers)+r' \\',r'\midrule'])
        for r in rows[i:i+limit]:
            assert len(r)==len(headers)
            tex.append(' & '.join(map(fmt,r))+r' \\')
        tex.extend([r'\bottomrule',r'\end{tabular}',r'\end{adjustbox}',r'\end{table}'])
    (DEST/f'{key}.tex').write_text('\n'.join(tex)+'\n')


def main():
    DEST.mkdir(exist_ok=True)
    groups=read('final')
    metrics=[['l2','mse','max_abs','local'],['pde','ic','bc','J','amp'],
             ['seconds','train_s','sampling_s','validation_s','rss'],['steps','kept','lost','discard_s'],
             ['rollback_rate','accept','adaptive_rate','positive_rate','changed'],
             ['agree','common_agree','kept_agree','eff'],['rollback','adaptive','uniform','positive','conflict','relaxed']]
    for j,keys in enumerate(metrics):
        emit(f'raw_{j+1}','正式实验逐种子结果',['组','种子']+[names[k] for k in keys],
             [[r['group'],r['seed']]+[r[k] if j not in (4,6) or r['group'] in 'DEFG' else '' for k in keys]
              for r in groups],14)
    raw=read('stats')
    emit('stats','各指标的种子间统计',['指标','组','均值','样本标准差','中位数'],
         [[names[r['metric']],r['group'],r['mean'],r['sd'],r['median']] for r in raw],21)
    cols=['比较','平均差','标准差','中位差','胜','平','区间下限','区间上限']
    paired=read('paired')
    def values(r):
        return [r[k] for k in ('mean','sd','median','wins','ties','low','high')]
    emit('l2_pairs','相对 L2 配对差与 95\\% 区间（前者减后者）',cols,
         [[r['pair']]+values(r) for r in paired if r['metric']=='l2'])
    emit('pairs','各指标配对差与 95\\% 区间',['指标']+cols,
         [[names[r['metric']],r['pair']]+values(r) for r in paired],18)
    emit('main','终点相对 L2 误差',['组','均值','标准差','中位数','最小值','最大值'],
         [[r['group'],r['mean'],r['sd'],r['median']]+[fn(float(v['l2']) for v in groups if v['group']==r['group'])
           for fn in (min,max)] for r in raw if r['metric']=='l2'])
    mode={'same':'同种子','cross':'交叉'}
    emit('swap','交换实验期望收益',['组','父版来源','指标','轮次','均值','标准差','中位数'],
         [[r['group'],mode[r['mode']],names[r['metric']],r['version'],r['mean'],r['sd'],r['median']]
           for r in read('swap_stats')],18)
    emit('swap_paired','交换实验跨版本配对差与 95\\% 区间',['组','来源','指标']+cols,
         [[r['group'],mode[r['mode']],names[r['metric']],r['contrast']]+values(r)
           for r in read('swap_differences')],18)
    for prec in ['float32','float64']:
        with (ROOT/('diagnosis-'+prec)/'correlation.csv').open() as f:
            ds=list(csv.DictReader(f))
        emit('pilot_'+prec,'预实验反馈相关性 '+prec,['范围','组','种子','指标','记录数','Pearson','Spearman'],
             [[{'delta':'相邻变化','siblings':'同父差','levels':'水平'}[r['scope']],r['group'],
               r['seed'] if r['seed']!='0' else '合并',names.get(r['metric'],'J'),r['n'],r['pearson'],r['spearman']]
                for r in ds])
    print('TABLES_OK',len(list(DEST.glob('*.tex'))))


if __name__=='__main__':main()
