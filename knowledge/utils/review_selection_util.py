"""在候选集中求解风险×重要性的题量/时间预算选择，不修改作答记录。"""
import math


def select_review_questions(rows, limit, minutes=None):
    if not 1 <= limit <= 20 or minutes is not None and not 1 <= minutes <= 180:
        raise ValueError('复习预算不合法')
    for row in rows:
        if (not math.isfinite(row['priority_score']) or row['priority_score'] < 0 or
                type(row['estimated_seconds']) is not int or not 60 <= row['estimated_seconds'] <= 1800):
            raise ValueError('复习价值或预计用时无效')
    rows = sorted(rows,key=lambda row:-row['priority_score'])
    if minutes is None:
        return rows[:limit],{'method':'top_value','estimated_seconds':sum(r['estimated_seconds'] for r in rows[:limit]),
                             'budget_seconds':None,'optimal_within_candidates':True}
    budget = minutes*60
    #状态=(题量,总秒数)，每一步仅从旧状态扩展，保证一题只选一次。
    states = {(0,0):(0.0,())}
    for index,row in enumerate(rows):
        for (count,elapsed),(value,chosen) in list(states.items()):
            cost = elapsed+row['estimated_seconds']
            if count < limit and cost <= budget:
                key = (count+1,cost)
                proposal = value+row['priority_score']
                if key not in states or proposal > states[key][0]:
                    states[key] = (proposal,chosen+(index,))
        #同题量下，更贵且价值不更高的状态不可能成为最终最优解。
        pruned = {}
        for count in range(limit+1):
            best = -1.0
            for key,result in sorted(((key,result) for key,result in states.items() if key[0] == count),key=lambda pair:pair[0][1]):
                if result[0] > best:
                    pruned[key] = result
                    best = result[0]
        states = pruned
    key,(value,chosen) = max(states.items(),key=lambda pair:(pair[1][0],pair[0][0],-pair[0][1]))
    selected = [rows[index] for index in chosen]
    return selected,{'method':'exact_knapsack','estimated_seconds':key[1],'budget_seconds':budget,
        'total_risk_value':value,'optimal_within_candidates':True}
