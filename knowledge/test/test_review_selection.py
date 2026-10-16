"""风险价值与预算选题：最优解、用时不足和数量约束。"""
import itertools
import unittest
from knowledge.utils.review_selection_util import select_review_questions


class ReviewSelectionTests(unittest.TestCase):
    def row(self, ident,value,seconds):
        return {'id':ident,'priority_score':value,'estimated_seconds':seconds}

    def test_exact_solver_beats_density_greedy(self):
        rows = [self.row('a',0.65,120),self.row('b',0.9,180),self.row('c',0.9,180)]
        selected,meta = select_review_questions(rows,2,6)
        self.assertEqual([r['id'] for r in selected],['b','c'])
        self.assertEqual(meta['estimated_seconds'],360)

    def test_small_case_matches_bruteforce_optimum(self):
        rows = [self.row(str(i),value,cost) for i,(value,cost) in enumerate(
            [(0.9,100),(0.7,120),(0.6,60),(0.4,90),(0.2,200)])]
        selected,_ = select_review_questions(rows,3,5)
        expected = max(sum(r['priority_score'] for r in subset)
            for count in range(4) for subset in itertools.combinations(rows,count)
            if sum(r['estimated_seconds'] for r in subset) <= 300)
        self.assertAlmostEqual(sum(r['priority_score'] for r in selected),expected)
        self.assertEqual(len({r['id'] for r in selected}),len(selected))

    def test_no_budget_count_bound_and_unaffordable_item(self):
        rows = [self.row('a',0.9,300),self.row('b',0.5,120)]
        selected,_ = select_review_questions(rows,1)
        self.assertEqual([r['id'] for r in selected],['a'])
        selected,meta = select_review_questions(rows,2,1)
        self.assertEqual(selected,[])
        self.assertEqual(meta['estimated_seconds'],0)

    def test_zero_risk_ties_can_still_fulfill_requested_review(self):
        rows = [self.row('a',0.0,60),self.row('b',0.0,60)]
        selected,meta = select_review_questions(rows,2,2)
        self.assertEqual(len(selected),2)
        self.assertEqual(meta['estimated_seconds'],120)
