# -*- coding: utf-8 -*-
"""
test_system.py —— 单元测试（unittest）
覆盖范围：
  - DataReader / Student     ：读取与缺失判断
  - DataCleaner              ：缺失值删除、异常值替换
  - DataAnalyzer             ：统计、快速排序、二分查找、哈希索引
  - ScorePredictor           ：训练收敛、预测准确性
  - QAMatcher                ：关键词匹配、大小写、无命中
运行方式：python -m unittest discover -s .. -p "test_system.py" 或直接 python test_system.py
"""
import os
import sys
import unittest

BASE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(BASE, "..", "源代码")
sys.path.insert(0, SRC)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from data_reader import DataReader, Student
from data_cleaner import DataCleaner
from data_analyzer import DataAnalyzer
from score_predictor import ScorePredictor
from qa_module import build_matcher


def make_students():
    """构造 8 条测试数据：1 条缺失、1 条异常（时长=200）"""
    vals = [(1, "甲", 5.0, 80, 90, 75, 62.0),
            (2, "乙", 8.0, 85, 92, 80, 70.0),
            (3, "丙", 10.0, 90, 95, 88, 80.0),
            (4, "丁", 12.0, 95, 98, 92, 88.0),
            (5, "戊", 6.0, 70, 85, 68, 55.0),
            (6, "己", 9.0, 88, 94, 85, 78.0),
            (7, "庚", None, 80, 90, 74, 60.0),   # 缺失学习时长
            (8, "辛", 200.0, 85, 92, 81, 72.0)]  # 异常学习时长
    return [Student("S{:03d}".format(v[0]), v[1], v[2], float(v[3]),
                    float(v[4]), float(v[5]), v[6]) for v in vals]


class TestDataReader(unittest.TestCase):
    """测试数据输入模块"""

    def test_read_real_file(self):
        path = os.path.join(BASE, "..", "运行数据", "student_scores.csv")
        if not os.path.exists(path):
            self.skipTest("运行数据尚未生成")
        students = DataReader(path).read()
        self.assertEqual(len(students), 120)
        self.assertTrue(all(s.stu_id.startswith("S") for s in students))

    def test_student_missing(self):
        s = Student("S001", "甲", None, 80, 90, 75, 60)
        self.assertTrue(s.is_missing())
        s2 = Student("S002", "乙", 5, 80, 90, 75, 60)
        self.assertFalse(s2.is_missing())


class TestDataCleaner(unittest.TestCase):
    """测试数据清洗模块"""

    def setUp(self):
        self.cleaned, self.log = DataCleaner(make_students()).clean()

    def test_missing_removed(self):
        # 缺失学习时长的 S007 应被删除
        ids = [s.stu_id for s in self.cleaned]
        self.assertNotIn("S007", ids)
        self.assertEqual(len(self.cleaned), 7)

    def test_outlier_replaced(self):
        # S007 删除后只剩 7 条：正常值 5~12，200 超出 mean±2std 应被替换为均值
        s8 = next(s for s in self.cleaned if s.stu_id == "S008")
        normal = [s.hours for s in self.cleaned if s.stu_id != "S008"]
        mean = sum(normal) / len(normal)
        self.assertAlmostEqual(s8.hours, round(mean, 2), places=1)
        self.assertLess(s8.hours, 20)  # 不再是 200

    def test_log_content(self):
        self.assertTrue(any("删除" in line for line in self.log))
        self.assertTrue(any("异常值替换" in line for line in self.log))


class TestDataAnalyzer(unittest.TestCase):
    """测试数据分析模块"""

    def setUp(self):
        self.ana = DataAnalyzer(make_students()[:6])  # 全部正常数据

    def test_describe(self):
        finals = [62.0, 70.0, 80.0, 88.0, 55.0, 78.0]
        d = self.ana.describe()
        self.assertAlmostEqual(d["均值"], sum(finals) / 6, places=6)
        self.assertAlmostEqual(d["最大值"], 88.0)
        self.assertAlmostEqual(d["最小值"], 55.0)

    def test_quick_sort(self):
        data = [3, 1, 4, 1, 5, 9, 2, 6]
        self.assertEqual(DataAnalyzer.quick_sort(data), sorted(data))
        # 对象列表按属性排序
        ranked = self.ana.top_students(3)
        self.assertEqual([s.final for s in ranked], [88.0, 80.0, 78.0])

    def test_binary_search(self):
        vals = [3, 8, 12, 17, 23, 28, 35, 41, 50]
        idx, cnt = DataAnalyzer.binary_search(vals, 41)
        self.assertEqual(idx, 7)
        self.assertLessEqual(cnt, 4)  # 二分查找比较次数应远小于穷举
        idx2, _ = DataAnalyzer.binary_search(vals, 99)
        self.assertEqual(idx2, -1)

    def test_hash_index(self):
        s = self.ana.index_by_id.get("S003")
        self.assertIsNotNone(s)
        self.assertEqual(s.name, "丙")


class TestScorePredictor(unittest.TestCase):
    """测试成绩预测模块"""

    def test_train_converges_and_predicts(self):
        # 构造强线性样本：y = 3*x1 + 0.5*x2 + 10
        samples = [(2 + i * 0.3, 60 + i) for i in range(60)]
        targets = [3 * s[0] + 0.5 * s[1] + 10 for s in samples]
        p = ScorePredictor(epochs=300)
        info = p.train(samples, targets)
        self.assertLess(info["最终损失"], 1.0)          # 损失应降到很小
        self.assertIsNotNone(p.converge_epoch)          # 应判定收敛
        pred = p.predict(8, 80)
        self.assertAlmostEqual(pred, 3 * 8 + 0.5 * 80 + 10, delta=3)

    def test_predict_range(self):
        samples = [(3 + i * 0.2, 65 + i) for i in range(50)]
        targets = [2 * s[0] + 0.4 * s[1] + 15 for s in samples]
        p = ScorePredictor()
        p.train(samples, targets)
        for h, r in [(5, 70), (10, 90), (1, 60)]:
            y = p.predict(h, r)
            self.assertGreater(y, 0)   # 成绩预测应为正数


class TestQAMatcher(unittest.TestCase):
    """测试问答模块"""

    def setUp(self):
        self.qa = build_matcher()

    def test_hit(self):
        ans = self.qa.match("系统如何预测成绩？")
        self.assertIn("线性回归", ans)

    def test_case_insensitive(self):
        # 大小写不一致也能命中（复用实验3的解决方案）
        ans = self.qa.match("什么是AI")
        self.assertIn("人工智能", ans)

    def test_no_match(self):
        ans = self.qa.match("今天晚饭吃什么")
        self.assertIn("抱歉", ans)

    def test_empty(self):
        ans = self.qa.match("   ")
        self.assertIn("抱歉", ans)


if __name__ == "__main__":
    unittest.main(verbosity=2)
