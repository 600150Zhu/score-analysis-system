# -*- coding: utf-8 -*-
"""
data_analyzer.py —— 数据分析模块（复用实验1 的统计与快速排序、实验2 的二分查找）
DataAnalyzer：
  - describe()      ：对期末成绩做统计（均值、中位数、标准差、最大、最小）
  - quick_sort()    ：复用实验1 的栈模拟递归快速排序，按期末成绩排名
  - binary_search() ：复用实验2 的二分查找，在有序分数序列中定位某学生
数据结构选择：
  - 排序/统计基于列表（支持下标访问，适合排序与二分）；
  - 按学号快速定位用字典（学号 -> Student），O(1) 哈希查找。
"""


class DataAnalyzer:
    """数据分析器：统计、排序与查找"""

    def __init__(self, students):
        self.students = students
        self.index_by_id = {s.stu_id: s for s in students}   # 字典：哈希索引

    # ---------- 统计 ----------
    def describe(self, attr="final"):
        """对指定属性做统计，返回字典"""
        vals = sorted(getattr(s, attr) for s in self.students)
        n = len(vals)
        mean = sum(vals) / n
        std = (sum((x - mean) ** 2 for x in vals) / n) ** 0.5
        if n % 2 == 1:
            median = vals[n // 2]
        else:
            median = (vals[n // 2 - 1] + vals[n // 2]) / 2
        return {"均值": mean, "中位数": median, "标准差": std,
                "最大值": vals[-1], "最小值": vals[0], "样本数": n}

    # ---------- 排序（复用实验1：栈模拟递归的快速排序） ----------
    @staticmethod
    def quick_sort(items, key=lambda x: x, reverse=False):
        """快速排序：用显式栈模拟递归，避免深度超限"""
        items = list(items)
        stack = [(0, len(items) - 1)]
        while stack:
            lo, hi = stack.pop()
            if lo >= hi:
                continue
            pivot = key(items[(lo + hi) // 2])
            i, j = lo, hi
            while i <= j:
                while key(items[i]) < pivot:
                    i += 1
                while key(items[j]) > pivot:
                    j -= 1
                if i <= j:
                    items[i], items[j] = items[j], items[i]
                    i += 1
                    j -= 1
            stack.append((lo, j))
            stack.append((i, hi))
        return items[::-1] if reverse else items

    def top_students(self, k=10):
        """按期末成绩从高到低返回前 k 名"""
        ranked = self.quick_sort(self.students, key=lambda s: s.final, reverse=True)
        return ranked[:k]

    # ---------- 查找（复用实验2：二分查找） ----------
    @staticmethod
    def binary_search(sorted_vals, target):
        """在升序序列中二分查找 target，返回 (下标, 比较次数)；未找到返回 (-1, 比较次数)"""
        cnt, lo, hi = 0, 0, len(sorted_vals) - 1
        while lo <= hi:
            cnt += 1
            mid = (lo + hi) // 2
            if sorted_vals[mid] == target:
                return mid, cnt
            if sorted_vals[mid] < target:
                lo = mid + 1
            else:
                hi = mid - 1
        return -1, cnt

    def find_score(self, stu_id):
        """按学号查找学生，返回其期末成绩在升序序列中的位置与比较次数"""
        s = self.index_by_id.get(stu_id)
        if s is None:
            return None
        sorted_vals = sorted(getattr(x, "final") for x in self.students)
        idx, cnt = self.binary_search(sorted_vals, s.final)
        return s, idx, cnt


if __name__ == "__main__":
    from data_reader import DataReader, Student
    import os
    p = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                     "运行数据", "student_scores.csv")
    stu = DataReader(p).read()
    ana = DataAnalyzer(stu)
    print("期末成绩统计：", {k: round(v, 2) if isinstance(v, float) else v
                          for k, v in ana.describe().items()})
    print("前 5 名：", [(s.stu_id, s.final) for s in ana.top_students(5)])
