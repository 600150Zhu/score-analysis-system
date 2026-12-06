# -*- coding: utf-8 -*-
"""
data_cleaner.py —— 数据清洗模块（复用实验1 AI数据集清洗 的两步策略，改为类封装）
清洗策略（与实验1一致）：
  1. 缺失值：关键特征缺失的记录直接删除；
  2. 异常值：学习时长超出 mean ± 2×std 的记录，用均值替换。
"""
import math


class DataCleaner:
    """数据清洗器：输入 Student 对象列表，输出清洗后的列表与清洗日志"""

    def __init__(self, students):
        self.students = students
        self.log = []           # 清洗日志列表：记录每一步操作，便于报告展示

    def clean(self):
        """执行清洗，返回 (清洗后的列表, 清洗日志)"""
        # 第一步：删除关键特征缺失的记录
        kept = []
        removed = 0
        for s in self.students:
            if s.is_missing():
                removed += 1
                self.log.append("删除缺失值记录：{} {}".format(s.stu_id, s.name))
            else:
                kept.append(s)
        self.log.append("缺失值处理：删除 {} 条记录，保留 {} 条".format(removed, len(kept)))

        # 第二步：均值 ± 2 倍标准差识别异常值（改进：两遍处理）
        # 第一遍：用全量数据求 mean±2std，先"识别"出异常记录；
        # 第二遍：替换值取"非异常记录的均值"，避免均值被异常值自身拉高（实验1 曾遇到过此问题）。
        hours_list = [s.hours for s in kept]
        mean_all = sum(hours_list) / len(hours_list)
        std_all = math.sqrt(sum((x - mean_all) ** 2 for x in hours_list) / len(hours_list))
        low, high = mean_all - 2 * std_all, mean_all + 2 * std_all
        outliers = [s for s in kept if s.hours < low or s.hours > high]
        normals = [s.hours for s in kept if low <= s.hours <= high]
        mean_normal = sum(normals) / len(normals) if normals else mean_all
        for s in outliers:
            self.log.append("异常值替换：{} 学习时长 {} -> {:.2f}".format(s.stu_id, s.hours, mean_normal))
            s.hours = round(mean_normal, 2)
        self.log.append(
            "异常值处理：识别区间[{:.2f}, {:.2f}]，替换 {} 条为非异常均值 {:.2f}".format(
                low, high, len(outliers), mean_normal)
        )
        self.students = kept
        return kept, self.log


if __name__ == "__main__":
    # 简单自测
    from data_reader import DataReader
    import os
    p = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                     "运行数据", "student_scores.csv")
    cleaner = DataCleaner(DataReader(p).read())
    data, log = cleaner.clean()
    for line in log:
        print(line)
    print("清洗后剩余：", len(data), "条")
