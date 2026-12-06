# -*- coding: utf-8 -*-
"""
data_reader.py —— 数据输入模块（实验1 AI数据集清洗 中 CSV 读取思路的面向对象封装）
DataReader：负责读取 CSV 成绩文件，把每行记录封装为 Student 对象，存入列表。
选择的数据结构：
  - 每条记录封装为 Student 对象（自定义类）：属性含义明确，避免裸字典的下标错误；
  - 全部记录存入列表：支持按下标随机访问与顺序遍历，配合排序、查找都很方便。
"""
import os
import csv


class Student:
    """学生实体类：封装一条成绩记录的属性，体现面向对象的封装性"""

    def __init__(self, stu_id, name, hours, homework, attend, regular, final):
        self.stu_id = stu_id            # 学号
        self.name = name                # 姓名
        self.hours = hours              # 每周学习时长（小时）
        self.homework = homework        # 作业完成率（%）
        self.attend = attend            # 出勤率（%）
        self.regular = regular          # 平时成绩
        self.final = final              # 期末成绩（预测目标）

    def is_missing(self):
        """判断关键特征（学习时长、平时成绩）是否存在缺失"""
        return self.hours in ("", None) or self.regular in ("", None)

    def __repr__(self):
        return "Student({}, {})".format(self.stu_id, self.name)


class DataReader:
    """数据读取器：读取 CSV 文件 -> Student 对象列表"""

    def __init__(self, path):
        self.path = path
        self.students = []      # 列表：存储全部 Student 对象
        self.headers = []

    def read(self):
        """读取 CSV，返回 Student 对象列表"""
        with open(self.path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            self.headers = reader.fieldnames
            for row in reader:
                s = Student(
                    row["学号"], row["姓名"],
                    self._to_num(row["学习时长"]),
                    self._to_num(row["作业完成率"]),
                    self._to_num(row["出勤率"]),
                    self._to_num(row["平时成绩"]),
                    self._to_num(row["期末成绩"]),
                )
                self.students.append(s)
        return self.students

    @staticmethod
    def _to_num(v):
        """把字符串安全转换为 float，空值返回 None"""
        if v is None or str(v).strip() == "":
            return None
        return float(v)


if __name__ == "__main__":
    p = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                     "运行数据", "student_scores.csv")
    stu = DataReader(p).read()
    print("共读取", len(stu), "条学生记录，前 3 条：")
    for s in stu[:3]:
        print(s.stu_id, s.name, s.hours, s.regular, s.final)
