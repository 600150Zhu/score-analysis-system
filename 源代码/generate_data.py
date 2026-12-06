# -*- coding: utf-8 -*-
"""
generate_data.py —— 数据输入模块的配套脚本
构造 120 条模拟学生成绩数据（含缺失值与异常值），写入 运行数据/student_scores.csv。
字段：学号、姓名、学习时长(小时/周)、作业完成率(%)、出勤率(%)、平时成绩、期末成绩
"""
import os
import sys
import csv
import random

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

random.seed(42)  # 固定随机种子，保证每次生成的数据一致，便于复现

BASE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(os.path.dirname(BASE), "运行数据")
os.makedirs(DATA_DIR, exist_ok=True)
path = os.path.join(DATA_DIR, "student_scores.csv")

FIRST = "赵钱孙李周吴郑王冯陈褚卫蒋沈韩杨朱秦许何吕施张孔曹严华金魏陶姜"
rows = []
for i in range(120):
    stu_id = "S{:03d}".format(i + 1)
    name = random.choice(FIRST) + random.choice("芳军敏静磊强艳涛宇晨涵悦")
    hours = round(random.uniform(2, 14), 1)          # 每周学习时长
    homework = round(random.uniform(60, 100), 1)     # 作业完成率
    attend = round(random.uniform(70, 100), 1)       # 出勤率
    regular = round(0.4 * homework + 0.3 * attend + 0.3 * min(hours, 15) * 6, 1)
    regular = min(round(regular), 100)               # 平时成绩
    # 期末成绩与学习时长、平时成绩正相关，叠加随机噪声
    final = 20 + 0.5 * regular + 3.0 * hours + random.gauss(0, 5)
    final = round(min(max(final, 30), 100), 1)
    rows.append([stu_id, name, hours, homework, attend, regular, final])

# 注入 3 个缺失值（学习时长为空）和 2 个异常值（学习时长=200，远超正常范围）
for idx in (7, 46, 95):
    rows[idx][2] = ""
for idx in (23, 77):
    rows[idx][2] = 200

with open(path, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["学号", "姓名", "学习时长", "作业完成率", "出勤率", "平时成绩", "期末成绩"])
    w.writerows(rows)

print("已生成模拟数据：", path, "共", len(rows), "条（含 3 个缺失值、2 个异常值）")
