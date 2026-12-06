# -*- coding: utf-8 -*-
"""
result_exporter.py —— 结果展示模块：把分析、预测结果保存为文件并绘制图表
ResultExporter：
  - export_predictions()：预测结果写入 CSV（学号、姓名、真实成绩、预测成绩、误差）
  - export_report()      ：汇总统计写入 TXT 报告
  - plot_loss()          ：绘制训练损失曲线
  - plot_scatter()       ：绘制"真实成绩 vs 预测成绩"散点对比图
"""
import os
import csv

os.environ.setdefault("MPLCONFIGDIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), ".mplconfig"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


class ResultExporter:
    """结果导出器：统一负责文件保存与图表绘制"""

    def __init__(self, out_dir):
        self.out_dir = out_dir
        os.makedirs(out_dir, exist_ok=True)

    def export_predictions(self, students, preds, filename="predictions.csv"):
        """把每个学生的真实/预测成绩写入 CSV"""
        path = os.path.join(self.out_dir, filename)
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["学号", "姓名", "学习时长", "平时成绩", "真实期末成绩", "预测期末成绩", "绝对误差"])
            for s, p in zip(students, preds):
                w.writerow([s.stu_id, s.name, s.hours, s.regular, s.final,
                            round(p, 2), round(abs(p - s.final), 2)])
        return path

    def export_report(self, lines, filename="analysis_report.txt"):
        """把汇总文本写入 TXT 报告"""
        path = os.path.join(self.out_dir, filename)
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
        return path

    def plot_loss(self, loss_history, converge_epoch=None, filename="fig_loss.png"):
        """绘制训练损失下降曲线，并标注收敛点"""
        fig, ax = plt.subplots(figsize=(7, 4.2), dpi=150)
        ax.plot(range(1, len(loss_history) + 1), loss_history, color="#2E75B6", lw=1.8)
        if converge_epoch:
            ax.axvline(converge_epoch, color="#C00000", ls="--", lw=1.2,
                       label="收敛轮次：第{}轮".format(converge_epoch))
            ax.legend(fontsize=10)
        ax.set_xlabel("训练轮次", fontsize=11)
        ax.set_ylabel("均方误差 MSE", fontsize=11)
        ax.set_title("模型训练损失曲线", fontsize=13)
        ax.grid(alpha=0.3)
        path = os.path.join(self.out_dir, filename)
        fig.tight_layout()
        fig.savefig(path)
        plt.close(fig)
        return path

    def plot_scatter(self, students, preds, filename="fig_scatter.png"):
        """绘制真实成绩与预测成绩的对比散点图（越接近对角线预测越准）"""
        trues = [s.final for s in students]
        fig, ax = plt.subplots(figsize=(6.4, 5.2), dpi=150)
        ax.scatter(trues, preds, s=26, color="#2E75B6", alpha=0.75, label="学生样本")
        lo, hi = min(min(trues), min(preds)) - 3, max(max(trues), max(preds)) + 3
        ax.plot([lo, hi], [lo, hi], color="#C00000", ls="--", lw=1.2, label="理想线 y = x")
        ax.set_xlabel("真实期末成绩", fontsize=11)
        ax.set_ylabel("预测期末成绩", fontsize=11)
        ax.set_title("真实成绩与预测成绩对比", fontsize=13)
        ax.legend(fontsize=10)
        ax.grid(alpha=0.3)
        path = os.path.join(self.out_dir, filename)
        fig.tight_layout()
        fig.savefig(path)
        plt.close(fig)
        return path

    def export_cleaned(self, students, filename="cleaned_scores.csv"):
        """清洗后的数据另存一份 CSV，供后续模块复用"""
        path = os.path.join(self.out_dir, filename)
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["学号", "姓名", "学习时长", "作业完成率", "出勤率", "平时成绩", "期末成绩"])
            for s in students:
                w.writerow([s.stu_id, s.name, s.hours, s.homework, s.attend,
                            s.regular, s.final])
        return path
