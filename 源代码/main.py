# -*- coding: utf-8 -*-
"""
main.py —— 系统主入口（门面类 ScoreAnalysisSystem 串联全部模块）
系统流程：
  数据输入(DataReader) -> 数据清洗(DataCleaner) -> 数据分析(DataAnalyzer)
  -> 成绩预测(ScorePredictor) -> 结果展示(ResultExporter) -> 智能问答(QAMatcher)
体现高内聚低耦合：每个模块只负责自己的职责，主类只做流程编排。
"""
import os
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
DATA_DIR = os.path.join(os.path.dirname(BASE), "运行数据")
SHOT_DIR = os.path.join(os.path.dirname(BASE), "运行截图")
os.makedirs(SHOT_DIR, exist_ok=True)

from data_reader import DataReader
from data_cleaner import DataCleaner
from data_analyzer import DataAnalyzer
from score_predictor import ScorePredictor
from result_exporter import ResultExporter
from qa_module import build_matcher


class ScoreAnalysisSystem:
    """学生成绩智能分析与预测系统"""

    def __init__(self, data_path, out_dir):
        self.reader = DataReader(data_path)
        self.cleaner = None
        self.analyzer = None
        self.predictor = None
        self.exporter = ResultExporter(out_dir)
        self.qa = build_matcher()
        self.students = []

    def run_pipeline(self):
        """执行完整分析流水线，返回汇总文本（同时保存到文件）"""
        lines = []
        add = lambda s="": lines.append(s)

        add("=" * 62)
        add("学生成绩智能分析与预测系统 —— 运行报告")
        add("=" * 62)

        # 1. 数据输入
        self.students = self.reader.read()
        add("[1] 数据输入：读取 {} 条学生记录（文件：{}）".format(
            len(self.students), os.path.basename(self.reader.path)))

        # 2. 数据清洗（复用实验1策略）
        self.cleaner = DataCleaner(self.students)
        cleaned, log = self.cleaner.clean()
        add("[2] 数据清洗：")
        for line in log:
            add("    " + line)

        # 3. 数据分析（复用实验1统计/排序、实验2查找）
        self.analyzer = DataAnalyzer(cleaned)
        desc = self.analyzer.describe()
        add("[3] 数据分析：期末成绩统计（共{}条）".format(desc["样本数"]))
        add("    均值={:.2f}  中位数={:.2f}  标准差={:.2f}".format(
            desc["均值"], desc["中位数"], desc["标准差"]))
        add("    最大值={:.1f}  最小值={:.1f}".format(desc["最大值"], desc["最小值"]))
        top = self.analyzer.top_students(5)
        add("    期末成绩前 5 名（快速排序）：")
        for rank, s in enumerate(top, 1):
            add("      第{}名：{} {}  {:.1f} 分".format(rank, s.stu_id, s.name, s.final))
        hit = self.analyzer.find_score("S010")
        if hit:
            s, idx, cnt = hit
            add("    二分查找：学号 S010 期末成绩 {:.1f}，在升序序列第 {} 位，比较 {} 次"
                .format(s.final, idx + 1, cnt))

        # 4. 成绩预测（手写线性回归 + 梯度下降）
        samples = [(s.hours, s.regular) for s in cleaned]
        targets = [s.final for s in cleaned]
        self.predictor = ScorePredictor()
        info = self.predictor.train(samples, targets)
        add("[4] 成绩预测（线性回归 + 梯度下降）：")
        add("    训练样本 {} 条，测试样本 {} 条".format(info["训练样本数"], info["测试样本数"]))
        # 标准化空间的权重还原为真实量纲：每 +1 单位特征，期末成绩变化 w_real 分
        w1_real = self.predictor.w[0] * self.predictor.y_std / self.predictor.x_std[0]
        w2_real = self.predictor.w[1] * self.predictor.y_std / self.predictor.x_std[1]
        add("    还原量纲后：学习时长每 +1 小时 -> 期末成绩 +{:.2f} 分；".format(w1_real))
        add("                平时成绩每 +1 分 -> 期末成绩 +{:.2f} 分".format(w2_real))
        add("    最终损失 MSE={:.4f}（标准化目标）  {}".format(
            info["最终损失"], "收敛于第 {} 轮".format(info["收敛轮次"])
            if isinstance(info["收敛轮次"], int) else info["收敛轮次"]))
        add("    测试集评价：MAE={:.2f} 分  R²={:.3f}".format(info["MAE"], info["R2"]))
        demo = self.predictor.predict(10, 85)
        add("    示例预测：学习时长 10 小时/周、平时成绩 85 -> 期末成绩约 {:.1f} 分".format(demo))

        # 5. 结果保存与可视化
        self.exporter.export_cleaned(cleaned)
        preds_all = [self.predictor.predict(s.hours, s.regular) for s in cleaned]
        self.exporter.export_predictions(cleaned, preds_all)
        fig1 = self.exporter.plot_loss(self.predictor.loss_history,
                                       self.predictor.converge_epoch,
                                       filename=os.path.join(SHOT_DIR, "fig2_loss.png"))
        fig2 = self.exporter.plot_scatter(cleaned, preds_all,
                                          filename=os.path.join(SHOT_DIR, "fig3_scatter.png"))
        add("[5] 结果输出：清洗后数据、预测结果 CSV 与图表已保存至 运行数据/ 运行截图/")
        add("    图表：{}".format(", ".join(os.path.basename(p) for p in (fig1, fig2))))
        add("=" * 62)
        add("流水线执行完毕，进入问答界面（输入\"帮助\"查看可提问主题，输入\"退出\"结束）")

        self.exporter.export_report(lines)
        return "\n".join(lines)

    def ask(self, question):
        """对外提供的问答接口（便于单元测试）"""
        return self.qa.match(question)


def main():
    data_path = os.path.join(DATA_DIR, "student_scores.csv")
    system = ScoreAnalysisSystem(data_path, DATA_DIR)
    print(system.run_pipeline())

    # 问答演示：自动模拟 3 个提问（代替手工输入，便于截图与测试）
    print()
    print("-" * 62)
    for q in ["系统如何预测成绩？", "什么是梯度下降？", "本系统如何使用？"]:
        print("问：{}".format(q))
        print("答：{}".format(system.ask(q)))
        print()


if __name__ == "__main__":
    main()
