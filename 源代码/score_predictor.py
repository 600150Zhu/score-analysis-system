# -*- coding: utf-8 -*-
"""
score_predictor.py —— 核心功能模块：期末成绩预测（手写线性回归 + 梯度下降）
模型：y = w1*x1 + w2*x2 + b
  x1 = 学习时长（小时/周），x2 = 平时成绩，y = 期末成绩
训练：批量梯度下降，最小化均方误差 MSE。特征与目标均先做标准化（两特征量纲差异大、
目标分数量纲大，标准化后梯度下降收敛更快更稳定），预测时再还原为真实分数。
损失随轮次下降，与实验2训练日志的收敛判断思路一致：
  连续 5 轮损失变化量 <= converge_tol 即判定收敛，提前停止训练。
"""
import math


class ScorePredictor:
    """线性回归成绩预测器"""

    def __init__(self, lr=0.05, epochs=200, converge_tol=0.0001):
        self.lr = lr                # 学习率
        self.epochs = epochs        # 最大训练轮数
        self.converge_tol = converge_tol
        self.w = [0.0, 0.0]         # 权重 [w1, w2]
        self.b = 0.0                # 偏置
        self.loss_history = []      # 列表：每轮训练损失，供绘制损失曲线与收敛判断
        self.converge_epoch = None  # 收敛轮次

    # ---------- 特征标准化：两特征量纲差异大（小时 vs 分），标准化后训练更稳定 ----------
    @staticmethod
    def _fit_scaler(samples):
        n = len(samples)
        mean = [sum(s[i] for s in samples) / n for i in range(2)]
        std = [math.sqrt(sum((s[i] - mean[i]) ** 2 for s in samples) / n) for i in range(2)]
        return mean, std

    def train(self, samples, targets):
        """
        samples: [(学习时长, 平时成绩), ...]  targets: [期末成绩, ...]
        按 8:2 拆分训练集/测试集，训练并在测试集上评估。
        """
        n = len(samples)
        split = int(n * 0.8)
        train_x, train_y = samples[:split], targets[:split]
        test_x, test_y = samples[split:], targets[split:]

        self.x_mean, self.x_std = self._fit_scaler(train_x)
        norm = [[(s[0] - self.x_mean[0]) / self.x_std[0],
                 (s[1] - self.x_mean[1]) / self.x_std[1]] for s in train_x]

        # 目标值同样标准化：期末成绩量纲大（约 50~100），不标准化时偏置 b 收敛极慢
        m2 = len(norm)
        self.y_mean = sum(train_y) / m2
        self.y_std = math.sqrt(sum((y - self.y_mean) ** 2 for y in train_y) / m2)
        norm_y = [(y - self.y_mean) / self.y_std for y in train_y]

        for epoch in range(1, self.epochs + 1):
            # 前向：计算当前参数下训练集的预测值与 MSE 损失（标准化目标）
            preds = [self.w[0] * x[0] + self.w[1] * x[1] + self.b for x in norm]
            loss = sum((p - y) ** 2 for p, y in zip(preds, norm_y)) / m2
            self.loss_history.append(loss)

            # 反向：对 w1、w2、b 求梯度并沿负梯度方向更新
            gw = [0.0, 0.0]
            gb = 0.0
            for x, p, y in zip(norm, preds, norm_y):
                err = p - y
                gw[0] += err * x[0]
                gw[1] += err * x[1]
                gb += err
            self.w[0] -= self.lr * 2 * gw[0] / m2
            self.w[1] -= self.lr * 2 * gw[1] / m2
            self.b -= self.lr * 2 * gb / m2

            # 收敛判断（复用实验2思路：连续 5 轮变化量 <= 阈值）
            if epoch >= 5 and self.converge_epoch is None:
                seg = self.loss_history[-5:]
                if all(seg[i] - seg[i + 1] <= self.converge_tol for i in range(4)):
                    self.converge_epoch = epoch

        metrics = self.evaluate(test_x, test_y)
        return {"训练样本数": m2, "测试样本数": len(test_x),
                "最终损失": self.loss_history[-1],
                "收敛轮次": self.converge_epoch or "未收敛（达到最大轮数）",
                **metrics}

    def predict(self, hours, regular):
        """预测一名学生的期末成绩（内部做与训练一致的标准化，输出时还原为真实分数）"""
        x1 = (hours - self.x_mean[0]) / self.x_std[0]
        x2 = (regular - self.x_mean[1]) / self.x_std[1]
        return (self.w[0] * x1 + self.w[1] * x2 + self.b) * self.y_std + self.y_mean

    def evaluate(self, test_x, test_y):
        """在测试集上计算 MAE（平均绝对误差）与 R²（决定系数）"""
        preds = [self.predict(x[0], x[1]) for x in test_x]
        mae = sum(abs(p - y) for p, y in zip(preds, test_y)) / len(preds)
        y_mean = sum(test_y) / len(test_y)
        ss_res = sum((y - p) ** 2 for p, y in zip(preds, test_y))
        ss_tot = sum((y - y_mean) ** 2 for y in test_y)
        r2 = 1 - ss_res / ss_tot if ss_tot else 0.0
        return {"MAE": mae, "R2": r2}


if __name__ == "__main__":
    # 简单自测：构造线性关系明显的样本
    samples = [(h, r) for h, r in zip([i * 0.5 + 3 for i in range(40)],
                                      [60 + i for i in range(40)])]
    targets = [0.5 * s[1] + 3 * s[0] + 10 for s in samples]
    p = ScorePredictor()
    print(p.train(samples, targets))
    print("预测(学习时长=8, 平时=85) ->", round(p.predict(8, 85), 2))
