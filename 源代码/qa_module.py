# -*- coding: utf-8 -*-
"""
qa_module.py —— 智能问答模块（复用实验3 人工智能基础问答系统 的倒排索引匹配方案）
QAMatcher：
  - 知识库字典：问题 -> 答案
  - 关键词集合：每个问题的核心关键词（自动去重）
  - 倒排索引：关键词 -> 问题列表，先定位候选再按交集最大匹配
知识库内容扩充为"本系统使用 + AI 基础知识"两类，方便用户在使用系统时获得帮助。
"""


class QAMatcher:
    """基于关键词倒排索引的检索式问答匹配器"""

    def __init__(self, knowledge):
        """knowledge: 字典 问题 -> (答案, 关键词集合)"""
        self.kb = {}                                  # 字典：问题 -> 答案
        self.keys = {}                                # 字典：问题 -> 关键词集合
        self.index = {}                               # 倒排索引：关键词 -> [问题, ...]
        for q, (ans, kws) in knowledge.items():
            self.kb[q] = ans
            self.keys[q] = set(kws)
            for kw in kws:
                self.index.setdefault(kw.lower(), []).append(q)
        self.all_keys = set(self.index)               # 全部关键词（集合自动去重）

    def extract_keywords(self, question):
        """提取用户问题中命中的关键词（统一小写比较，解决实验3遇到的大小写问题）"""
        q = question.lower()
        return {kw for kw in self.all_keys if kw in q}

    def match(self, question):
        """
        返回匹配度最高问题的答案；无命中时返回提示语。
        改进（相对实验3的"交集个数最大"）：按 IDF 加权打分——
        只出现在少数问题中的区分性关键词（如"预测""使用"）权重更高，
        避免"系统""如何"这类通用词造成打平；候选集排序后严格取最大值，结果可复现。
        """
        kws = self.extract_keywords(question)
        if not kws:
            return "抱歉，未找到相关答案，请尝试其他问题（输入\"帮助\"查看可提问的主题）。"
        candidates = set()
        for kw in kws:
            candidates.update(self.index.get(kw, []))
        best_q, best = None, -1.0
        q_chars = set(question.replace("？", "").replace("?", ""))
        for p in sorted(candidates):
            # IDF 加权：只出现在少数问题中的区分性关键词权重更高
            score = sum(1.0 / len(self.index[kw]) for kw in (kws & self.keys[p]))
            # 字符级相似度兜底：同分时优先选择与用户提问字面更接近的问题（保证结果确定）
            p_chars = set(p.replace("？", ""))
            score += 0.01 * (len(q_chars & p_chars) / len(p_chars) if p_chars else 0)
            if score > best:
                best_q, best = p, score
        return self.kb[best_q] if best_q else "抱歉，未找到相关答案，请尝试其他问题。"


# 知识库：问题 -> (答案, 关键词集合)
KNOWLEDGE = {
    "本系统如何使用？": (
        "运行 main.py 即可启动系统：自动完成数据读取、清洗、统计分析、成绩预测，"
        "随后进入问答界面，输入问题回车获得回答，输入\"退出\"结束。",
        {"系统", "使用", "如何", "运行", "帮助"}),
    "系统如何预测成绩？": (
        "系统采用线性回归模型，以学习时长和平时成绩为特征，用梯度下降训练参数，"
        "最小化均方误差后对新学生的期末成绩进行预测。",
        {"预测", "成绩", "线性回归", "模型"}),
    "系统做了哪些数据清洗？": (
        "清洗分两步：先删除学习时长或平时成绩缺失的记录，再把学习时长超出"
        "均值±2倍标准差的异常值替换为均值。",
        {"清洗", "数据", "缺失值", "异常值"}),
    "什么是人工智能？": (
        "人工智能（AI）是让机器模拟人类智能的技术，包括学习、推理、感知和决策等能力。",
        {"人工智能", "ai", "定义"}),
    "什么是线性回归？": (
        "线性回归假设目标值与特征之间存在线性关系，通过拟合权重使预测误差最小，"
        "是最基础的回归模型。",
        {"线性回归", "回归", "模型"}),
    "什么是梯度下降？": (
        "梯度下降沿损失函数梯度的反方向逐步更新参数，使损失不断减小，"
        "是训练机器学习模型最常用的优化方法。",
        {"梯度下降", "优化", "损失"}),
    "什么是过拟合？": (
        "过拟合指模型在训练集上表现很好但在新数据上表现很差，"
        "可通过增加数据、正则化、早停等方法缓解。",
        {"过拟合", "泛化", "正则化"}),
    "什么是损失函数？": (
        "损失函数衡量预测值与真实值的差距，本系统使用均方误差 MSE 作为损失函数。",
        {"损失函数", "损失", "mse"}),
    "什么是准确率？": (
        "准确率是分类任务中预测正确样本占总样本的比例；回归任务常用 MAE、R² 评价。",
        {"准确率", "评价", "指标", "mae"}),
}


def build_matcher():
    """构造默认知识库的问答匹配器"""
    return QAMatcher(KNOWLEDGE)


if __name__ == "__main__":
    m = build_matcher()
    for q in ["系统如何预测成绩？", "什么是梯度下降？", "今天天气怎么样？"]:
        print("问：", q)
        print("答：", m.match(q))
