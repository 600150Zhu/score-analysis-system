# -*- coding: utf-8 -*-
"""make_screenshots.py —— 把 main.py 与单元测试的真实控制台输出渲染为终端风格截图 PNG"""
import os
import sys
import subprocess

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

BASE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(BASE, "..", "源代码")
SHOT = os.path.join(BASE, "..", "运行截图")
os.makedirs(SHOT, exist_ok=True)

os.environ.setdefault("MPLCONFIGDIR", os.path.join(SRC, ".mplconfig"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["axes.unicode_minus"] = False


def render_console(text, out_path, title="Windows PowerShell —— python main.py", fs=10.5):
    """把控制台文本渲染为深色终端风格 PNG"""
    lines = text.split("\n")
    n = len(lines)
    wmax = max((len(l) for l in lines), default=40)
    # 粗略宽度：CJK 记 2，ASCII 记 1
    def disp_w(s):
        return sum(2 if ord(c) > 127 else 1 for c in s)
    wmax = max(disp_w(l) for l in lines) + 4
    fig_w = min(max(wmax * 0.115, 9.5), 15)
    line_h = fs * 1.38 / 72.0          # 每行实际高度（英寸）
    fig_h = n * line_h + 0.9           # 高度必须按行数×行高计算，否则文本会溢出画布
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=150)
    fig.patch.set_facecolor("#0C0C0C")
    ax = fig.add_axes([0.012, 0.012, 0.976, 0.94])
    ax.set_facecolor("#0C0C0C")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.text(0.004, 0.995, title, color="#CCCCCC", fontsize=fs * 0.82,
            family="Microsoft YaHei", va="top", ha="left",
            bbox=dict(facecolor="#2D2D2D", edgecolor="none",
                      boxstyle="square,pad=0.35"))
    body = "\n".join(lines)
    ax.text(0.008, 0.955, body, color="#E6E6E6", fontsize=fs,
            family=["Consolas", "Microsoft YaHei"], va="top", ha="left",
            linespacing=1.38)
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)
    print("已生成：", out_path)


def run(cmd, cwd):
    """运行命令并捕获输出（UTF-8）"""
    r = subprocess.run(cmd, cwd=cwd, capture_output=True, shell=True,
                       encoding="utf-8", errors="replace",
                       env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    return (r.stdout or "") + (r.stderr or "")

# 1) main.py 运行截图
out_main = run("python main.py", SRC)
open(os.path.join(BASE, "..", "运行数据", "console_output.txt"), "w", encoding="utf-8").write(out_main)
render_console(out_main.rstrip(), os.path.join(SHOT, "fig1_console.png"))

# 2) 单元测试截图
out_test = run("python test_system.py", os.path.join(BASE, "..", "单元测试"))
render_console(out_test.rstrip(), os.path.join(SHOT, "fig4_tests.png"),
               title="Windows PowerShell —— python test_system.py（单元测试）", fs=10)
# 3) 核心代码截图：抽取梯度下降训练循环（score_predictor.py 第 39~90 行）
code_path = os.path.join(SRC, "score_predictor.py")
with open(code_path, "r", encoding="utf-8") as f:
    code_lines = f.read().split("\n")
snippet = "\n".join(code_lines[38:88])
render_console(snippet.rstrip(), os.path.join(SHOT, "fig0_code.png"),
               title="VS Code —— score_predictor.py（梯度下降核心代码）", fs=10)

print("完成")
