"""改变 GRU 输入序列长度或随机种子，分别复核预测误差。"""

from train import neural

if __name__ == "__main__":
    for steps, seed in [(24, 42), (48, 42), (96, 123), (96, 2026)]:
        neural("GRU", seed, steps, True)
