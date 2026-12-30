from train import neural

if __name__ == "__main__":
    for steps, seed in [(24, 42), (48, 42), (96, 123), (96, 2026)]:
        neural("GRU", seed, steps, True)
