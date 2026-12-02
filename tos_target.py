"""
給定盤面 + 目前點數 + 目標點數 → 推薦「最快達標」（期望步數最少）的刪除位置
============================================================================
計分：每消除一顆 10 點，包含自己選擇刪掉的那顆 → 一步得 10 × (1 + 連鎖消除數)
步數：每刪一顆算一步；超過目標也算達標，超過的部分沒有價值。

狀態 = (盤面 s, 還差幾顆 n)，n = ceil((目標 - 目前) / 10)

    T(s, n) = 0                                         (n <= 0)
    T(s, n) = min_a E[ 1 + T(s', n - 1 - r) ]           (r = 連鎖消除數)

  - n 很小時：自動變成「盡快湊到剛好夠」，不會為了以後整理盤面
  - n 很大時：自動接近長期平均最佳策略
  - 每步至少拿 1 顆，n 一定變小 → T(·, n) 只依賴更小的 n，不會循環

T(s, n) 對 n = 1..K 各用一組 n-tuple 權重（盤面特徵與 tos_advisor 相同）。
n > K 時用 T(s, K) + (n - K) / g，g = 長期平均每步拿到的顆數（1 + ρ）。

建議時（advise、網頁）會再往後多算一步（deep_steps），補上局部特徵看不到的組合。

訓練時「選動作」和「估目標值」用不同的亂數樣本，
否則 min 會挑到運氣好的樣本，讓 T 系統性偏低、過度輕視還差的點數。

用法：
  python3 tos_target.py train --minutes 10
  python3 tos_target.py eval                                   # 各種差距下，和貪婪、長期策略比較步數
  python3 tos_target.py advise board.txt --points 350 --goal 500
"""
import argparse
import json
import math
import os
import random
import sys
import time
from multiprocessing import Pool

from tos_advisor import DEFAULT_MODEL, ValueNet, best_action, delete_with_color, parse_board
from tos_solver import N, C, CELLS, drop, find_matches, new_board, settle, step

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_TARGET_MODEL = os.path.join(HERE, "tos_target.json")
POINTS_PER_ORB = 10
WORKERS = max(1, (os.cpu_count() or 2) - 2)


def orbs_needed(points, goal):
    """還差幾顆（無條件進位）；已達標則為 0"""
    return max(0, -((points - goal) // POINTS_PER_ORB))


class TargetNet:
    def __init__(self, K, g):
        self.net = ValueNet()          # 只借用特徵，不用它的權重
        self.K, self.g = K, g
        self.W = [None] + [[0.0] * self.net.size for _ in range(K)]   # W[n]，n = 1..K

    def value(self, b, n):
        """T(s, n)：還差 n 顆時，期望還要幾步"""
        if n <= 0:
            return 0.0
        if n == 1:
            return 1.0                 # 隨便刪一顆就達標
        if n <= self.K:
            return self.net._V(b, self.W[n])
        return self.net._V(b, self.W[self.K]) + (n - self.K) / self.g

    def save(self, path, meta=None):
        with open(path, "w") as f:
            json.dump({"N": N, "C": C, "K": self.K, "g": self.g, "meta": meta or {},
                       "W": [[round(x, 5) for x in w] for w in self.W[1:]]}, f, separators=(",", ":"))

    @classmethod
    def load(cls, path):
        with open(path) as f:
            d = json.load(f)
        t = cls(d["K"], d["g"])
        if d["N"] != N or d["C"] != C or len(d["W"]) != t.K or any(len(w) != t.net.size for w in d["W"]):
            raise ValueError("達標模型檔與目前 N/C 設定不符，請重新訓練")
        t.W = [None] + d["W"]
        return t, d.get("meta", {})


# =====================================================================
# 決策
# =====================================================================
def eval_action(b, a, n, tnet, rng, chain_samples):
    """
    回傳 (期望總步數（含這一步）, 該步期望連鎖消除數, 這一步就達標的機率)
    頂端補的第一顆精確列舉，連鎖後的補珠用抽樣。
    """
    t = imm = win = 0.0
    for color in range(C):
        bb = b[:]
        delete_with_color(bb, a, color)
        m = find_matches(bb)
        if not m:
            t += tnet.value(bb, n - 1)
            win += n <= 1
            continue
        for _ in range(chain_samples):
            b2 = bb[:]
            drop(b2, m, rng)
            r = len(m) + settle(b2, rng)
            t += tnet.value(b2, n - 1 - r) / chain_samples
            imm += r / chain_samples
            win += (n <= 1 + r) / chain_samples
    return 1.0 + t / C, imm / C, win / C


def evaluate_actions(b, n, tnet, rng, chain_samples=1):
    """25 格各自的 (期望總步數, 期望連鎖數, 達標機率)"""
    return [eval_action(b, a, n, tnet, rng, chain_samples) for a in range(CELLS)]


def rank_actions(ev):
    """期望步數少的在前；同樣快時（例如只差 1 顆）選期望消除較多的"""
    return sorted(range(CELLS), key=lambda a: (round(ev[a][0], 9), -ev[a][1]))


def best_target_action(b, n, tnet, rng, chain_samples=1):
    return rank_actions(evaluate_actions(b, n, tnet, rng, chain_samples))[0]


def _best_next(b, n, tnet, rng):
    """min_a Q(s, a)；選動作和估值用獨立樣本，避免樂觀偏差"""
    if n <= 1:
        return float(n == 1)
    a = best_target_action(b, n, tnet, rng)
    return eval_action(b, a, n, tnet, rng, 4)[0]


def deep_steps(b, a, n, tnet, rng, chain_samples=8):
    """
    往後多算一步的期望總步數：刪 a 後，對每個結果盤面實際找出最好的下一步。
    n-tuple 只看局部區塊，會漏掉「這步鋪好、下步一次引爆」的組合；多算一步可以補上。
    """
    tot = 0.0
    for color in range(C):
        bb = b[:]
        delete_with_color(bb, a, color)
        m = find_matches(bb)
        if not m:
            tot += _best_next(bb, n - 1, tnet, rng)
            continue
        for _ in range(chain_samples):
            b2 = bb[:]
            drop(b2, m, rng)
            r = len(m) + settle(b2, rng)
            tot += _best_next(b2, n - 1 - r, tnet, rng) / chain_samples
    return 1.0 + tot / C


def analyze_actions(b, n, tnet, rng, chain_samples=64):
    """給人看的建議：步數往後多算一步，得分與達標率用較多樣本（約 1 秒）"""
    ev = evaluate_actions(b, n, tnet, rng, chain_samples)
    if n <= 1:
        return ev
    return [(deep_steps(b, a, n, tnet, rng), imm, win) for a, (_, imm, win) in enumerate(ev)]


def best_deep_action(b, n, tnet, rng, top=10, chain_samples=4):
    """實戰模擬用的較快版本：只對初步排名前 top 名多算一步"""
    order = rank_actions(evaluate_actions(b, n, tnet, rng, 4))
    if n <= 1:
        return order[0]
    return min(order[:top], key=lambda a: deep_steps(b, a, n, tnet, rng, chain_samples))


# =====================================================================
# 訓練：worker 自我對弈產生 (n, features, target)，主程序做 SGD
# =====================================================================
_TNET = _RNG = _STATE = None


def _worker_init(K, g, seed):
    global _TNET, _RNG
    _TNET = TargetNet(K, g)
    _RNG = random.Random(seed * 1000003 + os.getpid())


def _worker_play(args):
    global _STATE
    W, steps = args
    tnet, rng = _TNET, _RNG
    tnet.W = W
    b, n = _STATE or (new_board(rng), 0)
    out = []
    for _ in range(steps):
        if n <= 1:                     # 開新的一局：一部分用全新盤面，其餘沿用上一局結束的盤面
            if rng.random() < 0.3:
                b = new_board(rng)
            n = rng.randint(2, tnet.K + 10)
        a = best_target_action(b, n, tnet, rng)
        if n <= tnet.K:
            target, _, _ = eval_action(b, a, n, tnet, rng, 2)   # 獨立樣本，避免 min 的樂觀偏差
            out.append((n, tnet.net.features(b), target))
        n -= 1 + step(b, a, rng)
    _STATE = (b, n)
    return out


def train(args):
    if args.resume and os.path.exists(args.model):
        tnet, meta = TargetNet.load(args.model)
        total0 = meta.get("samples", 0)
        print(f"接續訓練 {args.model}（K={tnet.K}）")
    else:
        # 初始值：T(s, n) ≈ (n - V(s)) / g + 常數；n 越小，長期價值 V 的影響越小
        vnet, rho, _ = ValueNet.load(args.value_model)
        tnet, total0 = TargetNet(args.levels, 1 + rho), 0
        rng = random.Random(args.seed)
        vmean = sum(vnet.value(new_board(rng)) for _ in range(2000)) / 2000
        for n in range(1, tnet.K + 1):
            w = min(1.0, n / 20) / tnet.g
            bias = (n / tnet.g + 0.5 + w * vmean) / vnet.n_terms
            tnet.W[n] = [bias - w * x for x in vnet.W]
    W, terms = tnet.W, tnet.net.n_terms
    print(f"n = 1..{tnet.K}，每層 {tnet.net.size} 個權重，workers={args.workers}")
    count = [0] * (tnet.K + 1)
    total, start, last = 0, time.time(), time.time()
    err2, cnt = 0.0, 0
    with Pool(args.workers, initializer=_worker_init, initargs=(tnet.K, tnet.g, args.seed)) as pool:
        while (elapsed := time.time() - start) < args.minutes * 60:
            lr = args.alpha * max(0.02, 1 - elapsed / (args.minutes * 60))
            for out in pool.map(_worker_play, [(W, args.chunk)] * args.workers):
                for n, feats, target in out:
                    Wn = W[n]
                    delta = target - sum([Wn[f] for f in feats])
                    d = lr * delta / terms
                    for f in feats:
                        Wn[f] += d
                    count[n] += 1
                    total += 1
                    err2 += delta * delta
                    cnt += 1
            if time.time() - last > 15:
                last = time.time()
                print(f"  樣本 {total:8d}（每層最少 {min(count[2:])}）  RMSE={math.sqrt(err2 / cnt):.3f}  "
                      f"剩 {max(0, args.minutes - (last - start) / 60):.1f} 分", flush=True)
                err2, cnt = 0.0, 0
    tnet.save(args.model, {"samples": total0 + total})
    print(f"完成：{total} 樣本，已存到 {args.model}")


# =====================================================================
# 評估：從隨機盤面出發，各策略平均幾步達標
# =====================================================================
_EVAL = {}


def _eval_init(model, value_model):
    _EVAL["target"] = _EVAL["deep"] = TargetNet.load(model)[0]
    _EVAL["long"] = ValueNet.load(value_model)[0]
    _EVAL["greedy"] = ValueNet()       # 權重全 0 = 純貪婪


def _mean_se(xs):
    mu = sum(xs) / len(xs)
    return mu, math.sqrt(sum((x - mu) ** 2 for x in xs) / max(1, len(xs) - 1) / len(xs))


def _eval_worker(args):
    """回傳 (實際步數, 模型在開局時預測的步數)"""
    name, n, seed, kind = args
    if kind == "system":               # 作業系統的密碼學亂數（不可重現）
        env = policy = random.SystemRandom()
    else:                              # Mersenne Twister；遊戲和決策分開，各策略的起始盤面相同
        env, policy = random.Random(seed), random.Random(f"policy-{seed}")
    b, t = new_board(env), 0
    net = _EVAL[name]
    pred = _EVAL["target"].value(b, n)
    while n > 0:
        if name == "deep":
            a = best_deep_action(b, n, net, policy)
        elif name == "target":
            a = best_target_action(b, n, net, policy)
        else:
            a = best_action(b, net, policy)[0]
        n -= 1 + step(b, a, env)
        t += 1
    return t, pred


def evaluate(args):
    names = ["greedy", "long", "target"] + (["deep"] if args.deep else [])
    print(f"平均達標步數，越少越好（每格 {args.games} 局，亂數 = {args.rng}，± 為 95% 誤差）")
    print("  還差點數" + "".join(f"{x:>14s}" for x in names)
          + "   target-greedy     target-long   模型預測-實際" + ("   deep-target" if args.deep else ""))
    with Pool(args.workers, initializer=_eval_init, initargs=(args.model, args.value_model)) as pool:
        for pts in (int(x) for x in args.gaps.split(",")):
            n = orbs_needed(0, pts)
            res = {}
            for name in names:
                jobs = [(name, n, args.seed + k, args.rng) for k in range(args.games)]
                res[name] = pool.map(_eval_worker, jobs, chunksize=16)
            steps = {x: [t for t, _ in res[x]] for x in names}
            out = f"  {pts:8d}" + "".join(f"{_mean_se(steps[x])[0]:14.3f}" for x in names)
            # 第 k 局的起始盤面相同（mt），用成對差距計算誤差
            diffs = [[x - y for x, y in zip(steps["target"], steps[o])] for o in ("greedy", "long")]
            diffs.append([pred - t for t, pred in res["target"]])
            if args.deep:
                diffs.append([x - y for x, y in zip(steps["deep"], steps["target"])])
            for d in diffs:
                mu, se = _mean_se(d)
                out += f"  {mu:+.3f}±{1.96 * se:.3f}"
            print(out, flush=True)


# =====================================================================
# 單一盤面的蒙地卡羅驗證：真的玩到達標，數步數
# =====================================================================
_ROLLOUT_CACHE = {}


def _rollout_worker(args):
    """先刪 a，之後照（不多算一步的）達標策略玩。回傳 (步數, 是否玩滿 horizon 還沒達標而用模型估尾端)"""
    b0, a, n, seed, horizon, model = args
    if model not in _ROLLOUT_CACHE:
        _ROLLOUT_CACHE[model] = TargetNet.load(model)[0]
    tnet = _ROLLOUT_CACHE[model]
    env, policy = random.Random(seed), random.Random(f"policy-{seed}")
    b, t = b0[:], 0
    while True:
        n -= 1 + step(b, a, env)
        t += 1
        if n <= 0:
            return t, False
        if t >= horizon:
            return t + tnet.value(b, n), True
        a = best_target_action(b, n, tnet, policy)


def rollout_verify(b, cand, n, model, rollouts=1000, horizon=40, seed=1, pool=None, workers=None):
    """
    每個候選各模擬 rollouts 局；候選之間共用亂數種子，差距用成對標準誤。
    回傳 (依平均步數排序的結果, 有多少比例的局沒玩完而用模型估尾端)
    """
    jobs = [(b, a, n, seed * 1000003 + k, horizon, model) for a in cand for k in range(rollouts)]
    if pool is None:
        with Pool(workers or WORKERS) as p:
            res = p.map(_rollout_worker, jobs, chunksize=8)
    else:
        res = pool.map(_rollout_worker, jobs, chunksize=8)
    acc = {a: [t for t, _ in res[i * rollouts:(i + 1) * rollouts]] for i, a in enumerate(cand)}
    order = sorted(cand, key=lambda a: sum(acc[a]))
    lead, out = acc[order[0]], []
    for a in order:
        mu, se = _mean_se(acc[a])
        diff, dse = _mean_se([x - y for x, y in zip(acc[a], lead)])
        out.append({"a": a, "mean": mu, "mean_se": se, "diff": diff, "se": None if a == order[0] else dse})
    return out, sum(cut for _, cut in res) / len(res)


# =====================================================================
# 建議
# =====================================================================
def advise(args):
    if args.board:
        text = args.board
    elif args.file:
        with open(args.file, encoding="utf-8") as f:
            text = f.read()
    else:
        text = sys.stdin.read()
    b, rows = parse_board(text)
    n = orbs_needed(args.points, args.goal)
    if n == 0:
        print("已經達標，不需要再刪。")
        return
    if find_matches(b):
        print("注意：輸入盤面本身已有三連（遊戲中應已被消除），照樣計算。")
    tnet, _ = TargetNet.load(args.model)
    ev = analyze_actions(b, n, tnet, random.Random(args.seed), args.samples)
    order = rank_actions(ev)
    best = ev[order[0]][0]
    print(f"目前 {args.points} → 目標 {args.goal}：還差 {args.goal - args.points} 點 = {n} 顆（含自己刪的）")
    print("\n盤面：")
    for r in rows:
        print("   " + " ".join(r))
    print(f"\n★ 建議刪 ({order[0] // N + 1},{order[0] % N + 1})，預計約 {best:.2f} 步達標\n")
    print("  名次  位置   預計步數   比最佳多   這步期望得分   這步就達標")
    for k, a in enumerate(order[: args.top]):
        t, imm, win = ev[a]
        print(f"  {k + 1:>3d}   ({a // N + 1},{a % N + 1})  {t:8.2f}  {t - best:8.2f}"
              f"  {POINTS_PER_ORB * (1 + imm):11.1f}  {100 * win:10.1f}%")
    if args.verify:
        cand = order[: args.verify_top]
        print(f"\n蒙地卡羅驗證：前 {len(cand)} 名各玩 {args.rollouts} 局到達標 ...")
        t0 = time.time()
        res, cut = rollout_verify(b, cand, n, args.model, args.rollouts, args.horizon, args.seed, workers=args.workers)
        print(f"  名次  位置   模型預計   模擬平均（±標準誤）   與第一差（±成對標準誤）   ({time.time() - t0:.0f}s)")
        for k, x in enumerate(res):
            a = x["a"]
            d = "" if x["se"] is None else f"{x['diff']:+.3f} ± {x['se']:.3f}"
            print(f"  {k + 1:>3d}   ({a // N + 1},{a % N + 1})  {ev[a][0]:8.2f}   {x['mean']:8.3f} ± {x['mean_se']:.3f}       {d}")
        print("  （差距小於約 2 倍標準誤時，還分不出哪個比較快；可增加 --rollouts）")
        if cut:
            print(f"  （{100 * cut:.0f}% 的局玩滿 {args.horizon} 步仍未達標，剩餘步數用模型估計）")


def main():
    p = argparse.ArgumentParser(description="TOS 最快達標顧問")
    sub = p.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("train", help="訓練達標步數模型（需要已訓練好的 tos_value.json 當起點）")
    t.add_argument("--minutes", type=float, default=10)
    t.add_argument("--levels", type=int, default=40, help="K：還差 1..K 顆各學一組權重")
    t.add_argument("--workers", type=int, default=WORKERS)
    t.add_argument("--chunk", type=int, default=200, help="每個 worker 每輪的步數")
    t.add_argument("--alpha", type=float, default=0.15)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--resume", action="store_true")

    e = sub.add_parser("eval", help="比較各策略的平均達標步數")
    e.add_argument("--gaps", default="40,60,80,100,150,200,300,600,1200", help="還差的點數，逗號分隔")
    e.add_argument("--games", type=int, default=5000, help="每種差距、每個策略各玩幾局")
    e.add_argument("--deep", action="store_true", help="加測「多算一步」的策略（advise 與網頁用的做法，慢很多）")
    e.add_argument("--rng", choices=["mt", "system"], default="mt",
                   help="mt = Mersenne Twister（可重現）；system = 作業系統亂數（不可重現）")
    e.add_argument("--workers", type=int, default=WORKERS)
    e.add_argument("--seed", type=int, default=12345)

    a = sub.add_parser("advise", help="給盤面和點數，輸出最快達標的動作")
    a.add_argument("file", nargs="?", help="盤面檔（不給則讀 --board 或 stdin）")
    a.add_argument("--board", help='例如 "12345/23451/34512/45123/51234"')
    a.add_argument("--points", type=int, required=True, help="目前點數")
    a.add_argument("--goal", type=int, required=True, help="目標點數")
    a.add_argument("--samples", type=int, default=64, help="連鎖補珠的抽樣次數")
    a.add_argument("--top", type=int, default=8)
    a.add_argument("--verify", action="store_true", help="對前幾名做蒙地卡羅驗證")
    a.add_argument("--verify-top", type=int, default=5)
    a.add_argument("--rollouts", type=int, default=1000)
    a.add_argument("--horizon", type=int, default=40, help="每局最多模擬幾步，之後用模型估計")
    a.add_argument("--workers", type=int, default=WORKERS)
    a.add_argument("--seed", type=int, default=1)

    for q in (t, e, a):
        q.add_argument("--model", default=DEFAULT_TARGET_MODEL)
    for q in (t, e):
        q.add_argument("--value-model", default=DEFAULT_MODEL, help="長期價值模型")

    args = p.parse_args()
    {"train": train, "eval": evaluate, "advise": advise}[args.cmd](args)


if __name__ == "__main__":
    main()
