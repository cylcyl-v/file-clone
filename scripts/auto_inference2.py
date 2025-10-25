# -*- coding: utf-8 -*-
import time
import subprocess
import yaml
import re
import os
import sys
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional, Tuple, List
from watchdog.events import FileSystemEventHandler
from watchdog.observers.polling import PollingObserver  # 轮询观察者

# ======= 公共配置（与原逻辑一致）=======
# 同时支持两个（或一个）实验；如只需一个，保留其中一个字符串即可
#    "train_qwendit_unify_interleave_debug_purevqa",
EXP_LIST = [
    # "train_qwendit_unify_interleave_debug_largeasp"
    "train_qwendit_unify_interleave_debug_largeasp_ct"
]

CKPT_ROOT = Path("/pfs/mgq/github/UnifyDiT/outputs/ckpts")  # 根目录不变
CKPT_SUFFIX = ".pth"

CFG_FILE = Path("/pfs/lichenyi/station/VLMEval/config/unify_8b_generation.json")
UND_CFG_FILE = Path("/pfs/lichenyi/station/VLMEval/config/unify_8b_understand_1_high.json")
GENEVAL_BASE = "/pfs/lichenyi/station/VLMEval/outputs/geneval/UnifyModelEval"

STARTUP_LIMIT = 1  # 启动时只评测最新 N 个迭代；0 表示不评历史

# 文件/目录稳定性检测
STABLE_CHECK_INTERVAL = 0.5  # s
STABLE_CHECK_ROUNDS = 4      # 连续多少次不变视为稳定

# 运行参数
MASTER_PORT = 12080
NPROC = 4
PASS_ITER = True  # 是否把迭代号传给 run.py（--ckpt-iter）

_last_digits_pat = re.compile(r"(\d+)")
# =====================


def log_print(msg: str):
    print(msg, flush=True)


def tee_subprocess(cmd, log_fp: Path, prefix: str):
    """
    以行缓冲方式实时把子进程输出同时打印到终端和写入日志文件。
    返回进程退出码。
    """
    ts = time.strftime('%Y-%m-%d %H:%M:%S')
    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"  # 强制子进程无缓冲 stdout

    log_fp.parent.mkdir(parents=True, exist_ok=True)
    with open(log_fp, "a", encoding="utf-8") as lf:
        header = f"\n===== [{ts}] START {prefix} =====\n$ " + " ".join(map(str, cmd)) + "\n"
        lf.write(header)
        lf.flush()

        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=env
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            line = line.rstrip("\n")
            log_print(f"[{time.strftime('%H:%M:%S')}] {prefix} | {line}")
            lf.write(line + "\n")
        rc = proc.wait()
        tail = f"===== [{time.strftime('%Y-%m-%d %H:%M:%S')}] END {prefix} (rc={rc}) =====\n"
        lf.write(tail)
        lf.flush()
    return rc


@dataclass
class EvalContext:
    exp: str
    ckpt_dir: Path
    log_dir: Path
    evaluated_iters: set = field(default_factory=set)
    running_iters: set = field(default_factory=set)

    def __post_init__(self):
        self.log_dir.mkdir(parents=True, exist_ok=True)


# ======= 与“目录/迭代”相关的工具函数（参数化 ctx）=======
def find_iter_dir(ctx: EvalContext, p: Path) -> Optional[Path]:
    """
    从任意路径 p 向上找，直到找到形如 CKPT_DIR/<iter>/... 的迭代目录。
    仅当该目录的父亲正是 CKPT_DIR 且目录名是纯数字时返回，否则 None。
    """
    for anc in [p] + list(p.parents):
        if anc.parent == ctx.ckpt_dir and anc.is_dir() and anc.name.isdigit():
            return anc
    return None


def extract_iter_from_any(ctx: EvalContext, p: Path) -> int:
    """
    优先从父级数字目录提取迭代号；否则退化到文件/目录名中的“最后一段数字”。
    """
    iterd = find_iter_dir(ctx, p)
    if iterd is not None:
        return int(iterd.name)

    stem = (p.stem if p.is_file() else p.name)
    if stem.isdigit():
        return int(stem)
    m = _last_digits_pat.findall(stem)
    return int(m[-1]) if m else -1


def list_ckpts_sorted(ctx: EvalContext) -> List[Path]:
    """
    仅支持 FSDP 目录结构：CKPT_DIR/<iter>/ 下包含若干 shard .pth。
    返回按 (iter数字, 最新文件mtime, 目录名) 排序的“迭代目录”列表。
    """
    entries = []
    if not ctx.ckpt_dir.exists():
        return []
    for d in ctx.ckpt_dir.iterdir():
        if d.is_dir() and d.name.isdigit():
            try:
                latest_mtime = max(f.stat().st_mtime for f in d.glob("**/*") if f.is_file())
            except ValueError:
                latest_mtime = d.stat().st_mtime
            entries.append((int(d.name), latest_mtime, d))
    entries.sort(key=lambda x: (x[0], x[1], x[2].name))
    return [e[2] for e in entries]


def snapshot_iter_dir(d: Path) -> Tuple[int, int, float]:
    """
    对迭代目录 d 做快照：(pth文件数量，总大小，最新mtime)
    """
    files = [f for f in d.glob("**/*") if f.is_file() and f.suffix == CKPT_SUFFIX]
    count = len(files)
    total = sum(f.stat().st_size for f in files) if files else 0
    latest_mtime = max((f.stat().st_mtime for f in files), default=d.stat().st_mtime)
    return count, total, latest_mtime


def wait_iter_dir_stable(d: Path) -> bool:
    """
    迭代目录整体稳定性：在若干轮中 (count, total_size, latest_mtime) 都不变。
    """
    last = None
    stable = 0
    log_print(f"[{time.strftime('%H:%M:%S')}] 正在等待目录稳定：{d}")
    while stable < STABLE_CHECK_ROUNDS:
        cur = snapshot_iter_dir(d)
        if cur == last:
            stable += 1
            print(".", end="", flush=True)
        else:
            stable = 0
            last = cur
            print("|", end="", flush=True)
        time.sleep(STABLE_CHECK_INTERVAL)
    print("", flush=True)
    log_print(f"[{time.strftime('%H:%M:%S')}] 目录稳定通过：{d}")
    return True


def write_yaml_ckpt(path: Path):
    """把当前评测的 ckpt 路径写入配置文件（覆盖 ckpt_path 字段）"""
    cfg_text = CFG_FILE.read_text(encoding="utf-8")
    cfg = yaml.safe_load(cfg_text) if cfg_text.strip() else {}
    cfg["ckpt_path"] = str(path)
    CFG_FILE.write_text(yaml.dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")


def run_eval_for(ctx: EvalContext, target: Path):
    """
    对“一个迭代”触发评测。target 可以是该迭代目录或其中任意文件路径。
    - 去重/防抖以 iter 为单位
    - 先做目录稳定性判断（FSDP case）
    - 评测过程的子进程输出会实时打印到终端
    """
    iterd = find_iter_dir(ctx, target) if target.is_file() else target
    if iterd is None or not iterd.exists():
        log_print(f"[WARN] 未找到有效迭代目录：{target}")
        return

    it = int(iterd.name) if iterd.name.isdigit() else extract_iter_from_any(ctx, iterd)
    if it < 0:
        log_print(f"[WARN] 解析迭代号失败：{iterd}")
        return
    if it in ctx.evaluated_iters or it in ctx.running_iters:
        return

    log_print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] ({ctx.exp}) 检查迭代目录稳定性：{iterd}")
    ctx.running_iters.add(it)
    try:
        if not wait_iter_dir_stable(iterd):
            log_print(f"[WARN] 目录不稳定/消失：{iterd}")
            ctx.running_iters.discard(it)
            return

        ts = time.strftime("%Y-%m-%d %H:%M:%S")
        log_print(f"[{ts}] ({ctx.exp}) 开始评测：iter={it} @ {iterd}")

        # 如需写入动态 ckpt_path，可启用
        # write_yaml_ckpt(iterd)

        iter_arg = ["--ckpt-iter", str(it)] if PASS_ITER else []
        log_fp = ctx.log_dir / f"eval_{it:010d}.log"

        ret1 = None
        ret2 = None

        PAD = f"{it:010d}"
        IMAGE_ROOT_PATH = f"/pfs/lichenyi/station/VLMEval/outputs/dpg/UnifyModelEval/{ctx.exp}/{PAD}/generation"
        IMAGE_ROOT = f"/pfs/lichenyi/station/VLMEval/outputs/dpg/UnifyModelEval/{ctx.exp}/{PAD}/outputs.txt"

        # ============ 可选：生成（generation）评测（与原逻辑一致，默认关闭） ============
        if False:
            cmd = [
                "/pfs/lichenyi/miniconda3/envs/unified/bin/torchrun",
                "--master_port", str(MASTER_PORT),
                "--nproc-per-node", str(NPROC),
                "run.py",
                "--config", str(CFG_FILE),
                "--ckpt-dir", str(ctx.ckpt_dir),
                *iter_arg
            ]
            ret1 = tee_subprocess(cmd, log_fp, prefix=f"{ctx.exp}:GEN@{it}")

            cmd1 = [
                "/pfs/lichenyi/miniconda3/envs/bagel/bin/python",
                "/pfs/lichenyi/station/VLMEval/scripts/merge_dpg.py",
                "--root", IMAGE_ROOT_PATH,
            ]
            ret1_1 = tee_subprocess(cmd1, log_fp, prefix=f"{ctx.exp}:GEN@{it}")

            cmd2 = [
                "/pfs/lichenyi/miniconda3/envs/dpg/bin/torchrun",
                "--nproc-per-node", str(NPROC),
                "/pfs/lichenyi/ELLA/dpg_bench/compute_dpg_bench.py",
                "--image-root-path", str(IMAGE_ROOT_PATH),
                "--res-path", str(IMAGE_ROOT),
            ]
            ret1_2 = tee_subprocess(cmd2, log_fp, prefix=f"{ctx.exp}:GEN@{it}")

            OUTPUT_DIR = f"{GENEVAL_BASE}/{ctx.exp}/{PAD}"
            cmd3 = [
                "bash", "scripts/run_geneval_eval.sh",
                "--gpus", str(NPROC),
                "--output-dir", OUTPUT_DIR,
            ]
            ret1_3 = tee_subprocess(cmd3, log_fp, prefix=f"{ctx.exp}:GEN@{it}")

        # ============ 理解（understand）评测（与原逻辑一致，默认开启） ============
        if it % 1000 == 0 or it == 25000:
            cmd3 = [
                "/pfs/lichenyi/miniconda3/envs/unified/bin/torchrun",
                "--master_port", str(MASTER_PORT),
                "--nproc-per-node", str(NPROC),
                "run.py",
                "--config", str(UND_CFG_FILE),
                "--ckpt-dir", str(ctx.ckpt_dir),
                "--reuse",
                *iter_arg
            ]
            ret2 = tee_subprocess(cmd3, log_fp, prefix=f"{ctx.exp}:UND@{it}")

        log_print(f"[{time.strftime('%H:%M:%S')}] ({ctx.exp}) 结束评测 iter={it}，返回码 gen={ret1}, und={ret2}")
        ctx.evaluated_iters.add(it)

    finally:
        ctx.running_iters.discard(it)


class Handler(FileSystemEventHandler):
    """
    递归监听 CKPT_DIR 下 *.pth 写入/修改/移动事件；
    每次事件将路径提升到“迭代目录”级别做一次防抖评测。
    """
    def __init__(self, ctx: EvalContext):
        super().__init__()
        self.ctx = ctx

    def on_created(self, event):
        self._maybe_eval(Path(event.src_path))

    def on_modified(self, event):
        self._maybe_eval(Path(event.src_path))

    def on_moved(self, event):
        self._maybe_eval(Path(event.dest_path))

    def _maybe_eval(self, p: Path):
        # 只关心 .pth 文件；其他忽略
        try:
            is_file = p.is_file()
        except Exception:
            # 某些并行文件系统移动中的临时路径可能报错，直接忽略
            return

        if is_file and p.suffix == CKPT_SUFFIX:
            iterd = find_iter_dir(self.ctx, p)
            if iterd is not None:
                run_eval_for(self.ctx, iterd)


def startup_scan(ctx: EvalContext):
    # 启动即扫描目录：只评测“最新 N 个”，更老的标记为已处理
    all_iters = list_ckpts_sorted(ctx)
    latest = all_iters[-STARTUP_LIMIT:] if STARTUP_LIMIT > 0 else []
    for old in set(all_iters) - set(latest):
        if old.name.isdigit():
            ctx.evaluated_iters.add(int(old.name))

    log_print(f"({ctx.exp}) 启动扫描：共 {len(all_iters)} 个迭代目录，准备评测最新 {len(latest)} 个。")
    for d in latest:
        run_eval_for(ctx, d)


def main():
    # 为每个 EXP 构造独立上下文、独立监听器
    contexts: List[EvalContext] = []
    observers: List[PollingObserver] = []

    for exp in EXP_LIST:
        ckpt_dir = CKPT_ROOT / exp
        log_dir = Path("logs") / exp
        ctx = EvalContext(exp=exp, ckpt_dir=ckpt_dir, log_dir=log_dir)
        contexts.append(ctx)

    # 启动扫描
    for ctx in contexts:
        startup_scan(ctx)

    # 分别启动监听（递归，兼容 NFS/并行文件系统）
    for ctx in contexts:
        observer = PollingObserver(timeout=1.0)
        handler = Handler(ctx)
        observer.schedule(handler, str(ctx.ckpt_dir), recursive=True)
        observer.start()
        observers.append(observer)
        log_print(f"({ctx.exp}) 正在监听 {ctx.ckpt_dir}/**/*{CKPT_SUFFIX}（PollingObserver, recursive）... Ctrl+C 退出。")

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        for ob in observers:
            ob.stop()
    for ob in observers:
        ob.join()


if __name__ == "__main__":
    main()
