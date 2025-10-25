# -*- coding: utf-8 -*-
import time
import subprocess
import yaml
import re
import os
import sys
from pathlib import Path
from watchdog.events import FileSystemEventHandler
from watchdog.observers.polling import PollingObserver  # 轮询观察者

# ======= 配置 =======
# EXP = "train_qwendit_unify_stage1"
# EXP = "train_qwendit_unify_interleave_stage1p5"
# EXP = "train_qwendit_unify_interleave_debug_purevqa"
EXP = "train_qwendit_unify_interleave_debug_vqa"
CKPT_DIR = Path("/pfs/mgq/github/UnifyDiT/outputs/ckpts/" + EXP)   # 监控的 ckpt 根目录
CKPT_SUFFIX = ".pth"
CFG_FILE = Path("/pfs/lichenyi/station/VLMEval/config/unify_8b_generation.json")
UND_CFG_FILE = Path("/pfs/lichenyi/station/VLMEval/config/unify_8b_understand_1.json")
LOG_DIR = Path("logs/" + EXP)
GENEVAL_BASE="/pfs/lichenyi/station/VLMEval/outputs/geneval/UnifyModelEval"

STARTUP_LIMIT = 4  # 启动时只评测最新 N 个迭代；0 表示不评历史

# 文件/目录稳定性检测
STABLE_CHECK_INTERVAL = 0.5  # s
STABLE_CHECK_ROUNDS = 4      # 连续多少次不变视为稳定（目录会统计 shard 数量+总大小+最新 mtime）

# 运行参数
MASTER_PORT = 12080
NPROC = 4
PASS_ITER = True  # 是否把迭代号传给 run.py（--ckpt-iter）

LOG_DIR.mkdir(parents=True, exist_ok=True)

_last_digits_pat = re.compile(r"(\d+)")
evaluated_iters = set()   # 已评测的迭代号
running_iters = set()     # 正在评测（防抖）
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
    # 强制 Python 子进程无缓冲 stdout（经 torchrun 也会生效到 worker）
    env["PYTHONUNBUFFERED"] = "1"

    with open(log_fp, "a", encoding="utf-8") as lf:
        header = f"\n===== [{ts}] START {prefix} =====\n$ " + " ".join(map(str, cmd)) + "\n"
        lf.write(header)
        lf.flush()

        # 使用文本模式、行缓冲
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
            # 终端打印
            log_print(f"[{time.strftime('%H:%M:%S')}] {prefix} | {line}")
            # 日志写入
            lf.write(line + "\n")
        rc = proc.wait()
        tail = f"===== [{time.strftime('%Y-%m-%d %H:%M:%S')}] END {prefix} (rc={rc}) =====\n"
        lf.write(tail)
        lf.flush()
    return rc


def find_iter_dir(p: Path) -> Path | None:
    """
    从任意路径 p 向上找，直到找到形如 CKPT_DIR/<iter>/... 的迭代目录。
    仅当该目录的父亲正是 CKPT_DIR 且目录名是纯数字时返回，否则 None。
    """
    for anc in [p] + list(p.parents):
        if anc.parent == CKPT_DIR and anc.is_dir() and anc.name.isdigit():
            return anc
    return None


def extract_iter_from_any(p: Path) -> int:
    """
    优先从父级数字目录提取迭代号；否则退化到文件/目录名中的“最后一段数字”。
    """
    iterd = find_iter_dir(p)
    if iterd is not None:
        return int(iterd.name)

    stem = (p.stem if p.is_file() else p.name)
    if stem.isdigit():
        return int(stem)
    m = _last_digits_pat.findall(stem)
    return int(m[-1]) if m else -1


def list_ckpts_sorted() -> list[Path]:
    """
    仅支持 FSDP 目录结构：CKPT_DIR/<iter>/ 下包含若干 shard .pth。
    返回按 (iter数字, 最新文件mtime, 目录名) 排序的“迭代目录”列表。
    """
    entries = []
    for d in CKPT_DIR.iterdir():
        if d.is_dir() and d.name.isdigit():
            try:
                latest_mtime = max(f.stat().st_mtime for f in d.glob("**/*") if f.is_file())
            except ValueError:
                latest_mtime = d.stat().st_mtime
            entries.append((int(d.name), latest_mtime, d))
    entries.sort(key=lambda x: (x[0], x[1], x[2].name))
    return [e[2] for e in entries]


def wait_file_stable(path: Path) -> bool:
    """轮询确认单个文件大小稳定，避免半写入"""
    try:
        last = -1
        stable = 0
        while stable < STABLE_CHECK_ROUNDS:
            cur = path.stat().st_size
            if cur == last:
                stable += 1
            else:
                stable = 0
                last = cur
            time.sleep(STABLE_CHECK_INTERVAL)
        return True
    except FileNotFoundError:
        return False


def snapshot_iter_dir(d: Path) -> tuple[int, int, float]:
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
            # 轻量进度提示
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


def run_eval_for(target: Path):
    """
    对“一个迭代”触发评测。target 可以是该迭代目录或其中任意文件路径。
    - 去重/防抖以 iter 为单位
    - 先做目录稳定性判断（FSDP case）
    - 评测过程的子进程输出会实时打印到终端
    """
    iterd = find_iter_dir(target) if target.is_file() else target
    if iterd is None or not iterd.exists():
        log_print(f"[WARN] 未找到有效迭代目录：{target}")
        return

    it = int(iterd.name) if iterd.name.isdigit() else extract_iter_from_any(iterd)
    if it < 0:
        log_print(f"[WARN] 解析迭代号失败：{iterd}")
        return
    if it in evaluated_iters or it in running_iters:
        return

    log_print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] 检查迭代目录稳定性：{iterd}")
    running_iters.add(it)
    try:
        if not wait_iter_dir_stable(iterd):
            log_print(f"[WARN] 目录不稳定/消失：{iterd}")
            running_iters.discard(it)
            return

        ts = time.strftime("%Y-%m-%d %H:%M:%S")
        log_print(f"[{ts}] 开始评测：iter={it} @ {iterd}")

        # 如需写入动态 ckpt_path，可启用
        # write_yaml_ckpt(iterd)

        iter_arg = ["--ckpt-iter", str(it)] if PASS_ITER else []
        log_fp = LOG_DIR / f"eval_{it:010d}.log"

        ret1 = None
        ret2 = None

        PAD = f"{it:010d}"
        IMAGE_ROOT_PATH=f"/pfs/lichenyi/station/VLMEval/outputs/dpg/UnifyModelEval/{EXP}/{PAD}/generation"
        IMAGE_ROOT=f"/pfs/lichenyi/station/VLMEval/outputs/dpg/UnifyModelEval/{EXP}/{PAD}/outputs.txt"
        if False:
            # 生成（generation）评测
            cmd = [
                "/pfs/lichenyi/miniconda3/envs/unified/bin/torchrun",
                "--master_port", str(MASTER_PORT),
                "--nproc-per-node", str(NPROC),
                "run.py",
                "--config", str(CFG_FILE),
                "--ckpt-dir", str(CKPT_DIR),
                *iter_arg
            ]
            ret1 = tee_subprocess(cmd, log_fp, prefix=f"GEN@{it}")
            cmd1 = [
                "/pfs/lichenyi/miniconda3/envs/bagel/bin/python",
                "/pfs/lichenyi/station/VLMEval/scripts/merge_dpg.py",
                "--root", IMAGE_ROOT_PATH,
            ]

            ret1_1 = tee_subprocess(cmd1, log_fp, prefix=f"GEN@{it}")

            cmd2 = [
                "/pfs/lichenyi/miniconda3/envs/dpg/bin/torchrun",
                "--nproc-per-node", str(NPROC),
                "/pfs/lichenyi/ELLA/dpg_bench/compute_dpg_bench.py",
                "--image-root-path", str(IMAGE_ROOT_PATH),
                "--res-path", str(IMAGE_ROOT),   
            ]
            
            ret1_2 = tee_subprocess(cmd2, log_fp, prefix=f"GEN@{it}")

            OUTPUT_DIR=f"{GENEVAL_BASE}/{EXP}/{PAD}"

            cmd3 = [
                "bash", "scripts/run_geneval_eval.sh",
                "--gpus", str(NPROC),
                "--output-dir", OUTPUT_DIR,
            ]

            ret1_3 = tee_subprocess(cmd3, log_fp, prefix=f"GEN@{it}")
        
        if True :
            # 理解（understand）评测
            cmd3 = [
                "/pfs/lichenyi/miniconda3/envs/unified/bin/torchrun",
                "--master_port", str(MASTER_PORT),
                "--nproc-per-node", str(NPROC),
                "run.py",
                "--config", str(UND_CFG_FILE),
                "--ckpt-dir", str(CKPT_DIR),
                "--reuse",
                *iter_arg
            ]
            ret2 = tee_subprocess(cmd3, log_fp, prefix=f"UND@{it}")

        log_print(f"[{time.strftime('%H:%M:%S')}] 结束评测 iter={it}，返回码 gen={ret1}, und={ret2}")
        evaluated_iters.add(it)

    finally:
        running_iters.discard(it)


class Handler(FileSystemEventHandler):
    """
    递归监听 CKPT_DIR 下 *.pth 写入/修改/移动事件；
    每次事件将路径提升到“迭代目录”级别做一次防抖评测。
    """
    def on_created(self, event):
        self._maybe_eval(Path(event.src_path))
    def on_modified(self, event):
        self._maybe_eval(Path(event.src_path))
    def on_moved(self, event):
        self._maybe_eval(Path(event.dest_path))

    def _maybe_eval(self, p: Path):
        # 只关心 .pth 文件；其他忽略
        if p.is_file() and p.suffix == CKPT_SUFFIX:
            iterd = find_iter_dir(p)
            if iterd is not None:
                run_eval_for(iterd)


def main():
    # 启动即扫描目录：只评测“最新 N 个”，更老的标记为已处理
    all_iters = list_ckpts_sorted()
    latest = all_iters[-STARTUP_LIMIT:] if STARTUP_LIMIT > 0 else []
    for old in set(all_iters) - set(latest):
        if old.name.isdigit():
            evaluated_iters.add(int(old.name))

    log_print(f"启动扫描：共 {len(all_iters)} 个迭代目录，准备评测最新 {len(latest)} 个。")
    for d in latest:
        run_eval_for(d)

    # 之后持续监听（递归！兼容 NFS/并行文件系统）
    observer = PollingObserver(timeout=1.0)
    observer.schedule(Handler(), str(CKPT_DIR), recursive=True)  # 关键：递归
    observer.start()
    log_print(f"正在监听 {CKPT_DIR}/**/*{CKPT_SUFFIX}（PollingObserver, recursive）... Ctrl+C 退出。")
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        observer.stop()
    observer.join()


if __name__ == "__main__":
    main()
