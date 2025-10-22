# Copyright 2025
# Torchrun-friendly Geneval generator using VLMEval's model registry.
import os, json, argparse, time
from typing import Any, Dict, List, Optional
from PIL import Image
from vlmeval.config import supported_VLM

# -------------------------- Utilities --------------------------

def parse_kv_list(kv_list):
    out = {}
    for kv in kv_list or []:
        if '=' not in kv:
            continue
        k, v = kv.split('=', 1)
        vv = v
        try:
            vv = json.loads(v)
        except Exception:
            if v.lower() in ('true','false'):
                vv = (v.lower() == 'true')
            else:
                try:
                    vv = int(v)
                except:
                    try:
                        vv = float(v)
                    except:
                        pass
        out[k] = vv
    return out

def load_metadata_list(path: str):
    items = []
    if path.endswith(".jsonl"):
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line=line.strip()
                if not line:
                    continue
                items.append(json.loads(line))
    else:
        with open(path, "r", encoding="utf-8") as f:
            obj = json.load(f)
        if isinstance(obj, list):
            items = obj
        else:
            raise ValueError("metadata must be a list for .json file")
    return items

def ensure_dir(p):
    os.makedirs(p, exist_ok=True)
    return p

def save_image(img, out_path: str):
    if isinstance(img, Image.Image):
        img.save(out_path)
    elif isinstance(img, (bytes, bytearray)):
        from io import BytesIO
        Image.open(BytesIO(img)).save(out_path)
    elif isinstance(img, str) and os.path.exists(img):
        import shutil
        shutil.copyfile(img, out_path)
    else:
        try:
            import base64, io
            Image.open(io.BytesIO(base64.b64decode(img))).save(out_path)
        except Exception as e:
            raise TypeError(f"Unsupported generated image type: {type(img)}")

def split_indices(total_indices: List[int], n_parts: int) -> List[List[int]]:
    """Contiguous sharding: [0..M) -> n_parts chunks as even as possible."""
    if n_parts <= 1:
        return [total_indices]
    M = len(total_indices)
    base = M // n_parts
    rem  = M %  n_parts
    chunks = []
    start = 0
    for i in range(n_parts):
        sz = base + (1 if i < rem else 0)
        end = start + sz
        chunks.append(total_indices[start:end])
        start = end
    return chunks

def build_model(model_key: str, model_args_json: str, model_kv_list: List[str]):
    ctor_kwargs = {}
    try:
        ctor_kwargs = json.loads(model_args_json) if model_args_json else {}
    except Exception as e:
        raise ValueError(f"Invalid --model-args JSON: {e}")
    ctor_kwargs.update(parse_kv_list(model_kv_list))
    if model_key not in supported_VLM:
        raise KeyError(f"Unknown model '{model_key}'. Available keys len={len(supported_VLM)}")
    model_ctor = supported_VLM[model_key]
    return model_ctor(**ctor_kwargs) if callable(model_ctor) else model_ctor

# -------------------------- Distributed helpers --------------------------

def init_distributed(dist_backend: Optional[str] = None):
    """Initialize torch.distributed if run by torchrun; otherwise return rank=0, world_size=1."""
    try:
        import torch
        import torch.distributed as dist
    except Exception:
        # Torch not available; fall back to single-process CPU
        return 0, 1, 0, None, None

    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))

    dist_env = ("RANK" in os.environ) and ("WORLD_SIZE" in os.environ)
    if not dist_env or world_size == 1:
        # Single process (python script.py ... or torchrun with nproc_per_node=1)
        device = None
        backend = None
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank if local_rank < torch.cuda.device_count() else 0)
        return 0, 1, 0, backend, device

    backend = dist_backend or ("nccl" if torch.cuda.is_available() else "gloo")
    dist.init_process_group(backend=backend, init_method="env://", rank=rank, world_size=world_size)

    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)

    return rank, world_size, local_rank, backend, torch.device(f"cuda:{local_rank}") if torch.cuda.is_available() else torch.device("cpu")

def dist_barrier():
    try:
        import torch.distributed as dist
        if dist.is_available() and dist.is_initialized():
            dist.barrier()
    except Exception:
        pass

def dist_destroy():
    try:
        import torch.distributed as dist
        if dist.is_available() and dist.is_initialized():
            dist.destroy_process_group()
    except Exception:
        pass

# -------------------------- Main worker logic --------------------------

def run_worker(rank: int, world_size: int, local_rank: int, args):
    # Resolve metadata path
    if args.metadata is None:
        args.metadata = os.path.join("vlmeval", "dataset", "geneval", "evaluation_metadata.jsonl")

    # Load once
    items = load_metadata_list(args.metadata)
    N = len(items)
    s = args.start
    e = N if args.end < 0 else min(args.end, N)
    assert 0 <= s <= e <= N, f"Invalid range: start={s}, end={e}, N={N}"

    # Global index space & shard by rank
    total_indices = list(range(s, e))
    shards = split_indices(total_indices, world_size)
    my_indices = shards[rank] if world_size > 1 else total_indices

    # IO roots
    out_root = ensure_dir(os.path.join(args.output_root, "images"))
    # rank-0 ensures root exists (others are safe due to exist_ok=True)
    if rank == 0:
        ensure_dir(out_root)

    # Build model AFTER device set
    model = build_model(args.model, args.model_args, args.model_kv)

    def rprint(*msg, **kw):
        print(f"[R{rank}/{world_size} L{local_rank}]",
              *msg, **kw, flush=True)

    rprint(f"Assigned {len(my_indices)} / {len(total_indices)} prompts. Saving to: {out_root}")

    # Generate
    for idx in my_indices:
        meta = items[idx]
        prompt = meta.get("prompt", "")
        rprint(f"idx={idx} prompt={prompt!r}")

        samp_dir = ensure_dir(os.path.join(out_root, f"{idx}", "samples"))
        meta_path = os.path.join(out_root, f"{idx}", "metadata.jsonl")
        if not os.path.exists(meta_path):
            with open(meta_path, "w", encoding="utf-8") as f:
                f.write(json.dumps(meta, ensure_ascii=False) + "\n")

        existing = [p for p in os.listdir(samp_dir) if p.endswith(".png")]
        if len(existing) >= args.num:
            rprint(f"idx={idx} skip (already {len(existing)} files).")
            continue

        msgs = [dict(type='text', value=prompt)]
        try:
            img_list = model.generate_inner(
                msgs, num=args.num, resolution=args.resolution, dataset="GENEVAL"
            )
        except Exception as e:
            rprint(f"idx={idx} generation failed: {e}")
            continue

        sample_count = 0
        for sample in img_list:
            out_path = os.path.join(samp_dir, f"{sample_count:05}.png")
            try:
                if isinstance(sample, Image.Image):
                    box = sample.getbbox()
                    sample = sample.crop(box) if box else sample
                    sample.save(out_path)
                else:
                    save_image(sample, out_path)
                sample_count += 1
            except Exception as e:
                rprint(f"idx={idx} save failed: {e}")

        if args.sleep > 0:
            time.sleep(args.sleep)

        rprint(f"idx={idx} -> {sample_count} imgs")

# -------------------------- Entry --------------------------

def main():
    parser = argparse.ArgumentParser(description="Torchrun-based image generation for Geneval (distributed-friendly)")
    parser.add_argument("--model", type=str, required=True, help="Model name as in vlmeval.config.supported_VLM")
    parser.add_argument("--model-args", type=str, default="{}", help="JSON string for constructor kwargs")
    parser.add_argument("--model-kv", nargs="*", type=str, default=[], help="Extra k=v pairs augmenting --model-args")

    parser.add_argument("--metadata", type=str, default=None, help="Path to evaluation_metadata.jsonl")
    parser.add_argument("--output-root", type=str, required=True, help="Root folder where images/<id>/samples/*.png will be written")

    # Generation controls
    parser.add_argument("--num-images", type=int, default=1, help="(Kept for compatibility; not used if --num is set)")
    parser.add_argument("--num", type=int, default=4, help="number of generation of pictures for one prompt")
    parser.add_argument("--resolution", type=int, default=1024, help="resolution of the generated picture")
    parser.add_argument("--sleep", type=float, default=0.0, help="Sleep seconds between prompts (optional)")

    # Range
    parser.add_argument("--start", type=int, default=0, help="Start index (inclusive)")
    parser.add_argument("--end", type=int, default=-1, help="End index (exclusive), -1 means to the end")

    # Distributed options
    parser.add_argument("--dist-backend", type=str, default=None, help="Override torch.distributed backend (nccl/gloo)")
    # Deprecated/ignored (for back-compat)
    parser.add_argument("--gpus", type=str, default=None, help="(ignored under torchrun)")
    parser.add_argument("--workers", type=int, default=None, help="(ignored under torchrun)")

    args = parser.parse_args()

    if args.gpus or args.workers:
        print("[Info] --gpus/--workers are ignored in torchrun mode; use torchrun --nproc_per_node instead.", flush=True)

    rank, world_size, local_rank, backend, device = init_distributed(args.dist_backend)
    try:
        run_worker(rank, world_size, local_rank, args)
        dist_barrier()
        if rank == 0:
            print(f"Done. Images saved to: {os.path.join(args.output_root, 'images')}", flush=True)
    finally:
        dist_destroy()

if __name__ == "__main__":
    main()
