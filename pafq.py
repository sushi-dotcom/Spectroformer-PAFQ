"""
pafq.py - Phase-Aware Frequency Query (PAFQ) for Spectroformer (WACV 2024)

Place this file in the root of the official repo (next to model_without_CA.py).
The released checkpoints/best.pth is a pickled model_without_CA.mymodel.

Novelty (vs. released MDTA in model_without_CA.py / Final_model_AGSSF.py):
  1. Full-spectrum FDFP: the original uses fft(x).real (= FFT of the even part of x,
     i.e. phase discarded). PAFQ edits log-amplitude only and keeps the phase exactly.
  2. The frequency query is actually used: A = attn + g * (attnf - attn), with a
     per-head gate g initialised to 0 (released code computes attnf but outputs attn @ vf).
  With g = 0 and zero-init amplitude conv, PAFQ == released model at step 0.

Usage (from repo root):
  python pafq.py --variant baseline --ckpt <ckpt.pth> --test_dir uw_data/test --eval_only
  python pafq.py --variant pafq     --ckpt <ckpt.pth> --test_dir uw_data/test --eval_only   # must match baseline
  python pafq.py --variant pafq --ckpt <ckpt.pth> --train_dir uw_data/train \
                 --test_dir uw_data/test --out runs/pafq --steps 3000
"""
import argparse, glob, math, os, random, time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from PIL import Image
from pytorch_msssim import ssim
from torch.utils.data import DataLoader, Dataset


# ----------------------------------------------------------------- novelty ---
class PhaseAwareFDFP(nn.Module):
    """Frequency-domain feature processor that corrects amplitude, preserves phase."""

    def __init__(self, c):
        super().__init__()
        self.amp = nn.Sequential(
            nn.Conv2d(c, c, 1, bias=False), nn.GELU(), nn.Conv2d(c, c, 1, bias=False)
        )
        nn.init.zeros_(self.amp[2].weight)  # identity at init: output == x

    def forward(self, x):
        # Phase is kept exactly by scaling X with a real, positive factor s = |X'|/|X|.
        # Avoids torch.angle / complex abs, whose gradients are undefined at |X| = 0.
        # log|X| of a real signal is Hermitian-symmetric and a 1x1 conv is pointwise in
        # frequency, so s is Hermitian-symmetric and the inverse FFT is exactly real.
        dt = x.dtype
        with torch.autocast(device_type=x.device.type, enabled=False):
            X = torch.fft.fft2(x.float(), norm="ortho")
            amp = torch.sqrt(X.real ** 2 + X.imag ** 2 + 1e-12)
            log_a = torch.log1p(amp)
            amp_new = torch.expm1(log_a + self.amp(log_a)).clamp_min(0)  # multiplicative
            y = torch.fft.ifft2(X * (amp_new / amp), norm="ortho").real
        return y.to(dt)


class MDTA_PAFQ(nn.Module):
    """Drop-in for MDTA. Keeps the original parameter names so checkpoints load."""

    def __init__(self, channels, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(1, num_heads, 1, 1))
        self.qkv = nn.Conv2d(channels, channels * 3, 1, bias=False)
        self.qkv_conv = nn.Conv2d(channels * 3, channels * 3, 3, padding=1,
                                  groups=channels * 3, bias=False)
        self.project_out = nn.Conv2d(channels, channels, 1, bias=False)
        self.kv = nn.Conv2d(channels, channels * 2, 1, bias=False)
        self.kv_conv = nn.Conv2d(channels * 2, channels * 2, 3, padding=1,
                                 groups=channels * 2, bias=False)
        self.project_outf = nn.Conv2d(channels, channels, 1, bias=False)
        # new
        self.fdfp = PhaseAwareFDFP(channels)
        self.gate = nn.Parameter(torch.zeros(1, num_heads, 1, 1))

    def _h(self, t, b, h, w):
        return t.reshape(b, self.num_heads, -1, h * w)

    def forward(self, x):
        b, c, h, w = x.shape
        # stage 1: spatial Q, K, V (unchanged)
        q, k, v = (self._h(t, b, h, w) for t in self.qkv_conv(self.qkv(x)).chunk(3, 1))
        q, k = F.normalize(q, dim=-1), F.normalize(k, dim=-1)
        attn = torch.softmax(q @ k.transpose(-2, -1) * self.temperature, dim=-1)
        out = self.project_out((attn @ v).reshape(b, -1, h, w))
        # stage 2: phase-aware frequency query vs. spatial keys of stage-1 output
        kf, vf = (self._h(t, b, h, w) for t in self.kv_conv(self.kv(out)).chunk(2, 1))
        qf = F.normalize(self._h(self.fdfp(x), b, h, w), dim=-1)
        kf = F.normalize(kf, dim=-1)
        attnf = torch.softmax(qf @ kf.transpose(-2, -1) * self.temperature, dim=-1)
        A = attn + self.gate * (attnf - attn)  # gate = 0 -> released behaviour
        return self.project_outf((A @ vf).reshape(b, -1, h, w))


# ------------------------------------------------------------------- model ---
def build_model(variant, arch="model_without_CA"):
    # The released checkpoints/best.pth was pickled from model_without_CA.py
    # (MDTA + hybrid upsampling, no SSFB). Use --arch Final_model_AGSSF only when
    # training from scratch with the SSFB-enabled file.
    import importlib
    M = importlib.import_module(arch)

    orig = M.MDTA
    if variant == "pafq":
        M.MDTA = MDTA_PAFQ  # TransformerBlock resolves MDTA at construction time
    try:
        model = M.mymodel()
    finally:
        M.MDTA = orig
    return model


def load_weights(model, path):
    obj = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(obj, nn.Module):
        sd = obj.state_dict()
    elif isinstance(obj, dict) and "model" in obj:
        sd = obj["model"]
    elif isinstance(obj, dict) and "state_dict" in obj:
        sd = obj["state_dict"]
    else:
        sd = obj
    sd = {k.replace("module.", "", 1): v for k, v in sd.items()}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print(f"[load] missing={len(missing)} (expect only fdfp/gate for pafq) "
          f"unexpected={len(unexpected)} (expect only q1X1_* for pafq)")
    if missing:
        print("  e.g. missing:", missing[:4])
    if unexpected:
        print("  e.g. unexpected:", unexpected[:4])


def to_net(x, norm):
    return x * 2 - 1 if norm == "pm1" else x


def from_net(y, norm):
    return (y + 1) / 2 if norm == "pm1" else y


# -------------------------------------------------------------------- data ---
class Pairs(Dataset):
    """root/a = degraded inputs, root/b = references (same filenames)."""

    def __init__(self, root, train, size=256):
        self.root, self.train, self.size = root, train, size
        self.files = sorted(os.path.basename(p) for p in glob.glob(os.path.join(root, "a", "*")))
        assert self.files, f"no images in {root}/a"

    def __len__(self):
        return len(self.files)

    def _load(self, sub, name):
        im = Image.open(os.path.join(self.root, sub, name)).convert("RGB")
        return TF.to_tensor(im.resize((self.size, self.size), Image.BICUBIC))

    def __getitem__(self, i):
        n = self.files[i]
        a, b = self._load("a", n), self._load("b", n)
        if self.train:
            if random.random() < 0.5:
                a, b = a.flip(-1), b.flip(-1)
            if random.random() < 0.5:
                a, b = a.flip(-2), b.flip(-2)
        return a, b, n


# -------------------------------------------------------------------- eval ---
@torch.no_grad()
def evaluate(model, test_dir, norm, dev, save_dir=None):
    model.eval()
    psnrs, ssims, times = [], [], []
    for a, b, name in DataLoader(Pairs(test_dir, False), batch_size=1):
        a, b = a.to(dev), b.to(dev)
        if dev == "cuda":
            torch.cuda.synchronize()
        t = time.time()
        out = from_net(model(to_net(a, norm)), norm).clamp(0, 1)
        if dev == "cuda":
            torch.cuda.synchronize()
        times.append(time.time() - t)
        mse = F.mse_loss(out, b).item()
        psnrs.append(10 * math.log10(1.0 / max(mse, 1e-10)))
        ssims.append(ssim(out, b, data_range=1.0).item())
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
            TF.to_pil_image(out[0].cpu()).save(os.path.join(save_dir, name[0]))
    params = sum(p.numel() for p in model.parameters()) / 1e6
    ms = 1000 * float(np.mean(times[1:] if len(times) > 1 else times))
    res = dict(psnr=float(np.mean(psnrs)), ssim=float(np.mean(ssims)),
               params_M=params, ms_per_img=ms, n=len(psnrs))
    print("[eval]", {k: round(v, 4) if isinstance(v, float) else v for k, v in res.items()})
    gates = [m.gate.detach().flatten().tolist() for m in model.modules() if isinstance(m, MDTA_PAFQ)]
    if gates:
        print("[eval] mean |gate| per block:", [round(float(np.mean(np.abs(g))), 4) for g in gates])
    return res


# ------------------------------------------------------------------- train ---
def charbonnier(x, y, eps=1e-3):
    return torch.sqrt((x - y) ** 2 + eps ** 2).mean()


def train(args, model, dev):
    new = [p for n, p in model.named_parameters() if ".fdfp." in n or n.endswith(".gate")]
    old = [p for n, p in model.named_parameters() if not (".fdfp." in n or n.endswith(".gate"))]
    groups = [{"params": old, "lr": args.lr}]
    if new:
        groups.append({"params": new, "lr": args.lr * 10})  # new modules learn faster
    opt = torch.optim.Adam(groups)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=1e-6)

    os.makedirs(args.out, exist_ok=True)
    last = os.path.join(args.out, "last.pth")
    step = 0
    if os.path.exists(last):  # resume after a Colab disconnect
        st = torch.load(last, map_location=dev, weights_only=False)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        step = st["step"]
        print(f"[resume] from step {step}")

    dl = DataLoader(Pairs(args.train_dir, True), batch_size=args.bs, shuffle=True,
                    num_workers=2, drop_last=True)
    it, t0 = iter(dl), time.time()
    log = open(os.path.join(args.out, "train_log.txt"), "a")
    model.train()
    while step < args.steps:
        opt.zero_grad(set_to_none=True)
        for _ in range(args.accum):  # gradient accumulation: effective batch = bs * accum
            try:
                a, b, _ = next(it)
            except StopIteration:
                it = iter(dl)
                a, b, _ = next(it)
            a, b = a.to(dev), b.to(dev)
            out = from_net(model(to_net(a, args.norm)), args.norm)
            loss = charbonnier(out, b) + 0.2 * (1 - ssim(out.clamp(0, 1), b, data_range=1.0))
            (loss / args.accum).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        step += 1
        if step % 50 == 0:
            msg = f"step {step}/{args.steps} loss {loss.item():.4f} {(time.time()-t0)/step*1000:.0f} ms/it"
            print(msg)
            log.write(msg + "\n")
            log.flush()
        if step % args.save_every == 0 or step == args.steps:
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                        "sched": sched.state_dict(), "step": step}, last)
    torch.save(model.state_dict(), os.path.join(args.out, "final.pth"))


# -------------------------------------------------------------------- main ---
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["baseline", "pafq"], required=True)
    ap.add_argument("--arch", default="model_without_CA",
                    help="repo model file the checkpoint was saved from")
    ap.add_argument("--ckpt", required=True, help="released Spectroformer UIEB checkpoint")
    ap.add_argument("--train_dir", default="uw_data/train")
    ap.add_argument("--test_dir", default="uw_data/test")
    ap.add_argument("--out", default="runs/exp")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--accum", type=int, default=1, help="gradient accumulation steps")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--save_every", type=int, default=250)
    ap.add_argument("--norm", choices=["pm1", "01"], default="pm1",
                    help="input range the checkpoint expects; check data.py / test.py")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval_only", action="store_true")
    ap.add_argument("--save_images", default=None)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    model = build_model(args.variant, args.arch)
    load_weights(model, args.ckpt)
    model.to(dev)
    if not args.eval_only:
        train(args, model, dev)
    res = evaluate(model, args.test_dir, args.norm, dev, args.save_images)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, f"results_{args.variant}.txt"), "w") as f:
        f.write(str(res) + "\n")


if __name__ == "__main__":
    main()
