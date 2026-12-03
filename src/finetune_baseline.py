"""Bounded 200-step DIV2K fine-tune of bmshj2018_hyperprior q3, then select original vs fine-tuned by validation rate-MSE loss."""
import random

import torch
import torch.nn.functional as F

from common import DATA, LMBDA, OUT, SEED, Timer, decode, encode, load_codec, load_json, load_rgb, save_json, seed_all, to_tensor

STEPS, BATCH = 200, 2


def val_rd(net, crops):
    """Actual-bitstream rate + lambda*255^2*MSE on DIV2K valid crops, one at a time."""
    bpp_sum = mse_sum = 0.0
    for c in crops:
        x = to_tensor(load_rgb(DATA / "crops" / "valid" / c["crop"]))
        blob, _, _ = encode(net, x)
        x0 = decode(net, blob)
        bpp_sum += 8 * len(blob) / (x.shape[-2] * x.shape[-1])
        mse_sum += F.mse_loss(x0, x).item()
    n = len(crops)
    bpp, mse = bpp_sum / n, mse_sum / n
    return dict(bpp=bpp, mse=mse, loss=bpp + LMBDA * 255**2 * mse)


def main():
    seed_all()
    man = load_json(DATA / "manifest_div2k.json")
    crops = [c["crop"] for c in man["baseline_ft"]]
    random.Random(SEED).shuffle(crops)

    orig = load_codec()
    orig_val = val_rd(orig, man["valid"])
    print("original:", orig_val)

    net = load_codec().train()
    main_p = [p for n, p in net.named_parameters() if not n.endswith(".quantiles")]
    aux_p = [p for n, p in net.named_parameters() if n.endswith(".quantiles")]
    opt = torch.optim.Adam(main_p, lr=1e-5)
    aux_opt = torch.optim.Adam(aux_p, lr=1e-3)
    log = []
    with Timer() as t:
        for step in range(STEPS):
            batch = crops[(step * BATCH) % len(crops) : (step * BATCH) % len(crops) + BATCH]
            x = torch.cat([to_tensor(load_rgb(DATA / "crops" / "baseline_ft" / c)) for c in batch])
            out = net(x)
            n_px = x.shape[0] * x.shape[-2] * x.shape[-1]
            rate = sum(torch.log(l).sum() for l in out["likelihoods"].values()) / (-torch.log(torch.tensor(2.0)) * n_px)
            mse = F.mse_loss(out["x_hat"], x)
            loss = rate + LMBDA * 255**2 * mse
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(main_p, 1.0)
            opt.step()
            aux = net.aux_loss()
            aux_opt.zero_grad()
            aux.backward()
            aux_opt.step()
            if step % 20 == 0 or step == STEPS - 1:
                log.append(dict(step=step, loss=loss.item(), rate=rate.item(), mse=mse.item(), aux=aux.item()))
                print(log[-1])
    net.update(force=True)
    net.eval()
    ft_val = val_rd(net, man["valid"])
    print("fine-tuned:", ft_val)

    ckpt_dir = OUT / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.save(net.state_dict(), ckpt_dir / "baseline_finetuned.pth")
    chosen = "finetuned" if ft_val["loss"] < orig_val["loss"] else "original"
    torch.save((net if chosen == "finetuned" else orig).state_dict(), ckpt_dir / "baseline_frozen.pth")
    save_json(dict(original=orig_val, finetuned=ft_val, chosen=chosen, train_seconds=t.dt, log=log), OUT / "baseline_selection.json")
    print("chosen baseline:", chosen)


if __name__ == "__main__":
    main()
