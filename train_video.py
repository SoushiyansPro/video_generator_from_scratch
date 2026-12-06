"""Train a tiny autoregressive video predictor on procedurally generated shapes."""
from __future__ import annotations
import argparse
import random
import sys
from pathlib import Path
from typing import Tuple
import torch
from torch import nn


def make_batch(batch_size: int, seq_len: int, frame_size: int, device: torch.device = torch.device("cpu")) -> torch.Tensor:
    """Create moving bright spots on a dark background; returns [B,T,1,H,W]."""
    if batch_size < 1 or seq_len < 2 or frame_size < 8:
        raise ValueError("batch_size >= 1, seq_len >= 2 and frame_size >= 8 are required")
    frames = torch.zeros(batch_size, seq_len, 1, frame_size, frame_size, device=device)
    for b in range(batch_size):
        radius = max(1, frame_size // 12)
        x, y = random.randrange(radius, frame_size-radius), random.randrange(radius, frame_size-radius)
        dx, dy = random.choice((-1, 1))*random.randint(1, max(1, frame_size//12)), random.choice((-1, 1))*random.randint(1, max(1, frame_size//12))
        for t in range(seq_len):
            x0, x1 = max(0,x-radius), min(frame_size,x+radius+1)
            y0, y1 = max(0,y-radius), min(frame_size,y+radius+1)
            frames[b,t,0,y0:y1,x0:x1] = 1.0
            x += dx; y += dy
            if x-radius < 0 or x+radius >= frame_size: dx = -dx; x += 2*dx
            if y-radius < 0 or y+radius >= frame_size: dy = -dy; y += 2*dy
    return frames


class TinyVideoNet(nn.Module):
    """Small convolutional recurrent predictor. All weights start randomized."""
    def __init__(self, hidden: int = 16) -> None:
        super().__init__()
        self.encoder = nn.Sequential(nn.Conv2d(1, hidden, 3, padding=1), nn.ReLU(), nn.Conv2d(hidden, hidden, 3, padding=1), nn.ReLU())
        self.update = nn.Conv2d(hidden*2, hidden, 3, padding=1)
        self.decoder = nn.Sequential(nn.Conv2d(hidden, hidden//2, 3, padding=1), nn.ReLU(), nn.Conv2d(hidden//2, 1, 1), nn.Sigmoid())
    def forward(self, frame: torch.Tensor, state: torch.Tensor | None = None) -> Tuple[torch.Tensor, torch.Tensor]:
        encoded = self.encoder(frame)
        if state is None: state = torch.zeros_like(encoded)
        state = torch.tanh(self.update(torch.cat((encoded, state), dim=1)))
        return self.decoder(state), state


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--epochs',type=int,default=20); parser.add_argument('--batch-size',type=int,default=8)
    parser.add_argument('--seq-len',type=int,default=8); parser.add_argument('--frame-size',type=int,default=16)
    parser.add_argument('--steps-per-epoch',type=int,default=20); parser.add_argument('--lr',type=float,default=1e-3)
    parser.add_argument('--output',type=Path,default=Path('video_model.pth')); parser.add_argument('--seed',type=int,default=7)
    args=parser.parse_args()
    if min(args.epochs,args.batch_size,args.steps_per_epoch)<1 or args.seq_len<2 or args.frame_size<8 or args.lr<=0: parser.error('training sizes must be positive; seq-len >= 2 and frame-size >= 8')
    random.seed(args.seed); torch.manual_seed(args.seed); torch.set_num_threads(max(1,min(4,torch.get_num_threads())))
    model=TinyVideoNet(); optimizer=torch.optim.Adam(model.parameters(),lr=args.lr); loss_fn=nn.MSELoss()
    print(f'Training from random initialization on CPU | {sum(p.numel() for p in model.parameters()):,} parameters')
    try:
        for epoch in range(1,args.epochs+1):
            total=0.0; model.train()
            for step in range(1,args.steps_per_epoch+1):
                sequence=make_batch(args.batch_size,args.seq_len,args.frame_size)
                state=None; loss_total=0.0
                optimizer.zero_grad(set_to_none=True)
                for t in range(args.seq_len-1):
                    prediction,state=model(sequence[:,t],state)
                    loss_total=loss_total+loss_fn(prediction,sequence[:,t+1])
                loss=loss_total/(args.seq_len-1); loss.backward(); optimizer.step(); total += loss.item()
            print(f'Epoch {epoch:03d}/{args.epochs:03d} | MSE {total/args.steps_per_epoch:.6f}',flush=True)
        args.output.parent.mkdir(parents=True,exist_ok=True)
        torch.save({'model_state':model.state_dict(),'frame_size':args.frame_size,'hidden':16},args.output)
        print(f'Saved model: {args.output.resolve()}')
    except (OSError, RuntimeError) as exc:
        print(f'Training failed: {exc}',file=sys.stderr); raise SystemExit(1)

if __name__ == '__main__': main()
