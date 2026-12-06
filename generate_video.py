"""Generate a crisp GIF by repeatedly predicting the next frame."""
from __future__ import annotations
import argparse
import sys
from pathlib import Path
import torch
from PIL import Image
from train_video import TinyVideoNet


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',type=Path,default=Path('video_model.pth')); parser.add_argument('--output',type=Path,default=Path('generated_video.gif'))
    parser.add_argument('--frames',type=int,default=24); parser.add_argument('--scale',type=int,default=12); parser.add_argument('--seed',type=int,default=1)
    args=parser.parse_args()
    if args.frames<2 or args.scale<1: parser.error('frames must be >= 2 and scale >= 1')
    try:
        checkpoint=torch.load(args.model,map_location='cpu',weights_only=True)
        size=int(checkpoint['frame_size']); model=TinyVideoNet(int(checkpoint.get('hidden',16))); model.load_state_dict(checkpoint['model_state']); model.eval()
        torch.manual_seed(args.seed); frame=torch.zeros(1,1,size,size); frame[0,0,size//2,size//3]=1
        frames=[]; state=None
        with torch.no_grad():
            for i in range(args.frames):
                print(f'Frame {i+1}/{args.frames}')
                prediction,state=model(frame,state)
                pixels=(prediction[0,0].clamp(0,1).mul(255).byte().numpy())
                image=Image.fromarray(pixels,mode='L').resize((size*args.scale,size*args.scale),Image.Resampling.NEAREST).convert('P',palette=Image.Palette.ADAPTIVE)
                frames.append(image); frame=prediction
        args.output.parent.mkdir(parents=True,exist_ok=True)
        frames[0].save(args.output,save_all=True,append_images=frames[1:],duration=150,loop=0)
        print(f'Saved {len(frames)} frames ({size*args.scale}x{size*args.scale}) to {args.output.resolve()}')
    except (OSError, KeyError, RuntimeError, ValueError) as exc:
        print(f'Generation failed: {exc}',file=sys.stderr); raise SystemExit(1)
if __name__ == '__main__': main()
