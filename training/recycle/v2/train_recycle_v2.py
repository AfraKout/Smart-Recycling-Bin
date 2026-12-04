"""V2 training for recycle-service only; existing trainer/API stay unchanged.

Run from the repository root. --dry-run checks sampling without training.
--smoke-test runs a few GPU updates and validation batches, saves no weights.
"""
import argparse
import json
import math
import random
import sys
import time
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "training"))





def args_parser():
    p = argparse.ArgumentParser()
    p.add_argument('--data', default='data/garbage3_v2')
    p.add_argument('--config', default='training/configs/recycle.json')
    p.add_argument('--out-dir', default='runs/recycle_v2')
    p.add_argument('--epochs', type=int, default=20)
    p.add_argument('--batch-size', type=int, default=4)
    p.add_argument('--lr', type=float, default=0.005)
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--backbone-layers', type=int, default=5, choices=range(7))
    p.add_argument('--resume', type=Path)
    modes = p.add_mutually_exclusive_group()
    modes.add_argument('--dry-run', action='store_true')
    modes.add_argument('--smoke-test', action='store_true')
    return p.parse_args()


def sampling_plan(root, config):
    """Keep every original image once; repeat useful sparse/mixed scenes only."""
    cfg = json.loads(Path(config).read_text(encoding='utf-8'))
    assert cfg['classes'] == ['organique', 'recyclable'], cfg['classes']
    organic_id = cfg['source_classes'].index('BIODEGRADABLE')
    exts = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
    root = Path(root)
    images = sorted(p for p in (root / 'train/images').iterdir() if p.suffix.lower() in exts)
    indices, counts, exposures = [], Counter(), Counter()
    simple, mixed_extra, dense = 0, 0, 0
    if not images:
        raise ValueError('No training images found')
    for idx, path in enumerate(images):
        labels = root / 'train/labels' / (path.stem + '.txt')
        classes = []
        for line in labels.read_text().splitlines():
            if not line.strip():
                continue
            cls, cx, cy, w, h = map(float, line.split())
            if (not all(math.isfinite(v) for v in (cls, cx, cy, w, h))
                or not cls.is_integer() or not 0 <= cls < len(cfg['source_classes'])
                or not (0 <= cx <= 1 and 0 <= cy <= 1 and 0 < w <= 1 and 0 < h <= 1)):
                raise ValueError(f'Invalid label: {labels}: {line}')
            classes.append(int(cls))
        organ = organic_id in classes
        rec = any(c != organic_id for c in classes)
        category = 'mixed' if organ and rec else 'organic_only' if organ else 'recyclable_only' if rec else 'empty'
        repeats = 1
        if category == 'organic_only' and 1 <= len(classes) <= 3:
            repeats = 3
            simple += 1
        elif category == 'mixed' and len(classes) <= 30:
            repeats = 3
            mixed_extra += 1
        if len(classes) > 100:
            dense += 1
        indices.extend([idx] * repeats)
        counts[category] += 1
        exposures[category] += repeats
    print('Unique training images:', len(images))
    print('Unique image composition:', dict(counts))
    print('Simple organic images repeated 3x:', simple)
    print('Mixed images repeated 3x:', mixed_extra)
    print('Images with >100 annotations (not oversampled):', dense)
    print('Training exposures per epoch:', len(indices))
    print('Exposure composition:', dict(exposures))
    print('Organic-containing exposures: {:.1%}'.format((exposures['organic_only'] + exposures['mixed']) / len(indices)))
    return images, indices, cfg


def main():
    args = args_parser()
    if args.epochs < 1 or args.batch_size < 1 or args.lr <= 0 or args.workers < 0:
        raise ValueError('Invalid training parameters')
    images, indices, cfg = sampling_plan(args.data, args.config)
    if args.dry_run:
        print('Dry run passed; no model trained or modified.')
        return

    import torch
    from torch.utils.data import DataLoader, Subset
    from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_fpn
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
    from torchvision.transforms import ColorJitter
    from dataset import TrashDetectionDataset, collate_fn
    from evaluate import evaluate
    from shared.model import save_checkpoint

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type != 'cuda':
        raise RuntimeError('GPU not available; enable a Kaggle GPU accelerator.')
    print('GPU:', torch.cuda.get_device_name(0))
    classes = cfg['classes']
    train_base = TrashDetectionDataset(args.data, 'train', cfg, train=True)
    # The loader already flips boxes correctly. Add gentle photometric variation.
    train_base.color = ColorJitter(brightness=0.3, contrast=0.25, saturation=0.2, hue=0.025)
    assert train_base.images == images, 'Dataset ordering does not match sampling plan'
    val_base = TrashDetectionDataset(args.data, 'valid', cfg, train=False)
    train_ds = Subset(train_base, indices)
    val_ds = val_base
    if args.smoke_test:
        smoke_rng = random.Random(args.seed)
        train_ds = Subset(train_base, smoke_rng.sample(list(range(len(train_base))), min(20, len(train_base))))
        val_ds = Subset(val_base, smoke_rng.sample(list(range(len(val_base))), min(16, len(val_base))))
    print(f'Training samples: {len(train_ds)}; validation images: {len(val_ds)}')

    def loader(ds, shuffle, epoch=0):
        generator = torch.Generator().manual_seed(args.seed + epoch)
        return DataLoader(ds, batch_size=args.batch_size, shuffle=shuffle,
                          num_workers=args.workers, collate_fn=collate_fn,
                          generator=generator, pin_memory=True)

    # Preserve the exact architecture/head used by shared/model.py.
    model = fasterrcnn_mobilenet_v3_large_fpn(
        weights='DEFAULT', trainable_backbone_layers=args.backbone_layers)
    features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(features, len(classes) + 1)
    model.to(device)
    backbone = [p for p in model.backbone.parameters() if p.requires_grad]
    heads = [p for name, p in model.named_parameters() if not name.startswith('backbone.') and p.requires_grad]
    optimizer = torch.optim.SGD([{'params': backbone, 'lr': args.lr / 5},
                                 {'params': heads, 'lr': args.lr}],
                                momentum=0.9, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer,
        milestones=sorted({max(1, int(args.epochs * 0.6)), max(1, int(args.epochs * 0.85))}), gamma=0.2)
    out = Path(args.out_dir)
    settings = {'epochs': args.epochs, 'batch_size': args.batch_size, 'lr': args.lr,
                'seed': args.seed, 'backbone_layers': args.backbone_layers,
                'train_images': len(images), 'exposures': len(indices), 'val_images': len(val_base)}
    start, history, best_balanced, best_map = 0, [], -1.0, -1.0
    if args.resume:
        if args.smoke_test:
            raise ValueError('Do not resume a smoke test')
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        if ckpt['settings'] != settings:
            raise ValueError('Resume requires identical training settings and dataset counts')
        model.load_state_dict(ckpt['state_dict'])
        optimizer.load_state_dict(ckpt['optimizer'])
        scheduler.load_state_dict(ckpt['scheduler'])
        start, history = ckpt['epoch'] + 1, ckpt['history']
        best_balanced, best_map = ckpt['best_balanced'], ckpt['best_map']
        if out.resolve() != args.resume.parent.resolve():
            raise ValueError('Resume in the same output directory to preserve best checkpoints')
    elif not args.smoke_test and any((out / n).exists() for n in ('model.pth','best_map.pth','last.pth','history.json')):
        raise FileExistsError(f'Existing experiment in {out}; use --resume or another directory')
    if not args.smoke_test:
        out.mkdir(parents=True, exist_ok=True)
        (out / 'settings.json').write_text(json.dumps(settings, indent=2))

    def atomic_save_checkpoint(path, epoch, metrics):
        tmp = path.with_suffix('.tmp')
        save_checkpoint(model, classes, tmp, epoch, metrics)
        tmp.replace(path)

    def atomic_json(path, value):
        tmp = path.with_suffix('.tmp')
        tmp.write_text(json.dumps(value, indent=2))
        tmp.replace(path)

    for epoch in range(start, 1 if args.smoke_test else args.epochs):
        random.seed(args.seed + epoch)
        torch.manual_seed(args.seed + epoch)
        torch.cuda.manual_seed_all(args.seed + epoch)
        model.train()
        train_loader = loader(train_ds, True, epoch)
        t0, total, n = time.time(), 0.0, 0
        for i, (batch_images, targets) in enumerate(train_loader):
            batch_images = [img.to(device) for img in batch_images]
            targets = [{'boxes': t['boxes'].to(device), 'labels': t['labels'].to(device)} for t in targets]
            warmup = min(200, len(train_loader))
            if epoch == 0 and i < warmup:
                for group, lr in zip(optimizer.param_groups, [args.lr / 5, args.lr]):
                    group['lr'] = lr * (0.05 + 0.95 * (i + 1) / warmup)
            optimizer.zero_grad(set_to_none=True)
            loss = sum(model(batch_images, targets).values())
            if not math.isfinite(loss.item()):
                raise RuntimeError(f'Non-finite loss at epoch {epoch+1}, batch {i}')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0, error_if_nonfinite=True)
            optimizer.step()
            total += loss.item()
            n += 1
            if i % 100 == 0 or args.smoke_test:
                print(f'Epoch {epoch+1} batch {i+1}/{len(train_loader)} loss={loss.item():.4f}', flush=True)
        scheduler.step()
        metrics = evaluate(model, loader(val_ds, False), device, classes)
        per_class = metrics['par_classe_mAP@0.5:0.95']
        print('Validation:', json.dumps(metrics), flush=True)
        if args.smoke_test:
            print('GPU smoke test passed; no weights saved.')
            return
        organic_ap = per_class['organique']
        recyclable_ap = per_class['recyclable']
        if min(organic_ap, recyclable_ap) < 0:
            raise RuntimeError('Validation must include both classes')
        # Same AP scale for both classes; organic is the primary weakness.
        balanced = 0.6 * organic_ap + 0.4 * recyclable_ap
        entry = {'epoch': epoch+1, 'loss': round(total / n, 4), **metrics,
                 'selection_score': round(balanced, 6), 'seconds': round(time.time()-t0, 1)}
        history.append(entry)
        print(json.dumps(entry), flush=True)
        if balanced > best_balanced:
            best_balanced = balanced
            atomic_save_checkpoint(out / 'model.pth', epoch+1, metrics)
            print('Saved best organic-prioritized checkpoint: model.pth')
        if metrics['mAP@0.5'] > best_map:
            best_map = metrics['mAP@0.5']
            atomic_save_checkpoint(out / 'best_map.pth', epoch+1, metrics)
            print('Saved best overall mAP@0.5 checkpoint: best_map.pth')
        tmp = out / 'last.tmp'
        torch.save({'state_dict': model.state_dict(), 'optimizer': optimizer.state_dict(),
                    'scheduler': scheduler.state_dict(), 'epoch': epoch, 'history': history,
                    'best_balanced': best_balanced, 'best_map': best_map, 'settings': settings}, tmp)
        tmp.replace(out / 'last.pth')
        atomic_json(out / 'history.json', history)
    print('Finished. Compare both candidates on validation before choosing a deployment model.')


if __name__ == '__main__':
    main()
