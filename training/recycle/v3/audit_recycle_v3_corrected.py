"""Read-only audit of extra waste detection datasets; run from repository root."""
from pathlib import Path
from collections import Counter, defaultdict
import ast
import csv
import hashlib
import math
import random
from PIL import Image, ImageDraw, ImageOps

DATA = Path('data')
OUT = Path('check/v3_audit_corrected')
EXT = {'.jpg', '.jpeg', '.png', '.webp', '.bmp'}
SPLITS = ('train', 'valid', 'test')
TARGET = {
    'apple-core', 'apple-peel', 'banana-peel', 'bitten-apple', 'carrot-peel',
    'egg-shell', 'garlic-skin', 'onion-skin', 'orange-peel', 'pear-core',
    'pear-peel', 'watermelon-rotten', 'bread_in_trash', 'bread_moldy',
    'bread_rotten', 'cabbage-core', 'Apple core', 'Banana peel', 'trognon'
}
RNG = random.Random(42)


def images(folder):
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in EXT)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_name(path):
    return path.stem.split('.rf.', 1)[0].casefold()


def names_for(root):
    # The user's two Roboflow exports have a single-line Python-style names list.
    lines = (root / 'data.yaml').read_text(encoding='utf-8-sig').splitlines()
    names = ast.literal_eval(next(s.split(':', 1)[1].strip() for s in lines if s.startswith('names:')))
    nc = int(next(s.split(':', 1)[1].strip() for s in lines if s.startswith('nc:')))
    assert isinstance(names, list) and len(names) == nc and len(set(names)) == nc
    return names


def mapping(dataset, name):
    if dataset == 'organic_extra':
        if name == 'paper-tissue':
            return 'review'
        return 'recyclable' if name == 'plastic-waste' else 'organique'
    if name in {'Apple core', 'Banana', 'Banana peel'}:
        return 'organique'
    if name in {'Paper', 'Plastic bag', 'Plastic bottle', 'Pop-top can'}:
        return 'recyclable'
    return 'review'


def parse_label(path, nc):
    """Accept YOLO boxes and polygons; return normalized enclosing boxes."""
    anns, invalid = [], 0
    formats = Counter()
    for line in path.read_text(encoding='utf-8-sig').splitlines():
        if not line.strip():
            continue
        try:
            vals = tuple(map(float, line.split()))
            if not vals or not all(math.isfinite(v) for v in vals):
                raise ValueError
            c, *coords = vals
            if not (c.is_integer() and 0 <= c < nc):
                raise ValueError
            if len(coords) == 4:
                x, y, w, h = coords
                if w <= 0 or h <= 0:
                    raise ValueError
                x1, y1, x2, y2 = x-w/2, y-h/2, x+w/2, y+h/2
                kind = 'box_lines'
            elif len(coords) >= 6 and len(coords) % 2 == 0:
                pts = list(zip(coords[::2], coords[1::2]))
                if len(set(pts)) < 3 or any(not -1e-5 <= v <= 1+1e-5 for v in coords):
                    raise ValueError
                xs, ys = coords[::2], coords[1::2]
                x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
                area = abs(sum(a[0]*b[1]-b[0]*a[1] for a,b in zip(pts, pts[1:]+pts[:1]))) / 2
                if area <= 0:
                    raise ValueError
                kind = 'polygon_lines_converted'
            else:
                raise ValueError
            # Only clamp rounding-level excursions; hold substantial errors aside.
            if any(not -1e-5 <= v <= 1+1e-5 for v in (x1,y1,x2,y2)):
                formats['out_of_bounds_rejected'] += 1
                raise ValueError
            x1,y1,x2,y2 = (max(0.0,min(1.0,v)) for v in (x1,y1,x2,y2))
            if x2 <= x1 or y2 <= y1:
                raise ValueError
            anns.append((int(c),(x1+x2)/2,(y1+y2)/2,x2-x1,y2-y1))
            formats[kind] += 1
        except ValueError:
            invalid += 1
    return anns, invalid, formats


def scan(dataset, split, names, hashes, sources, csv_rows):
    root = DATA / dataset / split
    ims = images(root / 'images')
    stats, boxes, class_images = Counter(), Counter(), Counter()
    records = []
    hashes[dataset, split] = set()
    sources[dataset, split] = set()
    for p in ims:
        stats['images'] += 1
        h = digest(p)
        if h in hashes[dataset, split]:
            stats['exact_duplicates'] += 1
        hashes[dataset, split].add(h)
        sources[dataset, split].add(source_name(p))
        lbl = root / 'labels' / (p.stem + '.txt')
        if not lbl.is_file():
            stats['missing_labels'] += 1
            continue
        anns, invalid, formats = parse_label(lbl, len(names))
        stats.update(formats)
        if formats['polygon_lines_converted']:
            stats['images_with_polygons'] += 1
        stats['invalid_lines'] += invalid
        if invalid:
            stats['invalid_images'] += 1
        stats['duplicate_boxes'] += len(anns) - len(set(anns))
        if len(anns) > 100:
            stats['dense_images'] += 1
        for c, x, y, w, hh in anns:
            boxes[names[c]] += 1
            if x-w/2 < -1e-5 or y-hh/2 < -1e-5 or x+w/2 > 1+1e-5 or y+hh/2 > 1+1e-5:
                stats['out_of_bounds_boxes'] += 1
        present = {names[c] for c, *_ in anns}
        class_images.update(present)
        mapped = {mapping(dataset, n) for n in present}
        targets = present & TARGET
        if not anns:
            stats['empty_labels'] += 1
            if not invalid:
                stats['truly_empty_labels'] += 1
        elif invalid:
            pass
        elif 'review' in mapped:
            stats['held_for_review'] += 1
        elif mapped == {'organique', 'recyclable'}:
            stats['eligible_mixed'] += 1
        elif mapped == {'organique'}:
            stats['eligible_organic_only'] += 1
        elif mapped == {'recyclable'}:
            stats['eligible_recyclable_only'] += 1
        if targets and not invalid and 'review' not in mapped:
            stats['eligible_target_images'] += 1
        if anns and not invalid:
            records.append((p, anns, present, mapped))
    print(f'\n=== {dataset} / {split} ===')
    for k in ('images', 'missing_labels', 'invalid_images', 'invalid_lines', 'empty_labels',
              'box_lines', 'polygon_lines_converted', 'images_with_polygons', 'truly_empty_labels',
              'duplicate_boxes', 'out_of_bounds_rejected', 'dense_images', 'exact_duplicates',
              'held_for_review', 'eligible_organic_only', 'eligible_recyclable_only',
              'eligible_mixed', 'eligible_target_images'):
        print(f'  {k}: {stats[k]}')
    for i, n in enumerate(names):
        csv_rows.append([dataset, split, i, n, mapping(dataset, n), class_images[n], boxes[n]])
    if split == 'train':
        print('  Target classes (images / boxes, includes held-aside images):')
        for n in names:
            if n in TARGET or mapping(dataset, n) == 'review' or mapping(dataset, n) == 'recyclable':
                print(f'    {n}: {class_images[n]} / {boxes[n]}')
    return records


def pick(records, n):
    return RNG.sample(records, min(n, len(records)))


def target_pick(records, names, n=12):
    # Try to show different target classes before filling remaining slots.
    pool = [r for r in records if r[2] & TARGET and 'review' not in r[3]]
    picked, used = [], set()
    for name in names:
        if name not in TARGET or len(picked) >= n:
            continue
        candidates = [r for r in pool if name in r[2] and r[0] not in used]
        if candidates:
            r = RNG.choice(candidates)
            picked.append(r)
            used.add(r[0])
    picked += pick([r for r in pool if r[0] not in used], n-len(picked))
    return picked


def contact(dataset, group, records, names):
    if not records:
        print(f'  No samples: {dataset}_{group}')
        return
    tile, caption, cols = 360, 55, 3
    canvas = Image.new('RGB', (cols*tile, math.ceil(len(records)/cols)*(tile+caption)), 'white')
    draw = ImageDraw.Draw(canvas)
    for i, (p, anns, present, _) in enumerate(records):
        image = ImageOps.contain(Image.open(p).convert('RGB'), (tile, tile))
        w, h = image.size
        d = ImageDraw.Draw(image)
        for c, x, y, bw, bh in anns:
            name = names[c]
            color = {'organique':'#00ff00', 'recyclable':'#ff3030', 'review':'#ffcc00'}[mapping(dataset, name)]
            box = (max(0,(x-bw/2)*w), max(0,(y-bh/2)*h), min(w,(x+bw/2)*w), min(h,(y+bh/2)*h))
            d.rectangle(box, outline=color, width=2)
        x0, y0 = i%cols*tile, i//cols*(tile+caption)
        canvas.paste(image, (x0+(tile-w)//2, y0+(tile-h)//2))
        draw.text((x0+5,y0+tile+3), f'{i+1:02d} | {len(anns)} boxes | {p.name[:35]}', fill='black')
        classes = ', '.join(sorted(present))
        draw.text((x0+5,y0+tile+20), classes[:54], fill='black')
        draw.text((x0+5,y0+tile+35), classes[54:108], fill='black')
    output = OUT / f'{dataset}_{group}.jpg'
    canvas.save(output, quality=92)
    print('  Contact sheet:', output)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    hashes, sources, csv_rows = {}, {}, []
    for dataset in ('organic_extra', 'garbage_extra'):
        names = names_for(DATA/dataset)
        print(f'\n{dataset}: {len(names)} classes')
        for split in SPLITS:
            records = scan(dataset, split, names, hashes, sources, csv_rows)
            if split == 'train':
                contact(dataset, 'target', target_pick(records,names), names)
                contact(dataset, 'mixed', pick([r for r in records if r[3] == {'organique','recyclable'}], 9), names)
                contact(dataset, 'review', pick([r for r in records if 'review' in r[3]], 6), names)
                contact(dataset, 'general', pick([r for r in records if 'review' not in r[3]], 9), names)
                contact(dataset, 'recyclable', pick([r for r in records if r[3] == {'recyclable'}], 12), names)
    with (OUT/'class_counts.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['dataset','split','class_id','class_name','proposed_mapping','images','boxes'])
        writer.writerows(csv_rows)
    print('\n=== EXACT IMAGE OVERLAP ===')
    for split in SPLITS:
        hashes['garbage3_v2',split] = {digest(p) for p in images(DATA/'garbage3_v2'/split/'images')}
    photo_paths = [p for folder in (DATA/'mes_images', DATA/'mes_photos') if folder.is_dir() for p in folder.rglob('*') if p.is_file() and p.suffix.lower() in EXT]
    if photo_paths:
        hashes['previous_photos','heldout'] = {digest(p) for p in photo_paths}
    else:
        print('  WARNING: previous photo directory not found; check it separately.')
    keys = list(hashes)
    for i, a in enumerate(keys):
        for b in keys[i+1:]:
            if a[0] == b[0] and a[0] == 'garbage3_v2':
                continue
            count = len(hashes[a] & hashes[b])
            if count or (a[0] == b[0]) or ('train' in (a[1], b[1]) and a[1] != b[1]):
                print(f'  {a[0]}/{a[1]} vs {b[0]}/{b[1]}: {count}')
            if a[0] == b[0] and a in sources and b in sources:
                print(f'    Same source filename stems (possible variants): {len(sources[a] & sources[b])}')
    print('\nAudit finished. Polygons converted in memory only; no source data changed. No datasets merged.')
    print('Full class counts:', OUT/'class_counts.csv')

if __name__ == '__main__':
    main()
