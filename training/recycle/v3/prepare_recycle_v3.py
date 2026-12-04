"""Build a curated V3 dataset from local Roboflow exports. Run from repo root.
Requires Pillow and the existing training/recycle/v3/audit_recycle_v3_corrected.py.
Original data is never modified. Output is created only after a successful build.
"""
from pathlib import Path
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
import random
import re
import shutil
from PIL import Image, ImageOps, ImageDraw
from training.recycle.v3.audit_recycle_v3_corrected import parse_label, names_for, source_name

DATA = Path('data')
BASE = DATA / 'garbage3_v2'
DEST = DATA / 'garbage3_v3'
STAGE = DATA / 'garbage3_v3.building'
REVIEW = Path('check/v3_selection')
SOURCES = ('organic_extra', 'garbage_extra')
EXT = {'.jpg', '.jpeg', '.png', '.webp', '.bmp'}
CLASSES = ['BIODEGRADABLE', 'CARDBOARD', 'GLASS', 'METAL', 'PAPER', 'PLASTIC']
TARGET = {'apple-core', 'apple-peel', 'banana-peel', 'bitten-apple', 'bread_moldy',
          'bread_rotten', 'bread_stale', 'cabbage-core', 'carrot-peel', 'egg-shell',
          'garlic-skin', 'onion-skin', 'orange-peel', 'pear-core', 'pear-peel',
          'watermelon-rotten'}
GARBAGE_MAP = {'Apple core': 0, 'Banana': 0, 'Banana peel': 0,
               'Plastic bag': 5, 'Plastic bottle': 5, 'Pop-top can': 3}
# Paper is held aside: the reviewed sample includes tissue-like items.
# Mixed organic_extra scenes, bread_in_trash and ambiguous classes are held aside.
STOCK = re.compile(r'istock|shutterstock|gettyimages|dreamstime|depositphotos|123rf', re.I)
SEED = 42
MAX_PER_TARGET = 450
MAX_PER_SESSION_CLASS = 12
HASH_DISTANCE = 4


def images(folder):
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in EXT)


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def dhash(p):
    # Approximate duplicate detection, not a semantic or exhaustive match.
    with Image.open(p) as im:
        im = ImageOps.exif_transpose(im).convert('L').resize((9, 8), Image.Resampling.LANCZOS)
        px = list(im.getdata())
    out = 0
    for y in range(8):
        for x in range(8):
            out = (out << 1) | int(px[y*9+x] > px[y*9+x+1])
    return out


class HashIndex:
    """Five disjoint bands: any two 64-bit hashes <=4 bits apart share a band."""
    def __init__(self):
        self.exact = set()
        self.stems = set()
        self.bands = defaultdict(list)

    @staticmethod
    def keys(h):
        return [(i, (h >> (13*i)) & ((1 << (12 if i == 4 else 13))-1)) for i in range(5)]

    def add(self, sha, stem, h, tag):
        self.exact.add(sha)
        self.stems.add(stem)
        for k in self.keys(h):
            self.bands[k].append((h, tag))

    def match(self, sha, stem, h):
        if sha in self.exact:
            return 'exact_duplicate'
        if stem in self.stems:
            return 'source_name_match'
        for k in self.keys(h):
            for other, _ in self.bands[k]:
                if (h ^ other).bit_count() <= HASH_DISTANCE:
                    return 'near_duplicate_dhash'
        return None


def session(p):
    stem = source_name(p)
    # Capture day for common camera naming patterns (conservative heuristic).
    m = re.search(r'(?<!\d)(20\d{2})(?:[-_]?)(0[1-9]|1[0-2])(?:[-_]?)(0[1-9]|[12]\d|3[01])', stem)
    if m:
        return ''.join(m.groups())
    # Preserve stable source stem for other Roboflow variants.
    return stem


def mapped_labels(dataset, anns, names):
    present = {names[c] for c, *_ in anns}
    if not present:
        return None, None, 'empty_label'
    if dataset == 'organic_extra':
        if present & {'paper-tissue', 'plastic-waste', 'bread_in_trash'}:
            return None, None, 'held_mixed_or_ambiguous'
        targets = sorted(present & TARGET)
        if not targets:
            return None, None, 'not_targeted_waste'
        # Keep all annotated organic objects in an accepted image, not just target classes.
        mapping = {n: 0 for n in present}
    else:
        if present - GARBAGE_MAP.keys():
            return None, None, 'held_ambiguous_or_paper'
        mapping = GARBAGE_MAP
        targets = sorted(present)
    converted = sorted(set((mapping[names[c]], x, y, w, h) for c,x,y,w,h in anns))
    # Cap the densest extra images; original baseline is unchanged.
    if len(converted) > 50:
        return None, None, 'dense_extra'
    return converted, targets, None


def write_labels(path, anns):
    path.write_text(''.join(f'{c} {x:.10f} {y:.10f} {w:.10f} {h:.10f}\n' for c,x,y,w,h in anns), encoding='utf-8')


def add_reference(index, p, tag):
    try:
        index.add(digest(p), source_name(p), dhash(p), tag)
    except (OSError, ValueError) as e:
        # Fail closed for a missing reference fingerprint rather than claim leakage checking succeeded.
        raise RuntimeError(f'Cannot fingerprint reference {p}: {e}') from e


def contact(records, path):
    if not records:
        return
    tile, cols, footer = 280, 4, 42
    canvas = Image.new('RGB', (cols*tile, math.ceil(len(records)/cols)*(tile+footer)), 'white')
    draw = ImageDraw.Draw(canvas)
    for i,(p, anns, targets) in enumerate(records):
        with Image.open(p) as im:
            image = ImageOps.contain(im.convert('RGB'), (tile, tile))
        w,h = image.size
        d = ImageDraw.Draw(image)
        for c,x,y,bw,bh in anns:
            d.rectangle(((x-bw/2)*w,(y-bh/2)*h,(x+bw/2)*w,(y+bh/2)*h), outline='lime' if c==0 else 'red', width=2)
        x0,y0 = i%cols*tile,i//cols*(tile+footer)
        canvas.paste(image,(x0+(tile-w)//2,y0+(tile-h)//2))
        draw.text((x0+4,y0+tile+2), ', '.join(targets)[:44], fill='black')
        draw.text((x0+4,y0+tile+17), p.name[:43], fill='black')
    canvas.save(path, quality=92)


def main():
    if DEST.exists() or STAGE.exists():
        raise SystemExit(f'Refusing to overwrite {DEST} or {STAGE}. Inspect/rename existing folder first.')
    # Check the existing config rather than guessing original class IDs.
    cfg = json.loads(Path('training/configs/recycle.json').read_text(encoding='utf-8-sig'))
    if cfg['source_classes'] != CLASSES:
        raise ValueError('Original class order differs from expected six classes')
    for root in (BASE, *(DATA/s for s in SOURCES)):
        for split in ('train','valid','test'):
            for folder in ('images','labels'):
                if not (root/split/folder).is_dir():
                    raise FileNotFoundError(root/split/folder)
    photos = DATA/'mes_images'
    if not photos.is_dir():
        raise FileNotFoundError('Expected previous evaluation photos in data/mes_images')
    old_photos = sorted(p for p in photos.rglob('*') if p.is_file() and p.suffix.lower() in EXT)
    if not old_photos:
        raise ValueError('No previous evaluation photos found')
    rng = random.Random(SEED)
    holdout, retained = HashIndex(), HashIndex()
    print('Fingerprinting existing and reserved evaluation images...', flush=True)
    for root in (BASE, *(DATA/s for s in SOURCES)):
        for split in ('valid','test'):
            for p in images(root/split/'images'):
                add_reference(holdout,p,f'{root.name}/{split}')
    for p in old_photos:
        add_reference(holdout,p,'previous_photos')
    print('Fingerprinting original training images...', flush=True)
    originals = images(BASE/'train/images')
    for p in originals:
        add_reference(retained,p,'original_train')
    print('Copying original dataset unchanged...', flush=True)
    shutil.copytree(BASE, STAGE)
    manifest = []
    for p in originals:
        manifest.append([BASE.name,'train',p.name,p.name,'retained_original','','',''])
    stats, selected_classes, selected_targets, session_counts = Counter(), Counter(), Counter(), Counter()
    selected = defaultdict(list)
    try:
        for dataset in SOURCES:
            root = DATA/dataset
            names = names_for(root)
            if dataset == 'organic_extra' and (len(names)!=61 or not TARGET <= set(names)):
                raise ValueError('Unexpected organic_extra class list')
            if dataset == 'garbage_extra' and (len(names)!=10 or not GARBAGE_MAP.keys() <= set(names)):
                raise ValueError('Unexpected garbage_extra class list')
            candidates = images(root/'train/images')
            rng.shuffle(candidates)
            for i,p in enumerate(candidates,1):
                if i%2000==0:
                    print(f'{dataset}: {i}/{len(candidates)} scanned', flush=True)
                lbl = root/'train/labels'/(p.stem+'.txt')
                reason, out, target_text, converted_count, sha = '', '', '', '', ''
                anns, targets = None, None
                if not lbl.is_file():
                    reason = 'missing_label'
                else:
                    try:
                        raw, invalid, formats = parse_label(lbl,len(names))
                        converted_count = formats['polygon_lines_converted']
                        if invalid:
                            reason = 'invalid_annotation'
                        else:
                            anns, targets, reason = mapped_labels(dataset,raw,names)
                            reason = reason or ''
                    except (OSError, ValueError):
                        reason = 'unreadable_label'
                if targets:
                    target_text = ';'.join(targets)
                if not reason and STOCK.search(p.name):
                    reason = 'stock_filename_review'
                if not reason:
                    try:
                        sha, h = digest(p), dhash(p)
                    except (OSError, ValueError):
                        reason = 'unreadable_image'
                if not reason:
                    match = holdout.match(sha,source_name(p),h)
                    if match:
                        reason = 'reserved_'+match
                if not reason:
                    match = retained.match(sha,source_name(p),h)
                    if match:
                        reason = 'training_'+match
                if not reason:
                    # Prefer a rare target if an image has multiple relevant classes.
                    primary = min(targets,key=lambda n:(selected_targets[dataset,n],n))
                    if dataset=='organic_extra' and all(selected_targets[dataset,t]>=MAX_PER_TARGET for t in targets):
                        reason = 'target_cap'
                    elif session_counts[dataset,session(p),primary]>=MAX_PER_SESSION_CLASS:
                        reason = 'session_class_cap'
                if not reason:
                    out = f'{dataset}_{sha[:20]}{p.suffix.lower()}'
                    out_img = STAGE/'train/images'/out
                    out_lbl = STAGE/'train/labels'/(Path(out).stem+'.txt')
                    if out_img.exists() or out_lbl.exists():
                        raise RuntimeError('Unexpected output collision: '+out)
                    shutil.copy2(p,out_img)
                    write_labels(out_lbl,anns)
                    retained.add(sha,source_name(p),h,dataset)
                    reason = 'selected'
                    selected_targets.update((dataset,t) for t in targets)
                    session_counts[dataset,session(p),primary]+=1
                    selected_classes.update('organique' if c==0 else 'recyclable' for c in {a[0] for a in anns})
                    selected[dataset].append((p,anns,targets))
                stats[dataset,reason]+=1
                manifest.append([dataset,'train',p.name,out,reason,target_text,converted_count,sha])
        with (STAGE/'selection_manifest.csv').open('w',newline='',encoding='utf-8') as f:
            writer=csv.writer(f)
            writer.writerow(['source','split','original_filename','output_filename','decision','target_classes','polygon_lines_converted','sha256'])
            writer.writerows(manifest)
        for dataset in SOURCES:
            for name in ('README.dataset.txt','README.roboflow.txt','data.yaml'):
                src=DATA/dataset/name
                if src.is_file():
                    dst=STAGE/'attribution'/dataset/name
                    dst.parent.mkdir(parents=True,exist_ok=True)
                    shutil.copy2(src,dst)
        (STAGE/'attribution'/'SOURCES.md').write_text(
            'Original: GARBAGE CLASSIFICATION 3 v2; original README files retained.\n'
            'Organic Merged v2: https://universe.roboflow.com/tupt-ytg9d/organic-merged/dataset/2 (export lists CC BY 4.0).\n'
            'Garbage Identification v1: https://universe.roboflow.com/ce301-cqhh4/garbage-identification-wmdmq/dataset/1 (export lists CC BY 4.0).\n'
            'Changes: selected images, polygon-to-box conversion, class remapping, duplicate filtering.\n',encoding='utf-8')
        n=sum(len(v) for v in selected.values())
        if len(images(STAGE/'train/images')) != len(originals)+n:
            raise RuntimeError('Training image count mismatch')
        if len(list((STAGE/'train/labels').glob('*.txt'))) != len(originals)+n:
            raise RuntimeError('Training label count mismatch')
        summary={'original_train':len(originals),'extra_selected':{s:len(selected[s]) for s in SOURCES},
                 'total_train':len(originals)+n,'extra_image_class_counts':dict(selected_classes),
                 'selected_target_counts':{f'{s}/{t}':v for (s,t),v in sorted(selected_targets.items())},
                 'decisions':{s:{r:v for (ds,r),v in sorted(stats.items()) if ds==s} for s in SOURCES},
                 'seed':SEED,'target_cap':MAX_PER_TARGET,'session_class_cap':MAX_PER_SESSION_CLASS,'dhash_distance':HASH_DISTANCE}
        (STAGE/'selection_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
        REVIEW.mkdir(parents=True,exist_ok=True)
        for s,records in selected.items():
            contact(rng.sample(records,min(16,len(records))),REVIEW/f'{s}_selected.jpg')
        STAGE.rename(DEST)
        print('\n===== V3 SELECTION SUMMARY =====')
        print(json.dumps(summary,indent=2))
        print('Dataset:',DEST,'\nReview:',REVIEW,'\nOriginal valid/test unchanged.')
    except Exception:
        print(f'Build stopped. Partial data remains at {STAGE}; original data unchanged.')
        raise


if __name__=='__main__':
    main()
