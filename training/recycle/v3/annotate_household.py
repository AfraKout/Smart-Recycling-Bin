"""Local bounding-box annotator for the Smart Recycling Bin benchmark.
Run from repo root: python training/recycle/v3/annotate_household.py --split valid
No model inference. Writes only YOLO-format label files in the selected split.
"""
import argparse
import math
from pathlib import Path
import tkinter as tk
from tkinter import ttk, messagebox
from PIL import Image, ImageTk, ImageOps

CLASSES = ('BIODEGRADABLE', 'CARDBOARD', 'GLASS', 'METAL', 'PAPER', 'PLASTIC')
COLORS = ('#55ed70', '#ffb34f', '#44d9dc', '#f46c6c', '#c4a5ff', '#56a7ff')
EXT = {'.jpg', '.jpeg', '.png', '.webp', '.bmp'}


def parse_label(text):
    boxes = []
    for line in text.splitlines():
        if not line.strip():
            continue
        cls, cx, cy, w, h = map(float, line.split())
        if not all(math.isfinite(x) for x in (cls, cx, cy, w, h)):
            raise ValueError('Non-finite annotation')
        if cls != int(cls) or not 0 <= cls < len(CLASSES) or min(w, h) <= 0:
            raise ValueError('Invalid class or box size')
        x1, y1, x2, y2 = cx-w/2, cy-h/2, cx+w/2, cy+h/2
        if min(x1, y1) < -1e-6 or max(x2, y2) > 1+1e-6:
            raise ValueError('Box extends outside image')
        boxes.append((int(cls), max(0,x1), max(0,y1), min(1,x2), min(1,y2)))
    return boxes


def serialize(boxes):
    return ''.join(f'{c} {(x1+x2)/2:.10f} {(y1+y2)/2:.10f} {x2-x1:.10f} {y2-y1:.10f}\n' for c,x1,y1,x2,y2 in boxes)


class Annotator:
    def __init__(self, root, folder):
        self.root, self.folder = root, folder
        self.images = sorted(p for p in (folder/'images').iterdir() if p.is_file() and p.suffix.lower() in EXT)
        if not self.images:
            raise SystemExit('No images found')
        if len({p.stem.lower() for p in self.images}) != len(self.images):
            raise SystemExit('Duplicate image stems; label names would collide')
        self.labels = folder/'labels'
        self.labels.mkdir(exist_ok=True)
        self.index = next((i for i,p in enumerate(self.images) if not self.label_path(p).exists()), 0)
        self.boxes, self.dirty, self.start = [], False, None
        self.image = None
        self.scale = 1
        self.ox = self.oy = 0
        self.dw = self.dh = 1
        self.cls = tk.IntVar(value=0)
        self.status = tk.StringVar()
        self.info = tk.StringVar()
        root.title(f'Household benchmark | {folder.name}')
        root.geometry('1250x850')
        root.minsize(780, 520)
        ttk.Label(root, textvariable=self.info, padding=8, font=('Segoe UI', 12, 'bold')).pack(fill='x')
        bar = ttk.Frame(root, padding=5); bar.pack(fill='x')
        for c,name in enumerate(CLASSES):
            ttk.Radiobutton(bar, text=f'{c}  {name}', variable=self.cls, value=c).pack(side='left', padx=4)
        self.canvas = tk.Canvas(root, bg='#222222', highlightthickness=0, cursor='crosshair')
        self.canvas.pack(fill='both', expand=True, padx=8)
        self.canvas.bind('<Configure>', lambda e: self.redraw())
        self.canvas.bind('<ButtonPress-1>', self.press)
        self.canvas.bind('<B1-Motion>', self.drag)
        self.canvas.bind('<ButtonRelease-1>', self.release)
        buttons = ttk.Frame(root, padding=6); buttons.pack(fill='x')
        for name, fn in [('Previous', lambda: self.move(-1)), ('Undo last (U)', self.undo), ('Clear boxes', self.clear), ('Save (Ctrl+S)', self.save), ('Save & next (Enter)', self.save_next), ('Mark background & next (B)', self.background), ('Next / skip', lambda: self.move(1))]:
            ttk.Button(buttons, text=name, command=fn).pack(side='left', padx=3)
        ttk.Label(root, textvariable=self.status, padding=5).pack(fill='x')
        ttk.Label(root, text='Drag a box around each target object. 0–5 select class. U undo. Enter save & next. B confirms no target objects.', padding=5).pack(fill='x')
        for c in range(6):
            root.bind(str(c), lambda e,c=c: self.cls.set(c))
        root.bind('<u>', lambda e: self.undo())
        root.bind('<b>', lambda e: self.background())
        root.bind('<Control-s>', lambda e: self.save())
        root.bind('<Return>', lambda e: self.save_next())
        root.protocol('WM_DELETE_WINDOW', self.close)
        self.load()

    def label_path(self, image=None):
        return self.labels / ((image or self.images[self.index]).stem + '.txt')

    def load(self):
        p = self.images[self.index]
        with Image.open(p) as im:
            # Use raw pixel orientation, matching the project's PIL RGB loader.
            self.image = im.convert('RGB')
        path = self.label_path()
        self.boxes = parse_label(path.read_text(encoding='utf-8')) if path.exists() else []
        self.dirty, self.start = False, None
        self.update_status()
        self.redraw()

    def update_status(self):
        count = sum(self.label_path(p).exists() for p in self.images)
        self.info.set(f'{self.folder.name.upper()}  |  {self.index+1}/{len(self.images)}  |  {self.images[self.index].name}')
        state = 'UNSAVED changes' if self.dirty else ('Saved' if self.label_path().exists() else 'Not annotated')
        self.status.set(f'{count}/{len(self.images)} label files saved  |  {len(self.boxes)} boxes  |  {state}')

    def redraw(self):
        if self.image is None:
            return
        cw,ch = self.canvas.winfo_width(),self.canvas.winfo_height()
        if cw < 10 or ch < 10:
            return
        w,h = self.image.size
        self.scale = min((cw-8)/w,(ch-8)/h,1.0)
        self.dw,self.dh = max(1,round(w*self.scale)),max(1,round(h*self.scale))
        self.ox,self.oy = (cw-self.dw)/2,(ch-self.dh)/2
        self.tkimage = ImageTk.PhotoImage(self.image.resize((self.dw,self.dh),Image.Resampling.LANCZOS))
        self.canvas.delete('all')
        self.canvas.create_image(self.ox,self.oy,anchor='nw',image=self.tkimage)
        for i,(c,x1,y1,x2,y2) in enumerate(self.boxes,1):
            a,b = self.ox+x1*self.dw,self.oy+y1*self.dh
            d,e = self.ox+x2*self.dw,self.oy+y2*self.dh
            self.canvas.create_rectangle(a,b,d,e,outline=COLORS[c],width=2)
            tag = self.canvas.create_text(a+2,b+2,anchor='nw',text=f'{i}: {CLASSES[c]}',fill='black',font=('Segoe UI',10,'bold'))
            bg = self.canvas.create_rectangle(*self.canvas.bbox(tag),fill=COLORS[c],outline='')
            self.canvas.tag_lower(bg,tag)

    def point(self,e):
        return (min(1,max(0,(e.x-self.ox)/self.dw)),min(1,max(0,(e.y-self.oy)/self.dh)))

    def press(self,e):
        if self.ox <= e.x <= self.ox+self.dw and self.oy <= e.y <= self.oy+self.dh:
            self.start = self.point(e)
            self.drag_class = self.cls.get()

    def drag(self,e):
        if self.start is None: return
        x,y = self.point(e); a,b=self.start
        self.canvas.delete('preview')
        self.canvas.create_rectangle(self.ox+a*self.dw,self.oy+b*self.dh,self.ox+x*self.dw,self.oy+y*self.dh,outline=COLORS[self.drag_class],width=2,tags='preview')

    def release(self,e):
        if self.start is None: return
        a,b=self.start; x,y=self.point(e); self.start=None
        if abs(x-a)*self.dw >= 3 and abs(y-b)*self.dh >= 3:
            self.boxes.append((self.drag_class,min(a,x),min(b,y),max(a,x),max(b,y)))
            self.dirty=True
        self.redraw(); self.update_status()

    def undo(self):
        if self.boxes:
            self.boxes.pop(); self.dirty=True; self.redraw(); self.update_status()

    def clear(self):
        if self.boxes and messagebox.askyesno('Clear','Remove all boxes from this image?'):
            self.boxes=[]; self.dirty=True; self.redraw(); self.update_status()

    def save(self, allow_empty=False):
        if not self.boxes and not allow_empty:
            if not messagebox.askyesno('Empty annotation','Confirm this image has NO target waste objects?'):
                return False
        path=self.label_path()
        tmp=path.with_suffix('.tmp')
        tmp.write_text(serialize(self.boxes),encoding='utf-8')
        tmp.replace(path)
        self.dirty=False; self.update_status(); return True

    def save_next(self):
        if self.save(): self.move(1)

    def background(self):
        if self.boxes:
            messagebox.showwarning('Existing boxes','Clear the boxes first if this is genuinely a background image.'); return
        if messagebox.askyesno('Background','Confirm no organic or recyclable target objects are visible?'):
            if self.save(allow_empty=True): self.move(1)

    def can_leave(self):
        if not self.dirty: return True
        answer=messagebox.askyesnocancel('Unsaved boxes','Save changes before leaving?')
        if answer is None: return False
        return self.save() if answer else True

    def move(self,step):
        new=self.index+step
        if not 0 <= new < len(self.images):
            if step>0:
                messagebox.showinfo('End of split',self.status.get())
            return
        if self.can_leave():
            self.index=new; self.load()

    def close(self):
        if self.can_leave(): self.root.destroy()


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,default=Path('data/household_benchmark'))
    p.add_argument('--split',choices=['valid','test'],default='valid')
    a=p.parse_args()
    folder=a.data/a.split
    if not (folder/'images').is_dir(): raise SystemExit(f'Missing images directory: {folder / "images"}')
    root=tk.Tk(); Annotator(root,folder); root.mainloop()

if __name__=='__main__': main()
