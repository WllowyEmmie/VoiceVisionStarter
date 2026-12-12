"""Run this file to open the local incident log. No network or background capture."""
import io
import time
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import sounddevice as sd
from PIL import Image, ImageOps, ImageTk, ImageDraw
import incident_store as store
from analysis_types import IncidentAnalysis


def record(seconds):
    out = io.BytesIO()
    with wave.open(out, 'wb') as wav:
        wav.setparams((1, 2, 16000, 0, 'NONE', 'not compressed'))
        with sd.RawInputStream(channels=1, samplerate=16000, dtype='int16') as mic:
            for _ in range(seconds * 10):
                chunk, overflow = mic.read(1600)
                if overflow:
                    raise RuntimeError('Microphone audio was interrupted. Please retry.')
                wav.writeframes(chunk)
    return out.getvalue()


def play(data):
    with wave.open(io.BytesIO(data), 'rb') as wav:
        # Use the same Realtek output as the earlier successful audio test.
        with sd.RawOutputStream(device=5, channels=wav.getnchannels(), samplerate=wav.getframerate(), dtype='int16') as speaker:
            speaker.write(wav.readframes(wav.getnframes()))


def preview(data, detections=()):
    with Image.open(io.BytesIO(data), formats=['JPEG', 'PNG']) as img:
        if img.width * img.height > 20_000_000:
            raise ValueError('Choose an image of at most 20 megapixels.')
        suffix = '.jpg' if img.format == 'JPEG' else '.png'
        frame = ImageOps.exif_transpose(img).convert('RGB')
        frame.thumbnail((420, 210))
        draw = ImageDraw.Draw(frame)
        for index, det in enumerate(detections, 1):
            x, y, x2, y2 = det['box']
            x, x2 = (int(v * (frame.width-1)) for v in (x, x2))
            y, y2 = (int(v * (frame.height-1)) for v in (y, y2))
            draw.rectangle((x, y, x2, y2), outline='#ffcc00', width=2)
            draw.text((x+1, y+1), str(index), fill='white', stroke_width=1, stroke_fill='black')
        return ImageTk.PhotoImage(frame), suffix


class IncidentApp:
    def __init__(self, root):
        self.root = root
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.busy = False
        self.audio: bytes | None = None
        self.image: bytes | None = None
        self.photo: ImageTk.PhotoImage | None = None
        self.open_id: str | None = None
        self.suffix = ''
        self.dirty = False
        self.title = tk.StringVar()
        self.query = tk.StringVar()
        self.status = tk.StringVar(value='New draft. Nothing is recorded automatically.')
        root.title('Voice Vision — Local Incident Log')
        root.protocol('WM_DELETE_WINDOW', self.close)
        main = ttk.Frame(root, padding=12)
        main.pack(fill='both', expand=True)
        left, right = ttk.Frame(main), ttk.Frame(main)
        left.grid(row=0, column=0, sticky='ns', padx=(0, 12)); right.grid(row=0, column=1, sticky='n')
        ttk.Label(left, text='Saved incidents (UTC)').pack(anchor='w')
        searchbox = ttk.Entry(left, textvariable=self.query); searchbox.pack(fill='x')
        searchbox.bind('<Return>', lambda _: self.refresh())
        ttk.Button(left, text='Search by title', command=self.refresh).pack(fill='x')
        self.items = tk.Listbox(left, width=45, height=16, exportselection=False); self.items.pack()
        self.items.bind('<Double-Button-1>', lambda _: self.reopen())
        ttk.Button(left, text='Open selected', command=self.reopen).pack(fill='x')
        ttk.Button(left, text='New incident / discard draft', command=self.new).pack(fill='x')
        ttk.Label(right, text='Incident title').pack(anchor='w')
        self.entry = ttk.Entry(right, textvariable=self.title, width=52); self.entry.pack(fill='x')
        self.entry.bind('<KeyRelease>', lambda _: setattr(self, 'dirty', True) if not self.open_id else None)
        self.controls = {}
        for name, action in [('Record / retry (10 seconds)', self.capture), ('Play voice note', self.listen), ('Attach / replace image', self.attach), ('Save incident', self.save), ('Delete opened incident', self.remove)]:
            self.controls[name] = ttk.Button(right, text=name, command=action); self.controls[name].pack(fill='x', pady=2)
        self.analysis: IncidentAnalysis = {'voice': None, 'vision': None}
        self.tabs = ttk.Notebook(right); self.tabs.pack(fill='both')
        photo_tab, voice_tab = ttk.Frame(self.tabs), ttk.Frame(self.tabs)
        self.tabs.add(photo_tab, text='Image review'); self.tabs.add(voice_tab, text='Voice transcript')
        self.detect_btn = ttk.Button(photo_tab, text='Analyze image locally', command=self.detect); self.detect_btn.pack(fill='x')
        self.pic = ttk.Label(photo_tab, text='No image attached'); self.pic.pack(pady=4)
        self.objects = tk.Listbox(photo_tab, height=4, exportselection=False); self.objects.pack(fill='x')
        self.dismiss = ttk.Button(photo_tab, text='Dismiss selected detection', command=self.drop_object); self.dismiss.pack(fill='x')
        self.transcribe_btn = ttk.Button(voice_tab, text='Transcribe recorded note locally', command=self.transcribe); self.transcribe_btn.pack(fill='x')
        ttk.Label(voice_tab, text='Review or correct the transcript before saving.').pack()
        self.words = tk.Text(voice_tab, width=46, height=6, wrap='word'); self.words.pack(fill='x')
        ttk.Label(main, textvariable=self.status, wraplength=650).grid(row=1, columnspan=2, sticky='w', pady=8)
        self.ids: list[str] = []
        self.refresh(); self.update()

    def update(self):
        for name, enabled in zip(self.controls, (not self.open_id, bool(self.audio), not self.open_id, not self.open_id and self.audio and self.image, self.open_id)):
            self.controls[name].configure(state='normal' if enabled and not self.busy else 'disabled')
        self.entry.configure(state='readonly' if self.open_id or self.busy else 'normal')
        editable = not self.busy and not self.open_id
        for widget, ok in ((self.detect_btn,self.image),(self.transcribe_btn,self.audio),(self.dismiss,self.analysis['vision'] and self.analysis['vision']['detections']),(self.words,self.analysis['voice'] is not None)):
            widget.configure(state='normal' if editable and ok else 'disabled')

    def error(self, exc):
        messagebox.showerror('Incident log', str(exc), parent=self.root)

    def refresh(self):
        try:
            rows = store.search(self.query.get().strip())
            self.items.delete(0, 'end'); self.ids = []
            for ident, title, stamp in rows:
                self.items.insert('end', f'{stamp}  {title}'); self.ids.append(ident)
        except Exception as exc:
            self.error(exc)

    def discard_ok(self):
        return not self.busy and (self.open_id or not (self.dirty or self.title.get()) or messagebox.askyesno('Discard draft?', 'Discard this unsaved incident?'))

    def new(self):
        if self.discard_ok():
            self.reset()

    def reset(self):
        self.open_id = self.audio = self.image = self.photo = None
        self.analysis = {'voice': None, 'vision': None}; self.objects.delete(0,'end'); self.set_words('')
        self.title.set(''); self.dirty = False
        self.pic.configure(image='', text='No image attached'); self.status.set('New draft. Nothing saved yet.'); self.update()

    def audio_task(self, func, done, duration=None, message='Playing voice note…'):
        self.busy = True; self.update()
        start = time.monotonic(); future = self.pool.submit(func)
        def poll():
            if not future.done():
                self.status.set(f'Recording: {max(1, duration - int(time.monotonic()-start))}s remaining' if duration else message)
                self.root.after(100, poll); return
            self.busy = False
            try:
                done(future.result())
            except Exception as exc:
                self.status.set('Operation failed; your draft is unchanged.'); self.error(exc)
            self.update()
        poll()

    def capture(self):
        def received(data):
            self.audio = data; self.analysis['voice'] = None; self.set_words(''); self.tabs.select(1); self.dirty = True; self.status.set('Voice note ready to review. Not saved yet.')
        self.audio_task(lambda: record(10), received, 10)

    def listen(self):
        self.audio_task(lambda: play(self.audio), lambda _: self.status.set('Playback finished.'))

    def attach(self):
        name = filedialog.askopenfilename(filetypes=[('Images', '*.png *.jpg *.jpeg')])
        if not name: return
        try:
            with Path(name).open('rb') as f: data = f.read(20 * 1024**2 + 1)
            if len(data) > 20 * 1024**2: raise ValueError('Choose an image under 20 MiB.')
            photo, suffix = preview(data)
            self.analysis['vision'] = None; self.objects.delete(0, 'end'); self.tabs.select(0)
            self.photo, self.image, self.suffix = photo, data, suffix
            self.pic.configure(image=photo, text=''); self.dirty = True
            self.status.set('Preview ready. Save keeps the original image, including metadata.'); self.update()
        except Exception as exc: self.error(exc)

    def set_words(self, text):
        self.words.configure(state='normal'); self.words.delete('1.0','end'); self.words.insert('1.0',text)

    def transcribe(self):
        from voice_service import transcribe_note
        def done(result):
            model, text = result; self.analysis['voice'] = {'model':model, 'text':text}; self.set_words(text); self.dirty = True
            self.status.set('Review transcript before saving.' if text else 'No speech recognized.')
        self.audio_task(lambda: transcribe_note(self.audio), done, message='Transcribing locally…')

    def render_objects(self):
        info = self.analysis['vision']; objs = info['detections'] if info else []
        self.photo, self.suffix = preview(self.image, objs); self.pic.configure(image=self.photo,text='')
        self.objects.delete(0,'end')
        for i,obj in enumerate(objs,1): self.objects.insert('end', f"{i}. {obj['label']} ({obj['confidence']:.0%})")
        if info is not None and not objs: self.objects.insert('end','No retained detections.')

    def detect(self):
        image = self.image
        if image is None:
            return self.error('Attach an image before running detection.')
        def run():
            from vision_service import detect_image
            return detect_image(image)
        def done(result):
            model, objects = result; self.analysis['vision'] = {'model':model,'detections':objects}; self.render_objects(); self.dirty = True
            self.status.set('Review detections; dismiss incorrect ones before saving.' if objects else 'Analysis complete: no supported objects detected.')
        self.audio_task(run, done, message='Analyzing image locally…')

    def drop_object(self):
        selected = self.objects.curselection()
        vision = self.analysis['vision']
        if selected and vision is not None and selected[0] < len(vision['detections']):
            del vision['detections'][selected[0]]; self.render_objects(); self.dirty=True; self.update()

    def save(self):
        title = self.title.get().strip()
        if not title: return self.error('Give the incident a title before saving.')
        audio, image = self.audio, self.image
        if audio is None or image is None:
            return self.error('Record a voice note and attach an image before saving.')
        try:
            if self.analysis['voice'] is not None: self.analysis['voice']['text'] = self.words.get('1.0','end-1c').strip()
            self.open_id = store.save(title, audio, image, self.suffix, analysis=self.analysis)
        except Exception as exc: return self.error(exc)
        self.dirty = False; self.status.set('Saved locally.'); self.query.set(''); self.refresh(); self.update()

    def reopen(self):
        selection = self.items.curselection()
        if not selection or not self.discard_ok(): return
        try:
            ident = self.ids[selection[0]]
            title, audio, image = store.load(ident); analysis = store.load_analysis(ident); photo, suffix = preview(image)
        except Exception as exc: return self.error(exc)
        self.open_id, self.audio, self.image, self.photo, self.suffix = ident, audio, image, photo, suffix
        self.analysis = analysis; self.render_objects(); self.set_words(analysis['voice']['text'] if analysis['voice'] is not None else ''); self.tabs.select(0)
        self.title.set(title); self.dirty = False
        self.status.set('Opened saved incident. Use Play voice note to listen.'); self.update()

    def remove(self):
        ident = self.open_id
        if ident is None:
            return self.error('Open a saved incident before deleting it.')
        if messagebox.askyesno('Delete incident?', 'Delete this saved incident and its stored media copies?'):
            try:
                if not store.delete(ident):
                    return self.error('This incident no longer exists.')
            except Exception as exc: return self.error(exc)
            self.reset(); self.refresh(); self.status.set('Deleted incident.')

    def close(self):
        if self.discard_ok():
            self.pool.shutdown(wait=False); self.root.destroy()


if __name__ == '__main__':
    root = tk.Tk(); IncidentApp(root); root.mainloop()
