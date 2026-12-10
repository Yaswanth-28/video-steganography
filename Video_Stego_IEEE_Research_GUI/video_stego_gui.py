#!/usr/bin/env python3
"""Local Tkinter GUI for keyed scalar DCT-QIM video-steganography study.

Features: embed/extract actual UTF-8 text via lossless FFV1 and sidecar metadata,
optional H.264/H.265 attack preview, launch the paper's reproducibility
benchmark, open the original IEEE PDF/LaTeX. Research/demo software, not a
cryptographic or covert-security product.
"""
from __future__ import annotations

import csv
import json
import os
import queue
import shutil
import subprocess
import sys
import threading
from datetime import datetime
from pathlib import Path

import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext, ttk

from gui_engine import embed_text, extract_text

ROOT = Path(__file__).resolve().parent
PAPER = ROOT / 'paper'
DEMO_RESULTS = ROOT / 'results_example' / 'summary_results.csv'
OUT = ROOT / 'gui_outputs'
BLUE = '#2854AE'
BG = '#f5f7fb'


def show_file(path):
    path = str(path)
    if sys.platform == 'darwin':
        subprocess.Popen(['open', path])
    elif sys.platform.startswith('win'):
        os.startfile(path)  # type: ignore[attr-defined]
    else:
        subprocess.Popen(['xdg-open', path])


class ResearchApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title('IEEE Video Steganography | Six-Page Research GUI')
        self.root.geometry('1050x850')
        self.root.minsize(900, 700)
        self.root.configure(background=BG)
        self.messages = queue.Queue()
        self.busy = False
        self.latest_output = OUT
        OUT.mkdir(exist_ok=True)
        self._styles()
        self._layout()
        self.root.after(120, self._poll)

    def _styles(self):
        s = ttk.Style()
        if 'clam' in s.theme_names() and sys.platform != 'darwin':
            s.theme_use('clam')
        s.configure('Main.TFrame', background=BG)
        s.configure('Header.TLabel', background=BG, foreground='#17233a', font=('Helvetica', 21, 'bold'))
        s.configure('Sub.TLabel', background=BG, foreground='#55657c', font=('Helvetica', 10))
        s.configure('Label.TLabel', font=('Helvetica', 10))
        s.configure('Primary.TButton', font=('Helvetica', 11, 'bold'), padding=(14, 8))
        s.configure('TNotebook.Tab', padding=(16, 9))

    def _layout(self):
        header = ttk.Frame(self.root, style='Main.TFrame', padding=(22, 17, 22, 10))
        header.pack(fill='x')
        ttk.Label(header, text='Video Steganography Research Studio', style='Header.TLabel').pack(anchor='w')
        ttk.Label(header, text='IEEE six-page study  •  Embed / extract  •  4-way HEVC comparison  •  Measured results',
                  style='Sub.TLabel').pack(anchor='w', pady=(4, 0))
        footer = ttk.Frame(self.root, style='Main.TFrame', padding=(19, 3, 19, 8))
        footer.pack(fill='both', side='bottom')
        ttk.Label(footer, text='Activity log', style='Sub.TLabel').pack(anchor='w')
        self.log_box = scrolledtext.ScrolledText(footer, height=2, wrap='word', font=('Menlo', 9))
        self.log_box.pack(fill='both', expand=False, pady=(4, 0))
        self.log_box.configure(state='disabled')
        self.status = tk.StringVar(value='Ready. Select a video to begin.')
        ttk.Label(footer, textvariable=self.status, style='Sub.TLabel').pack(anchor='w', pady=(6, 0))

        self.tabs = ttk.Notebook(self.root)
        self.tabs.pack(fill='both', expand=True, padx=19, pady=(3, 7))
        self.embed_tab = ttk.Frame(self.tabs, padding=17)
        self.extract_tab = ttk.Frame(self.tabs, padding=17)
        self.bench_tab = ttk.Frame(self.tabs, padding=17)
        self.results_tab = ttk.Frame(self.tabs, padding=17)
        self.paper_tab = ttk.Frame(self.tabs, padding=17)
        for page, title in ((self.embed_tab, 'Embed message'), (self.extract_tab, 'Extract message'),
                            (self.bench_tab, 'Compare methods'), (self.results_tab, 'Results explorer'), (self.paper_tab, 'Research paper')):
            self.tabs.add(page, text=title)
        self._embed_controls()
        self._extract_controls()
        self._bench_controls()
        self._results_controls()
        self._paper_controls()

    def _file_picker(self, parent, row, label, var, types=None, is_dir=False):
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky='w', pady=8)
        ttk.Entry(parent, textvariable=var).grid(row=row, column=1, sticky='ew', padx=(9, 8), pady=8)
        def browse():
            p = (filedialog.askdirectory() if is_dir else filedialog.askopenfilename(
                filetypes=types or [('Video files', '*.mkv *.mp4 *.avi *.mov'), ('All files', '*')]))
            if p: var.set(p)
        ttk.Button(parent, text='Browse…', command=browse).grid(row=row, column=2, pady=8)

    def _embed_controls(self):
        p = self.embed_tab
        p.columnconfigure(1, weight=1)
        self.video_in = tk.StringVar()
        self.out_dir = tk.StringVar(value=str(OUT))
        self.pass_in = tk.StringVar()
        self.frames = tk.StringVar(value='32')
        self.size = tk.StringVar(value='192')
        self.bpf = tk.StringVar(value='50')
        self.step = tk.StringVar(value='256')
        self.interleaver_in = tk.StringVar(value='frame_diverse')
        self.decoder_in = tk.StringVar(value='confidence')
        self.attack_enabled = tk.BooleanVar(value=False)
        self.attack_codec = tk.StringVar(value='libx265')
        self.attack_crf = tk.StringVar(value='25')
        self._file_picker(p, 0, 'Cover video', self.video_in)
        ttk.Button(p, text='Create demo cover', command=self._create_demo_cover).grid(row=0, column=3, sticky='w', padx=(6, 0))
        self._file_picker(p, 1, 'Save results in', self.out_dir, is_dir=True)
        ttk.Label(p, text='Message (short UTF-8 text)').grid(row=2, column=0, sticky='nw', pady=8)
        self.message_in = tk.Text(p, width=49, height=4, wrap='word')
        self.message_in.grid(row=2, column=1, columnspan=2, sticky='nsew', pady=8)
        ttk.Label(p, text='Passphrase (not saved)').grid(row=3, column=0, sticky='w', pady=8)
        ttk.Entry(p, textvariable=self.pass_in, show='●').grid(row=3, column=1, columnspan=2, sticky='ew', pady=8)
        opts = ttk.LabelFrame(p, text='Embedding settings', padding=12)
        opts.grid(row=4, column=0, columnspan=3, sticky='ew', pady=(14, 8))
        for i, (title, variable) in enumerate((('Frames', self.frames), ('Size', self.size),
                                                ('Physical bpf', self.bpf), ('QIM step', self.step))):
            ttk.Label(opts, text=title).grid(row=0, column=2*i, padx=(4, 3), pady=4)
            ttk.Entry(opts, textvariable=variable, width=6).grid(row=0, column=2*i+1, padx=(0, 8), pady=4)
        ttk.Label(opts, text='Interleaving').grid(row=1, column=0, columnspan=2, sticky='w', pady=(10, 3))
        ttk.Combobox(opts, textvariable=self.interleaver_in, values=('random', 'frame_diverse'),
                     state='readonly', width=18).grid(row=1, column=2, columnspan=2, sticky='w', pady=(10, 3))
        ttk.Label(opts, text='Decoder').grid(row=1, column=4, sticky='e', pady=(10, 3))
        ttk.Combobox(opts, textvariable=self.decoder_in, values=('majority', 'confidence'),
                     state='readonly', width=17).grid(row=1, column=5, columnspan=3, sticky='w', pady=(10, 3))
        ttk.Checkbutton(p, text='Also create a compressed video test', variable=self.attack_enabled).grid(
            row=5, column=0, columnspan=3, sticky='w', pady=(8, 7))
        attack = ttk.Frame(p)
        attack.grid(row=6, column=0, columnspan=3, sticky='w', pady=(0, 12))
        ttk.Label(attack, text='Codec').pack(side='left')
        ttk.Combobox(attack, textvariable=self.attack_codec, values=('libx265', 'libx264'),
                     state='readonly', width=11).pack(side='left', padx=(7, 20))
        ttk.Label(attack, text='CRF').pack(side='left')
        ttk.Combobox(attack, textvariable=self.attack_crf, values=('18', '23', '25', '28'),
                     width=6).pack(side='left', padx=7)
        ttk.Button(p, text='Embed message and verify CRC', command=self._embed,
                   style='Primary.TButton').grid(row=7, column=0, columnspan=3, sticky='ew', pady=(4, 10))
        ttk.Label(p, text='With the default 32 frames × 50 carriers/frame, the maximum is 36 UTF-8 bytes. '
                  'Embedding does not encrypt the message.', wraplength=700,
                  foreground='#6b5060').grid(row=8, column=0, columnspan=3, sticky='w')

    def _extract_controls(self):
        p = self.extract_tab
        p.columnconfigure(1, weight=1)
        self.video_out = tk.StringVar()
        self.meta_out = tk.StringVar()
        self.pass_out = tk.StringVar()
        self._file_picker(p, 0, 'Stego / compressed video', self.video_out)
        self._file_picker(p, 1, 'Matching .json metadata', self.meta_out,
                          types=[('JSON metadata', '*.json'), ('All files', '*')])
        def fill_meta(*_):
            v = self.video_out.get()
            if v and not self.meta_out.get():
                candidate = Path(v).with_suffix('.json')
                if candidate.is_file(): self.meta_out.set(str(candidate))
        self.video_out.trace_add('write', fill_meta)
        ttk.Label(p, text='Passphrase').grid(row=2, column=0, sticky='w', pady=9)
        ttk.Entry(p, textvariable=self.pass_out, show='●').grid(row=2, column=1, columnspan=2, sticky='ew')
        ttk.Button(p, text='Extract text and check CRC', command=self._extract,
                   style='Primary.TButton').grid(row=3, column=0, columnspan=3, sticky='ew', pady=(17, 12))
        ttk.Label(p, text='Recovered text (shown only when CRC passes)').grid(
            row=4, column=0, columnspan=3, sticky='w')
        self.extracted = scrolledtext.ScrolledText(p, height=10, wrap='word', font=('Menlo', 11))
        self.extracted.grid(row=5, column=0, columnspan=3, sticky='nsew', pady=7)
        p.rowconfigure(5, weight=1)
        ttk.Label(p, text='Use the .json file saved beside the corresponding video. '
                  'Without the original key and known payload length, extraction is not blind.',
                  wraplength=650, foreground='#6b5060').grid(row=6, column=0, columnspan=3, sticky='w')

    def _bench_controls(self):
        p = self.bench_tab
        p.columnconfigure(1, weight=1)
        self.bench_video = tk.StringVar()
        self.bench_seed = tk.StringVar(value='7')
        self.bench_seeds = tk.StringVar(value='7 11 23')
        self.bench_synthetic = tk.BooleanVar(value=False)
        self.bench_step = tk.StringVar(value='256')
        self.bench_crfs = tk.StringVar(value='25 28')
        self.bench_coding = tk.StringVar(value='rep5')
        self._file_picker(p, 0, 'Test input video', self.bench_video)
        for row, (label, var) in enumerate((('Seed', self.bench_seed), ('QIM step', self.bench_step),
                                           ('CRFs (space-separated)', self.bench_crfs),
                                           ('Coding', self.bench_coding)), start=1):
            ttk.Label(p, text=label).grid(row=row, column=0, sticky='w', pady=10)
            if label == 'Coding':
                ttk.Combobox(p, textvariable=var, values=('rep5', 'conv'),
                             state='readonly').grid(row=row, column=1, sticky='ew', pady=10)
            else:
                ttk.Entry(p, textvariable=var).grid(row=row, column=1, sticky='ew', pady=10)
        ttk.Button(p, text='Run Version 5 research benchmark', style='Primary.TButton',
                   command=self._benchmark).grid(row=5, column=0, columnspan=3, sticky='ew', pady=(16, 10))
        ttk.Label(p, text='Runs the original qim_v5_pilot.py at 32 frames, 192×192, 50 physical bits/frame, '
                  '288 useful message bits, H.265, baseline mode. Each experiment writes a CSV and video '
                  'in a new run folder.', wraplength=680).grid(row=6, column=0, columnspan=3, sticky='w')
        ttk.Label(p, text='Ablation: random + majority; frame-diverse + majority; random + confidence; frame-diverse + confidence. Same carriers and payload.',
                  wraplength=760).grid(row=7, column=0, columnspan=3, sticky='w', pady=(14, 6))
        details = ttk.Frame(p)
        details.grid(row=8, column=0, columnspan=3, sticky='ew', pady=(4, 6))
        ttk.Label(details, text='Repeated seeds').pack(side='left')
        ttk.Entry(details, textvariable=self.bench_seeds, width=20).pack(side='left', padx=12)
        ttk.Checkbutton(details, text='Use synthetic demo clip (development only)',
                        variable=self.bench_synthetic).pack(side='left', padx=(6, 0))
        ttk.Button(p, text='Run four-method HEVC comparison', command=self._novel_benchmark,
                   style='Primary.TButton').grid(row=9, column=0, columnspan=3, sticky='ew', pady=7)
        ttk.Button(p, text='Open GUI output folder', command=lambda: show_file(OUT)).grid(
            row=10, column=0, columnspan=3, sticky='w', pady=14)


    def _results_controls(self):
        p = self.results_tab
        p.columnconfigure(0, weight=1)
        ttk.Label(p, text='Four-method comparison', font=('Helvetica', 15, 'bold')).grid(
            row=0, column=0, sticky='w', pady=(4, 4))
        ttk.Label(p, text='Explore results from the included synthetic pilot or your own new experiment. The included results are NOT held-out real-video validation.',
                  wraplength=800, foreground='#6b5060').grid(row=1, column=0, sticky='w', pady=(2, 9))
        top = ttk.Frame(p)
        top.grid(row=2, column=0, sticky='ew', pady=(0, 12))
        self.results_path = tk.StringVar(value=str(DEMO_RESULTS))
        ttk.Entry(top, textvariable=self.results_path).pack(side='left', fill='x', expand=True)
        ttk.Button(top, text='Choose CSV…', command=self._choose_results).pack(side='left', padx=(8, 0))
        ttk.Button(top, text='Load data', command=self._load_results).pack(side='left', padx=(8, 0))
        view = ttk.Frame(p)
        view.grid(row=3, column=0, sticky='nsew')
        p.rowconfigure(3, weight=1)
        columns = ('method', 'codec', 'crf', 'trials', 'ber', 'recovery', 'psnr', 'ssim')
        self.results_grid = ttk.Treeview(view, columns=columns, show='headings', height=7)
        headings = {'method':'Method','codec':'Codec','crf':'CRF','trials':'Trials',
                    'ber':'Message BER','recovery':'Exact + CRC','psnr':'PSNR (dB)','ssim':'SSIM'}
        widths = {'method':190,'codec':75,'crf':55,'trials':65,'ber':104,'recovery':105,'psnr':92,'ssim':72}
        for col in columns:
            self.results_grid.heading(col, text=headings[col])
            self.results_grid.column(col, width=widths[col], anchor=('w' if col=='method' else 'center'),
                                     stretch=(col=='method'))
        self.results_grid.pack(fill='x', expand=False)
        self.results_grid.bind('<<TreeviewSelect>>', lambda *_: self._draw_results_plot())
        self.plot_canvas = tk.Canvas(view, height=160, bg='#ffffff', highlightthickness=1,
                                     highlightbackground='#d9e0ec')
        self.plot_canvas.pack(fill='both', expand=True, pady=(12, 0))
        self.plot_canvas.bind('<Configure>', lambda *_: self._draw_results_plot())
        self.rows_for_plot = []
        self.plot_crf = tk.StringVar(value='28')
        control = ttk.Frame(p)
        control.grid(row=4, column=0, sticky='w', pady=(8, 3))
        ttk.Label(control, text='Plot CRF').pack(side='left', padx=(0, 7))
        self.crf_options = ttk.Combobox(control, textvariable=self.plot_crf,
                                        values=('25', '28'), state='readonly', width=8)
        self.crf_options.pack(side='left')
        self.crf_options.bind('<<ComboboxSelected>>', lambda *_: self._draw_results_plot())
        ttk.Button(control, text='Open CSV', command=self._open_results).pack(side='left', padx=(16, 0))
        ttk.Label(p, text='Bars are recovered-message bit error rates, not packet success rates. Lower is better. Compare methods within the same dataset and CRF.',
                  wraplength=820, foreground='#4d6075').grid(row=5, column=0, sticky='w', pady=(4, 2))
        self._load_results()
    
    def _choose_results(self):
        chosen = filedialog.askopenfilename(title='Choose summary_results.csv',
                     filetypes=[('CSV results','*.csv'),('All files','*')])
        if chosen:
            self.results_path.set(chosen)
            self._load_results()
    
    def _open_results(self):
        selected = Path(self.results_path.get()).expanduser()
        if selected.is_file():
            show_file(selected)
        else:
            messagebox.showerror('Missing CSV', 'Choose a valid results file first.')
    
    def _load_results(self):
        file = Path(self.results_path.get()).expanduser()
        try:
            with file.open(newline='', encoding='utf-8-sig') as handle:
                data = list(csv.DictReader(handle))
            needed = {'interleaver','decoder','codec','crf','valid_trials',
                      'pooled_ber','exact_and_crc_passes','mean_embedding_psnr_db','mean_embedding_ssim'}
            if not data or not needed.issubset(data[0]):
                raise ValueError('Expected a four-method summary_results.csv file.')
            self.rows_for_plot = data
            for item in self.results_grid.get_children():
                self.results_grid.delete(item)
            for row in data:
                method = row['interleaver'].replace('frame_diverse','Frame-diverse').replace('random','Random')
                method += ' + ' + row['decoder'].title()
                fmt = lambda key,digits: ('—' if row.get(key,'') == '' else f'{float(row[key]):.{digits}f}')
                self.results_grid.insert('', 'end', values=(method, row['codec'], row['crf'],
                    row['valid_trials'], f'{100*float(row["pooled_ber"]):.3f}%',
                    f'{row["exact_and_crc_passes"]}/{row["valid_trials"]}',
                    fmt('mean_embedding_psnr_db',2), fmt('mean_embedding_ssim',4)))
            crfs=sorted({str(row['crf']) for row in data},key=lambda x:float(x))
            self.crf_options['values']=crfs
            if self.plot_crf.get() not in crfs:
                self.plot_crf.set(crfs[0])
            self._draw_results_plot()
            if hasattr(self, 'status'):
                self.status.set('Loaded results from '+file.name)
        except Exception as exc:
            self.rows_for_plot=[]
            if hasattr(self, 'log_box'):
                self._log('Unable to load results: '+str(exc))
            else:
                messagebox.showerror('Results file', str(exc))
    
    def _draw_results_plot(self):
        if not hasattr(self,'plot_canvas'): return
        c = self.plot_canvas
        c.delete('all')
        w=max(c.winfo_width(), 620)
        h=max(c.winfo_height(), 120)
        data=[r for r in self.rows_for_plot if str(r['crf'])==self.plot_crf.get()
              and r.get('pooled_ber','')!='']
        if not data:
            c.create_text(w//2,h//2,text='No plot data for this CRF',fill='#627088')
            return
        data.sort(key=lambda x:(x['interleaver']!='random',x['decoder']!='majority'))
        values=[100*float(r['pooled_ber']) for r in data]
        maximum=max(values+[0.01])*1.22
        left=245; right=w-85; top=20; bottom=h-25
        bar_h=max(14,min(28,(bottom-top)//max(len(data)*2,1)))
        for i,(r,val) in enumerate(zip(data,values)):
            center=top+(i+.5)*(bottom-top)/len(data)
            name=('Frame-diverse' if r['interleaver']=='frame_diverse' else 'Random')+' + '+r['decoder'].title()
            c.create_text(left-12,center,text=name,anchor='e',font=('Helvetica',10),fill='#26374a')
            width=(right-left)*val/maximum
            fill='#3267b3' if r['interleaver']=='random' else '#21857f'
            c.create_rectangle(left,center-bar_h/2,left+max(1,width),center+bar_h/2,
                               fill=fill,outline='')
            c.create_text(min(w-8,left+width+8),center,text=f'{val:.3f}%',
                          anchor='w',font=('Helvetica',10,'bold'),fill='#26374a')
        c.create_line(left,top-8,left,bottom+8,fill='#d2dae6')
        c.create_text(left, h-8, text='Recovered-message BER (%)  •  lower is better',
                      anchor='w',font=('Helvetica',9),fill='#7d8595')
    
    def _paper_controls(self):
        p = self.paper_tab
        ttk.Label(p, text='Six-page IEEE research draft', font=('Helvetica', 16, 'bold')).pack(anchor='w', pady=(8, 7))
        ttk.Label(p, text='Keyed Scalar DCT–QIM and Frame-Diverse Confidence Decoding under HEVC Recompression',
                  font=('Helvetica',11), wraplength=780).pack(anchor='w', pady=(0, 16))
        ttk.Label(p, text='Open the manuscript or the editable Overleaf source:',
                  foreground='#526273').pack(anchor='w', pady=(0, 8))
        for name, target in (('Open 6-page IEEE PDF', PAPER / 'IEEE_Six_Page_Extended_Research_Paper.pdf'),
                             ('Open IEEE LaTeX source', PAPER / 'IEEE_Six_Page_Extended_Research_Paper.tex'),
                             ('Open paper figures', PAPER / 'assets'),
                             ('Open measured example CSV files', ROOT / 'results_example'),
                             ('Open research provenance and limitations', PAPER / 'RESEARCH_PROVENANCE.md'),
                             ('Open output folder', OUT)):
            ttk.Button(p, text=name, command=lambda x=target:self._open_path(x)).pack(fill='x', pady=4)
        ttk.Separator(p,orient='horizontal').pack(fill='x',pady=(18,12))
        ttk.Label(p, text='Verification and limitations', font=('Helvetica',12,'bold')).pack(anchor='w')
        notes = ('Original real-video baseline: Akiyo, Foreman and Coastguard; CRF 25 recovered-message BER 0.077%, CRF 28 BER 3.009%; PSNR 38.41 dB. '
                 'New four-method comparison in this package: synthetic development footage, not held-out natural-video proof. '
                 'CRC-32 detects packet errors; neither keys nor CRC provide message encryption or guaranteed covert security.')
        ttk.Label(p, text=notes, wraplength=770, justify='left', foreground='#536179').pack(anchor='w',pady=(9,12))
        ffmpeg = shutil.which('ffmpeg')
        ttk.Label(p, text=('FFmpeg available: '+ffmpeg if ffmpeg else 'FFmpeg not installed — install with brew install ffmpeg'),
                  foreground=('#1b7459' if ffmpeg else '#9b532b'),wraplength=780).pack(anchor='w')
    
    def _open_path(self, path):
        if Path(path).exists():
            show_file(path)
        else:
            messagebox.showerror('Missing file', f'Could not find: {path}')
    

    def _log(self, msg):
        self.log_box.configure(state='normal')
        self.log_box.insert('end', msg + '\n')
        self.log_box.see('end')
        self.log_box.configure(state='disabled')
        self.status.set(msg)

    def _work(self, label, fn):
        if self.busy:
            messagebox.showinfo('Busy', 'A research task is already running.')
            return
        self.busy = True
        self._log('Starting: ' + label)
        def runner():
            try:
                result = fn()
                self.messages.put(('success', label, result))
            except Exception as e:
                self.messages.put(('failure', label, f'{type(e).__name__}: {e}'))
        threading.Thread(target=runner, daemon=True).start()

    def _poll(self):
        try:
            while True:
                kind, label, data = self.messages.get_nowait()
                if kind == 'progress':
                    self._log(str(data))
                elif kind == 'democover':
                    self.video_in.set(str(data))
                    self._log('Procedural demo video is ready: ' + str(data))
                elif kind == 'plotnew':
                    self.results_path.set(str(data))
                    self._load_results()
                    self.tabs.select(self.results_tab)
                elif kind == 'success':
                    self.busy = False
                    self._log(label + ': completed.')
                    if label == 'Embed':
                        self._log(json.dumps(data, indent=2))
                        self.video_out.set(data['lossless_video'])
                        self.meta_out.set(data['metadata'])
                        self.pass_out.set(self.pass_in.get())
                        messagebox.showinfo('Embedding complete',
                            f'Lossless CRC verified.\nEmbedding PSNR: {data["embedding_psnr_db"]:.2f} dB\n'
                            f'Video: {data["lossless_video"]}\n'
                            f'Compressed copy verified: {data.get("compressed_crc_ok", "not requested")}')
                    elif label == 'Create cover':
                        self._log(str(data))
                        messagebox.showinfo('Demo cover created', 'Your procedural sample video is ready. Enter a message and passphrase to test embedding.')
                    elif label == 'Extract':
                        self.extracted.delete('1.0', 'end')
                        self.extracted.insert('1.0', data['text'] if data['crc_ok'] else data['warning'])
                        self._log('CRC: ' + ('PASS' if data['crc_ok'] else 'FAILED'))
                        messagebox.showinfo('Extraction result', 'CRC passed; text recovered.' if data['crc_ok']
                                            else 'CRC failed; message not verified.')
                    else:
                        self._log(str(data))
                        messagebox.showinfo('Benchmark complete', str(data))
                elif kind == 'failure':
                    self.busy = False
                    self._log(label + ' ERROR: ' + str(data))
                    messagebox.showerror(label + ' error', str(data))
        except queue.Empty:
            pass
        self.root.after(120, self._poll)

    def _progress(self, msg):
        self.messages.put(('progress', '', msg))

    def _create_demo_cover(self):
        # Read Tk variables only on the GUI thread, never from the worker.
        try:
            frames = int(self.frames.get())
            size = int(self.size.get())
            if not (16 <= frames <= 500 and 64 <= size <= 1024 and size % 16 == 0):
                raise ValueError('Use 16–500 frames and a size divisible by 16 between 64 and 1024.')
        except ValueError as exc:
            messagebox.showerror('Invalid demo settings', str(exc))
            return
        def generate():
            from benchmark import synthetic_scene
            import numpy as np
            from mccaqim.videoio import write_ffv1
            self._progress('Generating procedural video; development/demo use only...')
            cover = synthetic_scene('pan', frames, size, size)
            neutral_uv = np.full((frames, size*size//2), 128, np.uint8)
            dest = OUT / f'procedural_cover_{frames}x{size}.mkv'
            write_ffv1(str(dest), cover, neutral_uv, 24)
            self.messages.put(('democover', '', str(dest)))
            return 'Created demo cover video: ' + str(dest)
        self._work('Create cover', generate)

    def _embed(self):
        try:
            args = dict(video=self.video_in.get(), message=self.message_in.get('1.0', 'end-1c'),
                        passphrase=self.pass_in.get(), output_dir=self.out_dir.get(),
                        frames=int(self.frames.get()), size=int(self.size.get()),
                        bpf=int(self.bpf.get()), step=float(self.step.get()),
                        codec=self.attack_codec.get() if self.attack_enabled.get() else None,
                        crf=int(self.attack_crf.get()),
                        interleaver=self.interleaver_in.get(), decoder=self.decoder_in.get())
        except ValueError as exc:
            messagebox.showerror('Invalid settings', str(exc)); return
        self._work('Embed', lambda: embed_text(**args, progress=self._progress))

    def _extract(self):
        values = (self.video_out.get(), self.meta_out.get(), self.pass_out.get())
        self._work('Extract', lambda: extract_text(*values, progress=self._progress))

    def _benchmark(self):
        try:
            video = self.bench_video.get()
            seed = int(self.bench_seed.get())
            step = float(self.bench_step.get())
            crfs = [int(x) for x in self.bench_crfs.get().split()]
            coding = self.bench_coding.get()
            if not crfs or any(x < 0 or x > 51 for x in crfs):
                raise ValueError('CRFs must be integers from 0 to 51.')
        except ValueError as e:
            messagebox.showerror('Invalid benchmark settings', str(e)); return
        run_dir = OUT / ('benchmark_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
        cmd = [sys.executable, str(ROOT / 'qim_v5_pilot.py'), '--video', video,
               '--frames', '32', '--size', '192', '--bpf', '50', '--seed', str(seed),
               '--step', str(step), '--codings', coding, '--message-bits', '288',
               '--modes', 'base', '--codec', 'libx265', '--crfs', *map(str, crfs),
               '--out', str(run_dir)]
        def execute():
            proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True, bufsize=1)
            for line in proc.stdout:
                if line.strip(): self._progress(line.strip())
            ret = proc.wait()
            if ret: raise RuntimeError(f'Benchmark ended with code {ret}; see activity log.')
            return f'CSV: {run_dir / "raw_results.csv"}'
        self._work('Benchmark', execute)


    def _novel_benchmark(self):
        try:
            demo=self.bench_synthetic.get()
            video=self.bench_video.get()
            if not demo and not Path(video).is_file():
                raise ValueError('Choose an existing video or select the synthetic demo option.')
            seeds=[int(x) for x in self.bench_seeds.get().replace(',', ' ').split()]
            if not seeds:
                raise ValueError('Enter one or more integer seeds.')
            step=float(self.bench_step.get())
            crfs=[int(x) for x in self.bench_crfs.get().split()]
            if not crfs or any(x<0 or x>51 for x in crfs):
                raise ValueError('CRFs must be integers from 0 to 51.')
        except ValueError as e:
            messagebox.showerror('Invalid comparison settings',str(e)); return
        run_dir = OUT / ('four_method_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
        cmd = [sys.executable, str(ROOT/'novelty_benchmark.py'),
               '--frames','32','--size','192','--bpf','50','--step',str(step),
               '--message-bits','288','--codec','libx265','--crfs',*map(str,crfs),
               '--out',str(run_dir)]
        if demo: cmd.append('--demo-synthetic')
        else: cmd.extend(['--video', video])
        for seed in seeds: cmd.extend(['--seed',str(seed)])
        def execute():
            proc=subprocess.Popen(cmd,cwd=ROOT,stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT,text=True,bufsize=1)
            for line in proc.stdout:
                if line.strip(): self._progress(line.strip())
            ret=proc.wait()
            if ret: raise RuntimeError(f'Four-method comparison returned {ret}. See activity log.')
            self.messages.put(('plotnew','',str(run_dir/'summary_results.csv')))
            return 'Summary: '+str(run_dir/'summary_results.csv')
        self._work('Four-method comparison',execute)


def main():
    root = tk.Tk()
    ResearchApp(root)
    root.mainloop()


if __name__ == '__main__':
    main()
