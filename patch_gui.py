import os

file_path = "app_gui.py"
with open(file_path, "r", encoding="utf-8") as f:
    text = f.read()

text = text.replace("from tkinter import ttk, messagebox, scrolledtext",
                    "from tkinter import ttk, messagebox, scrolledtext, filedialog")

old_ctrls = '''        tk.Label(ctrl, text="Scene:", font=self.font_body, fg=TEXT2, bg=BG).pack(side='left', padx=(16, 4))
        modes = [("Auto Cycle", -1), ("🔥 Fire", 0), ("🌫️ Smoke", 1), ("✅ Normal", 2)]
        for label, val in modes:
            rb = tk.Radiobutton(ctrl, text=label, variable=self.sim_mode, value=val,
                                font=self.font_body, fg=TEXT, bg=BG,
                                selectcolor=ACCENT2, activebackground=BG,
                                activeforeground=TEXT, command=self._on_mode_change)
            rb.pack(side='left', padx=4)'''
new_ctrls = '''        tk.Label(ctrl, text="Source:", font=self.font_body, fg=TEXT2, bg=BG).pack(side='left', padx=(16, 4))
        self.sim_mode.set(0) # Default to webcam
        modes = [("Webcam", 0), ("Video File", 1)]
        for label, val in modes:
            rb = tk.Radiobutton(ctrl, text=label, variable=self.sim_mode, value=val,
                                font=self.font_body, fg=TEXT, bg=BG,
                                selectcolor=ACCENT2, activebackground=BG,
                                activeforeground=TEXT, command=self._on_mode_change)
            rb.pack(side='left', padx=4)
            
        self.btn_pick_vid = tk.Button(ctrl, text="📂 Select Video", command=self._pick_video,
                                      bg=ACCENT2, fg="white", font=self.font_body, relief='flat', padx=8)
        self.btn_pick_vid.pack(side='left', padx=10)
        self.btn_pick_vid.pack_forget()

    def _pick_video(self):
        path = filedialog.askopenfilename(title="Select Video File", filetypes=[("Video Files", "*.mp4 *.avi *.mov *.mkv")])
        if path:
            self.video_path = path
            self.status_bar.configure(text=f"  Selected Video: {os.path.basename(path)}")
'''
if old_ctrls in text: text = text.replace(old_ctrls, new_ctrls)
else: print("old_ctrls missing!")

old_on_mode = '''    def _on_mode_change(self):
        self._target_mode = self.sim_mode.get()'''
new_on_mode = '''    def _on_mode_change(self):
        self._target_mode = self.sim_mode.get()
        if self.sim_mode.get() == 1:
            self.btn_pick_vid.pack(side='left', padx=10)
        else:
            self.btn_pick_vid.pack_forget()'''
text = text.replace(old_on_mode, new_on_mode)

old_start = '''    def _start_sim(self):
        if self.sim_running:
            return
        self.sim_running = True
        self.predictor.reload()
        self._refresh_model_label()
        self._btn_start.configure(state='disabled')
        self._btn_stop.configure(state='normal')
        self.status_dot.configure(text="⬤ LIVE", fg=SUCCESS)
        self.alert_count  = 0
        self.frame_count  = 0
        self._target_mode = self.sim_mode.get()
        self._sim_thread_active = True
        threading.Thread(target=self._sim_loop, daemon=True).start()'''
new_start = '''    def _start_sim(self):
        if self.sim_running:
            return
            
        mode = self.sim_mode.get()
        if mode == 1 and not getattr(self, "video_path", ""):
            messagebox.showerror("Error", "Please select a video file first using the 'Select Video' button!")
            return
            
        source = 0 if mode == 0 else self.video_path
        self.cap = cv2.VideoCapture(source)
        if not self.cap.isOpened():
            messagebox.showerror("Error", f"Failed to open {'webcam' if mode == 0 else 'video file'}.")
            return
            
        self.sim_running = True
        self.predictor.reload()
        self._refresh_model_label()
        self._btn_start.configure(state='disabled')
        self._btn_stop.configure(state='normal')
        self.status_dot.configure(text="⬤ LIVE", fg=SUCCESS)
        self.alert_count  = 0
        self.frame_count  = 0
        self._sim_thread_active = True
        threading.Thread(target=self._sim_loop, daemon=True).start()'''
if old_start in text: text = text.replace(old_start, new_start)
else: print("old_start missing!")

old_stop = '''    def _stop_sim(self):
        self.sim_running = False
        self._btn_start.configure(state='normal')'''
new_stop = '''    def _stop_sim(self):
        self.sim_running = False
        if getattr(self, 'cap', None):
            self.cap.release()
            self.cap = None
        self._btn_start.configure(state='normal')'''
text = text.replace(old_stop, new_stop)

old_loop_start = '''    def _sim_loop(self):
        """Background thread: generates frames and posts to main thread."""
        fps = 0
        frame_times = []
        cycle_modes = [0, 0, 1, 1, 2, 2, 2]  # weighted cycle
        cycle_idx   = 0
        hold_frames = 0

        while self.sim_running:
            t0 = time.perf_counter()
            self._sim_t += 0.08

            mode = self.sim_mode.get()
            if mode == -1:
                if hold_frames <= 0:
                    cycle_idx = (cycle_idx + 1) % len(cycle_modes)
                    hold_frames = random.randint(40, 90)
                hold_frames -= 1
                chosen = cycle_modes[cycle_idx]
            else:
                chosen = mode

            frame_bgr = FRAME_MAKERS[chosen](self._sim_t)

            # Predict (convert to RGB for PIL-based predictor)
            frame_rgb = frame_bgr[:, :, ::-1]
            probs = self.predictor.predict(frame_rgb)

            self.after(0, self._update_sim_ui, frame_rgb, probs, chosen)
            self.frame_count += 1

            # FPS limiter (~15 fps for smooth UI)
            elapsed = time.perf_counter() - t0
            sleep_t = max(0, 1/15 - elapsed)
            time.sleep(sleep_t)'''

new_loop_start = '''    def _sim_loop(self):
        """Background thread: grabs frames from cv2 and posts to main thread."""
        t0_global = time.perf_counter()
        
        while self.sim_running and self.cap and self.cap.isOpened():
            t0 = time.perf_counter()

            ret, frame_bgr = self.cap.read()
            if not ret:
                if self.sim_mode.get() == 1:
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                else:
                    break

            # Convert BGR to RGB
            frame_rgb = frame_bgr[:, :, ::-1]
            probs = self.predictor.predict(frame_rgb)

            self.frame_count += 1
            el = time.perf_counter() - t0_global
            current_fps = self.frame_count / el if el > 0 else 0

            self.after(0, self._update_sim_ui, frame_rgb, probs, current_fps)

            # FPS limiter (~30 fps)
            elapsed = time.perf_counter() - t0
            sleep_t = max(0, 1/30 - elapsed)
            time.sleep(sleep_t)
            
        self.after(0, self._stop_sim)'''
if old_loop_start in text: text = text.replace(old_loop_start, new_loop_start)
else: print("old_loop_start missing!")

text = text.replace("def _update_sim_ui(self, frame_rgb: np.ndarray, probs: np.ndarray, true_class: int):",
                    "def _update_sim_ui(self, frame_rgb: np.ndarray, probs: np.ndarray, current_fps: float):")
text = text.replace('self.stat_fps_lbl.configure(text="~15")', 'self.stat_fps_lbl.configure(text=f"{current_fps:.1f}")')

with open(file_path, "w", encoding="utf-8") as f:
    f.write(text)
print("Patch applied.")
