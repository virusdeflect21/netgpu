"""Optional minimal Tkinter connection and remote-device viewer."""
from __future__ import annotations
import json
import tkinter as tk
from tkinter import messagebox, ttk
from . import connect, disconnect, list_devices

class NetGPUWindow:
    def __init__(self, root: tk.Tk):
        self.root=root; root.title("NetGPU · Remote devices"); root.geometry("720x440")
        frame=ttk.Frame(root,padding=12); frame.pack(fill="both",expand=True)
        ttk.Label(frame,text="Connection string (keep private)").pack(anchor="w")
        self.entry=ttk.Entry(frame); self.entry.pack(fill="x",pady=(3,8))
        row=ttk.Frame(frame); row.pack(fill="x")
        ttk.Button(row,text="Connect",command=self.connect).pack(side="left")
        ttk.Button(row,text="Refresh",command=self.refresh).pack(side="left",padx=8)
        ttk.Button(row,text="Disconnect",command=self.disconnect).pack(side="left")
        self.status=ttk.Label(frame,text="Not connected"); self.status.pack(anchor="w",pady=8)
        cols=("name","free","total","backend","capability")
        self.table=ttk.Treeview(frame,columns=cols,show="headings",height=9)
        labels=("Device","Free VRAM","Total VRAM","Backend","CUDA capability")
        for col,label in zip(cols,labels): self.table.heading(col,text=label); self.table.column(col,width=125)
        self.table.pack(fill="both",expand=True)
        ttk.Label(frame,text="Remote hardware is reported by the server. No Windows CUDA device is created.",wraplength=680).pack(anchor="w",pady=8)
    def connect(self):
        try: connect(self.entry.get().strip()); self.refresh()
        except Exception as exc: messagebox.showerror("Connection failed",str(exc))
    def refresh(self):
        try:
            devices=list_devices(); self.status.config(text=f"Connected · {len(devices)} remote device(s)")
            for item in self.table.get_children(): self.table.delete(item)
            for d in devices:
                self.table.insert("","end",values=(d.get("name"),_human(d.get("memory_free_bytes",0)),_human(d.get("memory_total_bytes",0)),d.get("backend"),d.get("compute_capability") or "unknown"))
        except Exception as exc: self.status.config(text=f"Unable to refresh: {exc}")
    def disconnect(self):
        disconnect(); self.status.config(text="Disconnected")

def _human(value): return f"{value/1024**3:.2f} GiB" if value else "n/a"
def main():
    root=tk.Tk(); NetGPUWindow(root); root.mainloop()
if __name__ == "__main__": main()
