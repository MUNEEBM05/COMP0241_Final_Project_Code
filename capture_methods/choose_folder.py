"""Folder picker shared by record_video.py and take_photo.py.

A Windows folder window opens on top of everything, starting in the repo's data folder.
Pick (or make, with "New folder") where the files should go. Cancel quits without opening the camera.
"""
import sys
import tkinter as tk
from pathlib import Path
from tkinter import filedialog

# Repo root = the folder one level above capture_methods
REPO = Path(__file__).resolve().parent.parent


def choose_folder(title, start=None):

    # Hidden main window, so only the folder dialog shows, and keep it in front of VS Code
    root = tk.Tk()
    root.withdraw()
    root.attributes('-topmost', True)

    # Open the dialog in the given folder (or the repo's data folder), make it if it is not there yet
    start = Path(start) if start else REPO / 'data'
    start.mkdir(parents=True, exist_ok=True)
    folder = filedialog.askdirectory(title=title, initialdir=str(start), mustexist=False, parent=root)
    root.destroy()

    # Cancel gives an empty string: stop here, before the camera opens
    if not folder:
        sys.exit("No folder chosen, nothing opened.")

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    print(f"Saving to {folder}")
    return folder
