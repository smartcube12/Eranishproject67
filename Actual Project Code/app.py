####################################NOTE######################################
#Sometimes when running you will continually get errors when running all. 
#It might be a memory issue, close other apps and processes and try again.
##############################################################################

import tkinter as tk
from tkinter import filedialog, ttk
import subprocess
import re
import sys
import os
import time
import threading
import queue
import tempfile
from dataclasses import dataclass
from pathlib import Path

hasfile = False
model_path = None
dataset = "cifar10"
epi = .05
# def run_in_thread():
#  # Start the command in a separate thread so the UI stays responsive
#     thread = threading.Thread(
#         target=run_command_in_background,
#         args=(command, working_dir, deepz, output_box),
#         daemon=True,
#     )
#     thread.start()


#ATTENTION: you might need to change these vars to work work with your machine, this points to very specific things on mine
WSL_DISTRO = "Ubuntu"          # name from `wsl -l -v`
WSL_PY = "/home/smart/ERAN/venv/bin/python"             # or "/home/smart/ERAN/venv/bin/python" if that venv exists
ERAN_WSL_DIR = "/home/smart/ERAN/tf_verify"

ABC_WSL_DIR = "/home/smart/alpha-beta-CROWN/complete_verifier"
ABC_WSL_PY  = "/home/smart/alpha-beta-CROWN/.venv/bin/python"


def to_wsl_path(win_path, tries=3):
    # converts a Windows path to a WSL path; strips the null bytes wsl.exe puts in its own
    # error messages and retries, so a failed call can't leak garbage into a command line
    last = ""
    for _ in range(tries):
        r = subprocess.run(["wsl", "-d", WSL_DISTRO, "wslpath", "-a",
                            Path(win_path).as_posix()], capture_output=True)
        out = r.stdout.decode("utf-8", errors="replace").replace("\x00", "").strip()
        if r.returncode == 0 and out.startswith("/"):
            return out
        last = out or r.stderr.decode("utf-8", errors="replace").replace("\x00", "").strip()
        time.sleep(1)
    raise RuntimeError(f"wslpath failed for {win_path}: {last}")


def safe_run(fn, *args, **kwargs):
    # a failed or timed-out run becomes an empty result so "Run All" keeps going
    try:
        return fn(*args, **kwargs)
    except Exception as e:
        print(f"{getattr(fn, '__name__', 'run')} failed: {e}")
        return subprocess.CompletedProcess(args=[], returncode=-1, stdout="", stderr=str(e))


def run_eran(netname, dataset, domain, epsilon, timeout=600, num_tests=10, **extra):
    wsl_net = to_wsl_path(netname)
    cmd = ["wsl", "-d", WSL_DISTRO, "--cd", ERAN_WSL_DIR,
           "env", "CUDA_VISIBLE_DEVICES=-1", WSL_PY, ".",
           "--netname", wsl_net, "--dataset", dataset,
           "--domain", domain, "--epsilon", str(epsilon), "--num_tests", str(num_tests)]
    for flag, val in extra.items():
        cmd += [f"--{flag}", str(val)]
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,encoding="utf-8", errors="replace")

#r = run_eran("../nets/mynet.onnx", "mnist", "deepzono", 0.02, mean=0.1307, std=0.3081, num_tests=100)
@dataclass
class methodresult:
    name: str
    percentage: float | None
    runtime: float | None




# your GUI's dataset name -> (abcrown dataset name, default mean, default std)
ABC_DATA = {
    "cifar10": ("CIFAR", [0.4914, 0.4822, 0.4465], [0.2471, 0.2435, 0.2616]),
    "mnist":   ("MNIST", [0.1307], [0.3081]),
}

def run_abcrown(netname, dataset, epsilon, timeout=180, num_tests=10,
                mean=None, std=None, device="cpu"):
    name, def_mean, def_std = ABC_DATA[dataset]
    mean = mean or [0.0] * len(def_mean)     # 3 channels for CIFAR, 1 for MNIST
    std = std or [1.0] * len(def_std)
    wsl_net = to_wsl_path(netname)

    config = f"""general:
  device: {device}
model:
  onnx_path: {wsl_net}
data:
  dataset: {name}
  mean: {mean or def_mean}
  std: {std or def_std}
  start: 0
  end: {num_tests}
specification:
  norm: .inf
  epsilon: {epsilon}
bab:
  timeout: {max(10, timeout - 30)}
"""
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False,
                                     encoding="utf-8") as f:
        f.write(config)
        cfg_win = f.name
    try:
        wsl_cfg = to_wsl_path(cfg_win)
        cmd = ["wsl", "-d", WSL_DISTRO, "--cd", ABC_WSL_DIR,
               ABC_WSL_PY, "abcrown.py", "--config", wsl_cfg]
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, encoding="utf-8", errors="replace")
    finally:
        os.remove(cfg_win)









def clean_abc(text):
    i = text.find("############# Summary #############")
    return text[i:] if i != -1 else text

def clean_output(text):
    # remove ERAN's printed config dict ({'...': ..., ... })
    return re.sub(r"^\{'.*?\}[ \t]*\n", "", text, flags=re.S | re.M)

def bare_ERAN(text):
    i = text.find("progress: 10/10, correct: ")
    return text[i:] if i != -1 else text

def on_slide(val):
    global epi
    epi = val
    label.config(text=f"Epsilon: {val}")

# def run_all(model_path, dataset, epi):
#     task_queue = queue.Queue()
#     x = 3 if dataset == "cifar10" else 1
#     def worker():
#         while True:
#                 item = task_queue.get()
#                 if item is None:
#                     task_queue.task_done()
#                     break
#                 task_queue.task_done()
#     thread = threading.Thread(target=worker, daemon=True)
#     thread.start()           
#     task_queue.put(resultdz = run_eran(model_path, dataset, "deepzono", epi , timeout=180)) #deepzono)
#     task_queue.put(resultdp = run_eran(model_path, dataset, "deeppoly", epi, timeout=180)) #deeppoly)
#     task_queue.put(resultrz = run_eran(model_path, dataset, "refinezono", epi, timeout=180)) #refinezomo)
#     task_queue.put(resultrp = run_eran(model_path, dataset, "refinepoly", epi, timeout=180)) #refinepoly
#     task_queue.put(resultabc = run_abcrown(model_path, dataset, epi, timeout=180, mean=[0.0]*x, std=[1.0]*x)) #abcrown
#     task_queue.join()
#     task_queue.put(None)
#     thread.join()
    





def eran_precision(text):
    # percent verified out of images tested, same basis as abcrown's "Final verified acc"
    m = re.findall(r"progress:\s*\d+/(\d+),\s*correct:\s*\d+/\d+,\s*verified:\s*(\d+)/\d+", text)
    if not m:
        return None
    tested, verified = map(int, m[-1])
    return 100.0 * verified / tested if tested else None

def eran_runtime(text): ##best with/needs a bare ERAN output (i think)
    m = re.findall(r"time:\s*[\d.]+;\s*[\d.]+;\s*([\d.]+)", text)
    return float(m[-1]) if m else None

def abcrown_precision(text): #takes only a summarized abcrown (i think)
    m = re.search(r"Final verified acc:\s*([\d.]+)%\s*\(total\s+(\d+)\s+examples\)", text)
    if not m:
        return None
    return float(m.group(1))

def abcrown_runtime(text): #takes only a summarized abcrown (i think)
    m = re.search(r"mean time for ALL instances \(total (\d+)\):\s*([\d.]+)", text)
    return int(m.group(1)) * float(m.group(2)) if m else None



def on_button_click(type):
    global hasfile
    global model_path
    global dataset
    global epi
    best = methodresult(None,0.0,99999999999.0)
    fastest = methodresult(None,0.0,99999999999.0)
    if(hasfile):
       match type:
               case "all":
                 print("Running all")
                 print("DZonoe")
                 resultdz = safe_run(run_eran, model_path, dataset, "deepzono", epi , timeout=180) #deepzono
                 print("Dpoly")
                 resultdp = safe_run(run_eran, model_path, dataset, "deeppoly", epi, timeout=180) #deeppoly
                 print("Rzono")
                 resultrz = safe_run(run_eran, model_path, dataset, "refinezono", epi, timeout=180) #refinezomo
                 print("Rpoly")
                 resultrp = safe_run(run_eran, model_path, dataset, "refinepoly", epi, timeout=180) #refinepoly
                 print("crown")
                 resultabc = safe_run(run_abcrown, model_path, dataset, epi, timeout=180)           #abCrown
                            

                 print("parsing")
                 dz = methodresult("DeepZono", eran_precision(bare_ERAN(resultdz.stdout)), eran_runtime(bare_ERAN(resultdz.stdout)))
                 print("parsing dp")
                 dp = methodresult("DeepPoly", eran_precision(bare_ERAN(resultdp.stdout)), eran_runtime(bare_ERAN(resultdp.stdout)))
                 print("parsing rz")
                 rz = methodresult("RefineZono", eran_precision(bare_ERAN(resultrz.stdout)), eran_runtime(bare_ERAN(resultrz.stdout)))
                 print("parsing rp")
                 rp = methodresult("RefinePoly", eran_precision(bare_ERAN(resultrp.stdout)), eran_runtime(bare_ERAN(resultrp.stdout)))
                 print("parsing abc")
                 abc = methodresult("Alpha-Beta-Crown", abcrown_precision(clean_abc(resultabc.stdout)),abcrown_runtime(clean_abc(resultabc.stdout)))

                 toCompare = [dz,dp,rz,rp,abc]

                 print("comparing")
                 failed = []
                 for method in toCompare:
                     print(method.name)
                     if method.percentage is None or method.runtime is None:
                         failed.append(method.name)     # couldn't parse this run, skip it
                         continue
                     if method.percentage > best.percentage:
                         best = method
                     if method.percentage == best.percentage:
                         if method.runtime < best.runtime:
                             best = method

                 for method in toCompare:
                    if method.runtime is not None and method.runtime < fastest.runtime:
                        fastest = method
                 print("prepping output")
                 output = f"""
                    Best Method: {best.name or 'n/a'}
                    \nFastest Method: {fastest.name or 'n/a'}
                    \nCould not parse: {', '.join(failed) or 'none'}
                    \n\nDeepzono: {bare_ERAN(resultdz.stdout)}
                    Deeppoly: {bare_ERAN(resultdp.stdout)}
                    refinezono: {bare_ERAN(resultrz.stdout)}
                    refinepoly: {bare_ERAN(resultrp.stdout)}
                    alpha-beta-crown: {clean_abc(resultabc.stdout)}
                    """
                 print(output)
                 open_new_window(output)
                 
                     



                #  resultrgp = run_eran(model_path, "cifar10", "refinepoly", epi, timeout=180) #GPUPoly
                #  resultgp = run_eran(model_path, dataset, "deeppoly", epi, timeout=180) #GPURefinepoly
                 #TODO insert threads to run that

               case "dz":
                 #ERAN_DIR = os.path.expanduser("~/ERAN/tf_verify")
                 print("Running DeepZono")
                 result = run_eran(model_path, dataset, "deepzono", epi , timeout=180)
                 print(result.stdout)
                 open_new_window(bare_ERAN(result.stdout))
                 if result.returncode != 0:
                    print(result.stderr)
                    open_new_window(result.stderr)

               case "dp":
                 print("Running DeepPoly")
                 result = run_eran(model_path, dataset, "deeppoly", epi, timeout=180)
                 print(result.stdout)
                 open_new_window(clean_output(result.stdout))
                 if result.returncode != 0:
                    print(result.stderr)
                    open_new_window(result.stderr)

               case "gp":
                print("Running GPUPoly")
                result = run_eran(model_path, dataset, "refinezono", epi, timeout=180)
                print(result.stdout)
                open_new_window(clean_output(result.stdout))
                if result.returncode != 0:
                    print(result.stderr)
                    open_new_window(result.stderr)

               case "rz":
                   print("Running RefineZono")
                   result = run_eran(model_path, dataset, "refinezono", epi, timeout=180)
                   print(result.stdout)
                   open_new_window(clean_output(result.stdout))
                   if result.returncode != 0:
                      print(result.stderr)
                      open_new_window(result.stderr)

               case "rp":
                   print("Running RefinePoly")
                   result = run_eran(model_path, dataset, "refinepoly", epi, timeout=180)
                   print(result.stdout)
                   open_new_window(clean_output(result.stdout))
                   if result.returncode != 0:
                        print(result.stderr)
                        open_new_window(result.stderr)

               case "abc":
                    print("Running alpha-beta-Crown")
                    result = run_abcrown(model_path, dataset, epi, timeout=180)
                    print(result.stdout)
                    open_new_window(clean_abc(result.stdout))
                    if result.returncode != 0:
                        print(result.stderr)
                        open_new_window(result.stderr)

                




               case "rgp":
                   print("Running RefineGPUZono")
                   result = run_eran(model_path, "cifar10", "deeppoly", epi, timeout=180)
                   print(result.stdout)
                   open_new_window(clean_output(result.stdout))
                   if result.returncode != 0:
                        print(result.stderr)
                        open_new_window(result.stderr)

               case _:
                 print("Unknown action")
    else:
        fileupload.config(text="Upload a model here before running analysis")

def open_new_window(results):
    new_win = tk.Toplevel(root)
    new_win.title("Results")
    new_win.geometry("900x650")

    canvas = tk.Canvas(new_win, highlightthickness=0)
    scrollbar = ttk.Scrollbar(new_win, orient="vertical", command=canvas.yview)
    scrollable_frame = ttk.Frame(canvas)

    # put the label INSIDE the scrollable frame
    ttk.Label(scrollable_frame, text=results, justify="left").pack(
        padx=20, pady=20, anchor="w")

    scrollable_frame.bind(
        "<Configure>",
        lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
    window_id = canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
    canvas.configure(yscrollcommand=scrollbar.set)

    # keep the inner frame as wide as the canvas
    canvas.bind("<Configure>",
                lambda e: canvas.itemconfig(window_id, width=e.width))

    def _on_mousewheel(event):
        if event.num == 4:
            canvas.yview_scroll(-1, "units")
        elif event.num == 5:
            canvas.yview_scroll(1, "units")
        elif event.delta:
            canvas.yview_scroll(int(-event.delta / 120) or (-1 if event.delta > 0 else 1),
                                "units")

    def _bind_wheel(_event=None):
        new_win.bind_all("<MouseWheel>", _on_mousewheel)
        new_win.bind_all("<Button-4>", _on_mousewheel)
        new_win.bind_all("<Button-5>", _on_mousewheel)

    def _unbind_wheel(_event=None):
        new_win.unbind_all("<MouseWheel>")
        new_win.unbind_all("<Button-4>")
        new_win.unbind_all("<Button-5>")

    new_win.bind("<Enter>", _bind_wheel)
    new_win.bind("<Leave>", _unbind_wheel)
    new_win.bind("<Destroy>", _unbind_wheel)

    scrollbar.pack(side="right", fill="y")
    canvas.pack(side="left", fill="both", expand=True)



def select_dataset():
    global dataset
    if (dataset == "cifar10"):
        dataset = "mnist"
        toggledata.config(text="Dataset:mnist")
    else:
        dataset = "cifar10"
        toggledata.config(text="Dataset:cifar10")
    

  

def upload_file():
    global hasfile
    global model_path
    file_path = filedialog.askopenfilename(
        title="Select a file",
        filetypes=[(" files", "*.*"), ("Text files", "*.txt")]
        #filetypes=[("ONNX", "*.onnx"), ("TensorFlow", "*.tf *.meta"), ("ERAN text", "*.pyt")]
    )
    if file_path:
        hasfile = True
        model_path = file_path
        # with open(file_path, "r", encoding="utf-8") as f:
        #     content = f.read()
        print("Uploaded:", file_path)
        #print(content)
        # update text box
        fileupload.config(text="Uploaded Successfully")
        

# 1. Create the main window
root = tk.Tk()
root.title("ERAN")
root.geometry("350x650")

# 2. Add widgets (Label, Text Entry, Button)
#TODO textbox for verifying model is uploaded

fileupload = tk.Button(root, text="Upload Model as (insert model type extension)", command=upload_file)
fileupload.pack(padx=10, pady=30)

toggledata = tk.Button(root, text="Dataset:cifar10", command=lambda: select_dataset())
toggledata.pack(pady=10)





# Create a horizontal slider from 0 to 100
slider = tk.Scale(root, from_=0, to=0.5, orient="horizontal", length=200,
                  tickinterval=0.125, resolution=0.001, command=on_slide)
slider.set(.05)           # Set initial value
slider.pack(pady=10)

label = tk.Label(root, text="Epsilon: 50")
label.pack()

runall = tk.Button(root, text="Run All Analyses", command=lambda: on_button_click("all"))
runall.pack(pady=20)

deepz = tk.Button(root, text="DeepZono", command=lambda: on_button_click("dz"))
deepz.pack(pady=10)

deeppoly = tk.Button(root, text="DeepPoly", command=lambda: on_button_click("dp"))
deeppoly.pack(pady=10)

gpupoly = tk.Button(root, text="GPUPoly", command=lambda: on_button_click("gp"))
gpupoly.pack(pady=10)

refinezono = tk.Button(root, text="RefineZono", command=lambda: on_button_click("rz"))
refinezono.pack(pady=10)

refinepoly = tk.Button(root, text="RefinePoly", command=lambda: on_button_click("rp"))
refinepoly.pack(pady=10)

refinegpupoly = tk.Button(root, text="RefineGPUPoly", command=lambda: on_button_click("rgp"))
refinegpupoly.pack(pady=10)

crown = tk.Button(root, text="alpha-beta-Crown", command=lambda: on_button_click("abc"))
crown.pack(pady=10)



# 3. Start the application loop
root.mainloop()