import tkinter as tk
from tkinter import ttk, messagebox
import threading
import cv2
import numpy as np
from ultralytics import YOLO
from windowcapture import WindowCapture
from collections import defaultdict
from pathlib import Path
import time

def iniciar_programa():
    try:
        print("Inicializando sistema...")

        offset_x = 0
        offset_y = 30
        wincap = WindowCapture(size=(960, 980), origin=(offset_x, offset_y))

        model_path = Path(__file__).parent / "weights" / "best.pt"
        model = YOLO(model_path)
        print(f"Modelo carregado de: {model_path}")

        track_history = defaultdict(lambda: [])
        seguir = True
        deixar_rastro = True

        def preprocess_image(img):
            img = cv2.GaussianBlur(img, (3, 3), 0)
            lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
            cl = clahe.apply(l)
            merged = cv2.merge((cl, a, b))
            img = cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)
            img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX)
            kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
            img = cv2.filter2D(img, -1, kernel)
            return img

        print("Sistema iniciado! Pressione 'f' para encerrar.")
        time.sleep(1)

        while True:
            img = wincap.get_screenshot()
            if img is None or img.size == 0:
                print("Falha ao capturar tela.")
                break

            pre_img = preprocess_image(img)

            try:
                if seguir:
                    results = model.track(pre_img, persist=True)
                else:
                    results = model(pre_img)
            except Exception as e:
                print("Erro ao processar imagem:", e)
                break

            for result in results:
                img = result.plot()
                # id é None quando nada está sendo rastreado no quadro
                if seguir and deixar_rastro and result.boxes.id is not None:
                    boxes = result.boxes.xywh.cpu()
                    track_ids = result.boxes.id.int().cpu().tolist()
                    for box, track_id in zip(boxes, track_ids):
                        x, y, w, h = box
                        track = track_history[track_id]
                        track.append((float(x), float(y)))
                        if len(track) > 30:
                            track.pop(0)
                        points = np.hstack(track).astype(np.int32).reshape((-1, 1, 2))
                        cv2.polylines(img, [points], False, (230, 0, 0), 5)

            cv2.imshow("Tela - Detecção", img)

            if cv2.waitKey(1) & 0xFF == ord('f'):
                break

        cv2.destroyAllWindows()
        print("Sistema encerrado.")
    except Exception as e:
        print("Erro ao iniciar o sistema:", e)

def iniciar_thread():
    t = threading.Thread(target=iniciar_programa)
    t.daemon = False
    t.start()

janela = tk.Tk()
janela.title("Sistema de Detecção YOLO")
janela.geometry("520x310")
janela.configure(bg="#28013F")

titulo = tk.Label(
    janela,
    text="Sistema de Detecção de Máquinas",
    font=("Arial", 18, "bold"),
    bg="#28013F",
    fg="white"
)
titulo.pack(pady=25)

descricao = tk.Label(
    janela,
    text="Detecta escavadeiras usando o modelo YOLO treinado.",
    font=("Arial", 11),
    bg="#28013F",
    fg="#cccccc"
)
descricao.pack(pady=10)

botao_iniciar = ttk.Button(
    janela,
    text="    ▶    ",
    command=lambda: [janela.destroy(), iniciar_thread()]
)
botao_iniciar.pack(pady=30)

rodape = tk.Label(
    janela,
    text="Pressione 'f' para encerrar o programa.",
    font=("Arial", 9),
    bg="#28013F",
    fg="#E0D3D3"
)
rodape.pack(side="bottom", pady=10)

janela.mainloop()
