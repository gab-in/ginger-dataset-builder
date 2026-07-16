"""
YOUTUBE REDHEAD FACE EXTRACTION PIPELINE (VERSÃO COMPLETA)

Implementado por: Rodrigo e Gabriel
Objetivo:
     Automatizar a construção de um dataset de FACES DE PESSOAS COM CABELO RUIVO (redhead).
    - Busca vídeos no YouTube por queries relacionadas a ruivos, via YouTube Data API v3
    - Recupera a thumbnail oficial (resolução "high") de cada vídeo encontrado
    - Detecta rostos na thumbnail usando o modelo CNN pré-treinado do Dlib
    - Expande a bounding box do rosto para cobrir a região do cabelo
    - Aplica pré-processamento de cor (Gray World, na imagem inteira) e contraste
      (CLAHE, por região) antes da classificação
    - Classifica cabelo ruivo usando análise HSV multirregional (3 regiões: acima
      da testa, lateral esquerda, lateral direita; múltiplas faixas de matiz)
    - Caso classificado como ruivo, salva o recorte do rosto no dataset;
      opcionalmente salva também recortes não-ruivos como classe negativa

Dependências (requirements.txt):
    opencv-python
    numpy
    dlib
    google-api-python-client
    python-dotenv
    Pillow
    requests

Estrutura de saída:
    ./videos/                # vídeos baixados
    ./faces/redhead/         # rostos classificados como ruivo (dataset)
    ./faces/non_redhead/     # (opcional) rostos NÃO ruivos
    processed_links.txt      # histórico de URLs processadas

Observações / Recomendações:
    - O classificador HSV reduz falsos positivos comparado ao método simples,
      mas ainda é sensível a iluminação. Para maior precisão, combine com
      um classificador CNN treinado em imagens de cabelo (MobileNet etc.)
    - Ajuste os thresholds (porcentagem ruivo, número de regiões válidas) conforme seu dataset.
    - Teste com diferentes queries e intervalos de frame para equilibrar performance x cobertura.

Uso:
    python pipeline_redhead.py
"""

import os
import cv2
import numpy as np
import time
import dlib
import googleapiclient.discovery
from PIL import Image
import requests
from dotenv import load_dotenv
load_dotenv()
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # força CPU para TensorFlow/DeepFace

# ======================= CONFIGURAÇÕES =======================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# YouTube / busca
SEARCH_QUERIES = [
    "entrevista pessoa ruiva",
    "pessoa ruiva falando",
    "ruivo brasil",
    "ruivas brasileiras",
    "redhead interview",
    "redhead vlog",
    "ginger people talking",
    "celebridades ruivas",
    "atores ruivos famosos",
    "atriz ruiva entrevista",
    "podcast pessoa ruiva",
    "redhead reaction video",
    "ruivo stand up comedy",
    "ginger hair vlog daily",
    "ruiva maquiagem tutorial",
    "redhead youtuber talking",
    "natural redhead interview podcast",
    "redhead makeup grwm",              
    "redhead gym",              
    "ruivo academia",
]
MAX_VIDEOS_PER_QUERY = 50  # quantos vídeos baixar por query (ajuste conforme quiser)

# Download e paths
FACES_DIR = os.path.join(SCRIPT_DIR, "faces")          # pasta principal de faces
REDHEAD_DIR = os.path.join(FACES_DIR, "redhead")       # rostos ruivos (dataset alvo)
NON_REDHEAD_DIR = os.path.join(FACES_DIR, "non_redhead") # opcional: rostos não-ruivos
PROCESSED_LINKS_FILE = os.path.join(SCRIPT_DIR, "processed_links.txt")

# Face detection (Dlib's CNN pre trained model)
CNN_FACE_DETECTOR = dlib.cnn_face_detection_model_v1("mmod_human_face_detector.dat")

# Classificador ruivo (HSV) - parâmetros (tuneáveis)
REQUIRED_VALID_REGIONS = 3      # número mínimo de regiões que devem indicar ruivo
REQUIRED_RATIO = 0.15         # porcentagem mínima de pixels ruivos combinados (ex.: 0.15 = 15%)
MIN_REGION_RATIO = 0.45       # mín imo de pixels ruivos por região para considerar a região válida
MIN_MEAN_SAT = 50             # saturação média mínima na região (descarta tons apagados)
MIN_MEAN_VAL = 50             # brilho médio mínimo na região (descarta sombras profundas)

# Qualidade das imagens
MIN_WIDTH = 150
MIN_HEIGHT = 150

# Salvar non-ruivos também?
SAVE_NON_REDHEAD = True

# Outros
IMAGE_QUALITY = 90  # qualidade JPEG ao salvar

# Chave da Google Data API. **** REMOVER ANTES DE PUBLICAR O CODIGO ****
API_KEY = os.environ["API_KEY"]
# ============================================================

def setup_environment():
    """Cria diretórios e arquivos necessários"""
    os.makedirs(FACES_DIR, exist_ok=True)
    os.makedirs(REDHEAD_DIR, exist_ok=True)
    if SAVE_NON_REDHEAD:
        os.makedirs(NON_REDHEAD_DIR, exist_ok=True)
    
    # processed links
    if not os.path.exists(PROCESSED_LINKS_FILE):
        open(PROCESSED_LINKS_FILE, "w", encoding='utf-8').close()

def save_processed_link(link):
    """Grava link processado para evitar reprocessamento"""
    with open(PROCESSED_LINKS_FILE, "a", encoding='utf-8') as f:
        f.write(link + "\n")

def load_processed_links():
    """Retorna conjunto de links já processados"""
    if os.path.exists(PROCESSED_LINKS_FILE):
        with open(PROCESSED_LINKS_FILE, "r", encoding='utf-8') as f:
            return set(line.strip() for line in f if line.strip())
    return set()

def search_youtube_videos(query, youtube):
    """Busca vídeos do YouTube usando YouTube Data API v3"""
    try:
        request = youtube.search().list(
            part="snippet",
            maxResults=MAX_VIDEOS_PER_QUERY,
            q=query
        )

        return request.execute()
    
    except Exception as e:
        print(f"[search_youtube_videos] erro na busca '{query}': {e}")
        return None

def get_next_image_index(output_dir):
    """Retorna próximo índice numérico para nome de arquivo (00001.jpg, etc.)"""
    existing = [f for f in os.listdir(output_dir) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
    indices = []
    for f in existing:
        name = os.path.splitext(f)[0]
        if name.isdigit():
            indices.append(int(name))
    return max(indices, default=0) + 1

# ------------------ CORREÇÃO DE COLORAÇÃO ------------------
def normalize_illumination(img_bgr):
    """Apenas correção de balanço de cor (Gray World)"""
    # Pré processamento de Gray World - Correção de coloração geral da imagem
    img_float = img_bgr.astype(np.float32)
    
    # Calcula a média de cada canal BGR
    mean = img_float.mean(axis=(0, 1))

    # Calcula a média geral
    scale = mean.mean() / (mean + 1e-6)

    # Multiplica cada pixel pelo seu fator
    img_gw = np.clip(img_float * scale, 0, 255).astype(np.uint8)

    return img_gw

def apply_clahe_on_region(region_bgr):
    """Apenas contraste local (CLAHE)"""
    # CLAHE só na região
    lab = cv2.cvtColor(region_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_norm = clahe.apply(l)
    lab_norm = cv2.merge([l_norm, a, b])
    return cv2.cvtColor(lab_norm, cv2.COLOR_LAB2BGR)
# ------------------------------------------------------------------------------

# ------------------ CLASSIFICADOR RUIVO (HSV multirregional) ------------------
def is_redhead(image_bgr, face_coords):
    """
    Classificador refinado de cabelo ruivo:
    - Analisa até 3 regiões: acima da testa, lado esquerdo e lado direito do rosto
    - Usa múltiplas faixas HSV para cobrir vermelho, laranja e marrom-avermelhado
    - Verifica saturação/valor médios e porcentagem de pixels ruivos por região
    - Requer que >= REQUIRED_VALID_REGIONS indiquem cabelo ruivo e que a taxa combinada exceda REQUIRED_RATIO

    Args:
        image_bgr: frame original em BGR (OpenCV)
        face_coords: tuple (x, y, w, h) do bbox do rosto

    Returns:
        bool: True se classificado como ruivo
    """
    x, y, w, h = face_coords
    h_img, w_img = image_bgr.shape[:2]

    # definir regiões candidatas
    regions = []
    # cima (acima da testa) — usa 0.6 * altura do rosto como 'altura' de região
    y1 = max(y - int(h * 0.6), 0)
    y2 = y
    x1 = max(x, 0)
    x2 = min(x + w, w_img)
    regions.append(image_bgr[y1:y2, x1:x2])

    # lado esquerdo (pegar lateral do rosto para cabelo nas laterais)
    lx1 = max(x - int(w * 0.3), 0)
    lx2 = x
    ly1 = y
    ly2 = min(y + int(h * 0.4), h_img)
    regions.append(image_bgr[ly1:ly2, lx1:lx2])

    # lado direito
    rx1 = x + w
    rx2 = min(x + w + int(w * 0.3), w_img)
    ry1 = y
    ry2 = min(y + int(h * 0.4), h_img)
    regions.append(image_bgr[ry1:ry2, rx1:rx2])

    total_pixels = 0
    red_pixels = 0
    valid_regions = 0

    for region in regions:
        if region is None or region.size == 0:
            continue

        region_norm = apply_clahe_on_region(region)  # Gray World (cor) + CLAHE (luminosidade)
        hsv = cv2.cvtColor(region_norm, cv2.COLOR_BGR2HSV)

        # máscaras para faixas que capturam tons ruivos/laranja/marrom-avermelhado
        mask1 = cv2.inRange(hsv, np.array([0, 60, 60]), np.array([15, 255, 255]))    # vermelho-alaranjado
        mask2 = cv2.inRange(hsv, np.array([10, 40, 40]), np.array([25, 255, 255]))   # laranja / cobre
        mask3 = cv2.inRange(hsv, np.array([160, 60, 60]), np.array([180, 255, 255])) # vermelho escuro
        mask = cv2.bitwise_or(mask1, mask2)
        mask = cv2.bitwise_or(mask, mask3)

        region_total = mask.size
        region_red = int(np.sum(mask > 0))

        mean_sat = float(np.mean(hsv[:, :, 1]))
        mean_val = float(np.mean(hsv[:, :, 2]))

        total_pixels += region_total
        red_pixels += region_red

        # considerar a região como "válida" para ruivo se:
        # - média de saturação e brilho aceitáveis (não sombra)
        # - proporção local de pixels ruivos > MIN_REGION_RATIO
        if mean_sat >= MIN_MEAN_SAT and mean_val >= MIN_MEAN_VAL and (region_red / (region_total + 1e-9)) >= MIN_REGION_RATIO:
            valid_regions += 1

    if total_pixels == 0:
        return False

    combined_ratio = red_pixels / total_pixels

    # critérios finais: pelo menos REQUIRED_VALID_REGIONS e combined_ratio > REQUIRED_RATIO
    return (valid_regions >= REQUIRED_VALID_REGIONS) and (combined_ratio > REQUIRED_RATIO)
# ------------------------------------------------------------------------------

# ------------------ CALCULO DE RESOLUÇÃO ------------------

def is_acceptable(img):
    """Verifica se a imagem tem resolução mínima ou se deve ser descartada"""
    if img is None:
        return False
    
    width = img.shape[1]
    heigth = img.shape[0]
    if width < MIN_WIDTH or heigth < MIN_HEIGHT:
        return False
    
    return True
# ------------------------------------------------------------------------------

def extract_and_classify_faces(thumbnail, link):
    """
    Percorre o vídeo, detecta faces e salva aqueles classificados como ruivos.
    Retorna quantidade de faces salvas.
    """
    print(f"[extract_and_classify_faces] Iniciando processamento: {link}")

    try:
        image = Image.open(requests.get(thumbnail["high"]["url"], stream=True).raw)
    except Exception as e:
        print(f"[extract_and_classify_faces] Erro ao abrir: {link} - {e}")
        return 0
    
    # usado para detecção (Dlib espera RGB)
    frame_rgb = np.array(image.convert("RGB"))   
    # usado para salvar (cv2.imwrite espera BGR)
    frame_bgr = normalize_illumination(cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)) # faz-se pre procesamneto de gray world

    saved_faces = 0
    img_index = get_next_image_index(REDHEAD_DIR)

    try:
        # a cnn tenta então dectar faces, o upsampling está desativado (evita pegar faces pequenas)
        faces = CNN_FACE_DETECTOR(frame_rgb, 0)

        for d in faces:
            # Extrair coordenadas do Dlib, normalizar para o formato do OpenCV
            x, y = d.rect.left(), d.rect.top()
            w = d.rect.right() - d.rect.left()
            h = d.rect.bottom() - d.rect.top()

            # Garante que a bbox não saia dos limites do frame antes de recortar
            x0, y0 = max(x, 0), max(y, 0)
            x_end, y_end = min(x + w, frame_bgr.shape[1]), min(y + h, frame_bgr.shape[0])
            face_crop = frame_bgr[y0:y_end, x0:x_end]

            # Verifica se a imagem tem pixels o suficiente e/ou não está borrada
            if not is_acceptable(face_crop):
                continue

            # Expandir bbox para incluir cabelo (configurável)
            pad_w = int(0.4 * w)
            pad_h_top = int(1.2 * h)   # sobe mais para capturar cabelo
            pad_h_bottom = int(0.3 * h)

            x1 = max(x - pad_w, 0)
            y1 = max(y - pad_h_top, 0)
            x2 = min(x + w + pad_w, frame_bgr.shape[1])
            y2 = min(y + h + pad_h_bottom, frame_bgr.shape[0])

            head_region = frame_bgr[y1:y2, x1:x2]  # região contendo rosto + cabelo

            if head_region is None or head_region.size == 0:
                continue

            # testar ruivo (no head_region) — passamos coordenadas relativas ao rosto original
            face_coords_relative = (x - x1, y - y1, w, h)  # coordenadas do rosto dentro head_region
            is_r = is_redhead(head_region, face_coords_relative)

            if is_r:
                # recortar o rosto original (apenas o rosto, sem muita margem)
                face_crop = frame_bgr[y:y+h, x:x+w]
                if face_crop is None or face_crop.size == 0:
                    continue

                filename = f"{img_index:05d}.jpg"
                out_path = os.path.join(REDHEAD_DIR, filename)
                cv2.imwrite(out_path, face_crop, [int(cv2.IMWRITE_JPEG_QUALITY), IMAGE_QUALITY])

                saved_faces += 1
                img_index += 1

            else:
                # opcional: salvar faces não-ruivas para dataset negativo
                if SAVE_NON_REDHEAD:
                    face_crop = frame_bgr[y:y+h, x:x+w]
                    if face_crop is None or face_crop.size == 0:
                        continue
                    filename = f"nr_{int(time.time()*1000)}_{np.random.randint(0,9999):04d}.jpg"
                    out_path = os.path.join(NON_REDHEAD_DIR, filename)
                    cv2.imwrite(out_path, face_crop, [int(cv2.IMWRITE_JPEG_QUALITY), IMAGE_QUALITY])

            # fim loop faces
    except Exception as e:
        print(f"[extract_and_classify_faces] erro de processamento de imagem: {link}: {e}")
        return 0

    print(f"[extract_and_classify_faces] finalizado {os.path.basename(link)} — salvos {saved_faces} faces ruivas")
    return saved_faces

def main():
    """Função principal do pipeline"""
    print("=== Iniciando pipeline de extração de faces ruivas ===")
    setup_environment()
    processed_links = load_processed_links()
    total_saved = 0

    # cria o cliente da YouTube Data API v3
    api_service_name = "youtube"
    api_version = "v3"
    youtube = googleapiclient.discovery.build(api_service_name, api_version, developerKey=API_KEY)

    for query in SEARCH_QUERIES:
        print(f"\n[main] Buscando por: '{query}'")

        response = search_youtube_videos(query, youtube)

        if not response or "items" not in response:
            print(f"[main] Nenhum vídeo encontrado para '{query}'")
            continue

        for item in response["items"]: 
            try:
                link = item["id"]["videoId"]
                print(f"\n[main] Video: {item['snippet']['title']}")
                print(f"[main] URL: {link}")

                if link in processed_links:
                    print("[main] Vídeo já processado — pulando")
                    continue

                thumbnail = item["snippet"]["thumbnails"]
                if "high" not in thumbnail:
                    print("[main] Sem thumbnail em resolução suficiente — pular vídeo")
                    save_processed_link(link)
                    continue

                # processar e salvar faces ruivas
                # vamos ter que mudar a função para mandar a thumb
                faces_saved = extract_and_classify_faces(thumbnail, link)
                total_saved += faces_saved

                # marcar link como processado
                save_processed_link(link)
                processed_links.add(link)

            except Exception as e:
                print(f"[main] erro processando vídeo '{item["snippet"]["title"]}': {e}")
                continue

    print(f"\n=== Pipeline concluído: total de faces ruivas salvas = {total_saved} ===")

if __name__ == "__main__":
    main()
