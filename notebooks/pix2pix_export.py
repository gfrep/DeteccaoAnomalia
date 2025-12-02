#!/usr/bin/env python
# coding: utf-8

# In[1]:


get_ipython().system('pip -q install -U gdown dominate visdom "pillow>=10,<12" scikit-image')
get_ipython().system('pip -q install -U scikit-learn')
get_ipython().system('pip -q install -U scikit-image')


# In[2]:


get_ipython().system('mkdir -p /content/data')
DATASET_ZIP_URL = "https://drive.google.com/file/d/13w2jlgph4uPIudQqdTMkEWS97dKS4gb0/view?usp=sharing"
OUT_ZIP = "/content/data/dataset.zip"
if "COLE_AQUI" not in DATASET_ZIP_URL:
    get_ipython().system('gdown --fuzzy "{DATASET_ZIP_URL}" -O "{OUT_ZIP}"')
get_ipython().system('ls -lah /content/data')
get_ipython().system('unzip -q -o "{OUT_ZIP}" -d /content/data || true')
get_ipython().system('find /content/data -maxdepth 4 -type d -name "Projeto_Ramularia" -print')


# In[3]:


from pathlib import Path

BASE = Path("/content/data/Projeto_Ramularia")
print("Existe BASE?", BASE.exists(), BASE)

for dname in ["Healthy_Train50", "Healthy_Test50", "Disease_Test100"]:
    d = BASE / dname
    n = len(list(d.glob("*.jpg"))) + len(list(d.glob("*.png"))) if d.exists() else 0
    print(f"{dname}: {n} imagens", "(OK)" if d.exists() else "(NÃO ENCONTRADO)")


# In[4]:


# Clona o repo do pix2pix (junyan) e entra na pasta
get_ipython().system('git clone https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix.git')
get_ipython().run_line_magic('cd', '/content/pytorch-CycleGAN-and-pix2pix')

# (Opcional) mostra ajuda dos scripts para confirmar flags disponíveis
get_ipython().system('python train.py -h | head -n 25')
get_ipython().system('python test.py -h | head -n 35')


# In[5]:


from pathlib import Path
from PIL import Image
import csv

# Fonte (seu dataset)
SRC = Path("/content/data/Projeto_Ramularia")
HEALTHY_TRAIN = SRC / "Healthy_Train50"
HEALTHY_TEST  = SRC / "Healthy_Test50"
DISEASE_TEST  = SRC / "Disease_Test100"

# Saída no formato do pix2pix "aligned": AB/train e AB/test (cada arquivo tem A|B concatenados)
OUT = Path("/content/data/ramularia_colorrec")  # novo nome para refletir reconstrução de cores
AB_TRAIN = OUT / "AB" / "train"
AB_TEST  = OUT / "AB" / "test"
AB_TRAIN.mkdir(parents=True, exist_ok=True)
AB_TEST.mkdir(parents=True, exist_ok=True)

MANIFEST = OUT / "test_manifest.csv"

IMG_SIZE = (256, 256)  # no paper eles trabalham com 256x256

def make_ab_from_color(color_img: Image.Image) -> Image.Image:
    """Cria o par (A=cinza, B=colorido) concatenado horizontalmente."""
    # B: imagem colorida (RGB)
    B = color_img.convert("RGB").resize(IMG_SIZE, Image.BICUBIC)
    # A: versão em tons de cinza, mas mantida em 3 canais (RGB) para compatibilidade
    A = B.convert("L").convert("RGB")

    AB = Image.new("RGB", (IMG_SIZE[0] * 2, IMG_SIZE[1]))
    AB.paste(A, (0, 0))
    AB.paste(B, (IMG_SIZE[0], 0))
    return AB

def iter_images(folder: Path):
    exts = ["*.jpg", "*.jpeg", "*.png"]
    files = []
    for e in exts:
        files += list(folder.glob(e))
    return sorted(files)

# 1) Gera AB/train apenas com imagens saudáveis (treino não supervisionado por anomalia)
train_files = iter_images(HEALTHY_TRAIN)
print("Treino (saudável):", len(train_files))

for p in train_files:
    img = Image.open(p)
    ab = make_ab_from_color(img)
    ab.save(AB_TRAIN / (p.stem + ".jpg"), quality=95)

# 2) Gera AB/test com saudáveis + doentes e grava um manifesto de rótulos (apenas para avaliação)
test_h = iter_images(HEALTHY_TEST)
test_d = iter_images(DISEASE_TEST)
print("Teste saudável:", len(test_h))
print("Teste doente:", len(test_d))

rows = []
def add_test(files, label, prefix):
    for p in files:
        img = Image.open(p)
        ab = make_ab_from_color(img)
        out_name = f"{prefix}_{p.stem}.jpg"
        ab.save(AB_TEST / out_name, quality=95)
        rows.append({"file": out_name, "label": label, "src": str(p)})

add_test(test_h, 0, "H")  # 0 = saudável
add_test(test_d, 1, "D")  # 1 = doente

MANIFEST.parent.mkdir(parents=True, exist_ok=True)
with open(MANIFEST, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["file", "label", "src"])
    w.writeheader()
    w.writerows(rows)

print("AB/train:", len(list(AB_TRAIN.glob("*.jpg"))))
print("AB/test:", len(list(AB_TEST.glob("*.jpg"))))
print("Manifest:", MANIFEST)


# In[6]:


get_ipython().run_line_magic('cd', '/content/pytorch-CycleGAN-and-pix2pix')

get_ipython().system('CUDA_VISIBLE_DEVICES=0 python train.py    --dataroot /content/data/ramularia_colorrec/AB    --name ramularia_colorrec_pix2pix    --model pix2pix    --dataset_mode aligned    --direction AtoB    --netG unet_256    --input_nc 3 --output_nc 3    --load_size 286 --crop_size 256    --batch_size 1    --n_epochs 50 --n_epochs_decay 50    --no_html')





# In[7]:


get_ipython().system('CUDA_VISIBLE_DEVICES=0 python test.py    --dataroot /content/data/ramularia_colorrec/AB    --name ramularia_colorrec_pix2pix    --model pix2pix    --dataset_mode aligned    --direction AtoB    --netG unet_256    --epoch latest')




# In[8]:


from pathlib import Path
import pandas as pd
import numpy as np
from PIL import Image
from skimage.color import rgb2lab, deltaE_ciede2000
from sklearn.metrics import roc_auc_score

# Caminhos
RESULTS_DIR = Path("/content/pytorch-CycleGAN-and-pix2pix/results/ramularia_colorrec_pix2pix/test_latest/images")
MANIFEST = Path("/content/data/ramularia_colorrec/test_manifest.csv")

print("RESULTS_DIR existe?", RESULTS_DIR.exists(), RESULTS_DIR)
print("MANIFEST existe?", MANIFEST.exists(), MANIFEST)

df = pd.read_csv(MANIFEST)

def load_rgb(path: Path) -> np.ndarray:
    img = Image.open(path).convert("RGB")
    arr = np.asarray(img).astype(np.float32) / 255.0
    return arr

scores = []
missing = 0

for _, row in df.iterrows():
    base = Path(row["file"]).stem  # exemplo: H_leaf_xxx
    # Nomes típicos do pix2pix:
    #   <base>_real_B.png  (original color)
    #   <base>_fake_B.png  (reconstrução)
    real_b = RESULTS_DIR / f"{base}_real_B.png"
    fake_b = RESULTS_DIR / f"{base}_fake_B.png"
    if not real_b.exists() or not fake_b.exists():
        missing += 1
        continue

    rb = load_rgb(real_b)
    fb = load_rgb(fake_b)

    # Converte para Lab e calcula ΔE2000 por pixel
    lab_rb = rgb2lab(rb)
    lab_fb = rgb2lab(fb)
    de = deltaE_ciede2000(lab_rb, lab_fb)  # matriz (H,W)

    # Score do paper: soma em todos os pixels
    score_sum = float(np.sum(de))
    score_mean = float(np.mean(de))

    scores.append((row["file"], int(row["label"]), score_sum, score_mean))

print("Arquivos faltando no results:", missing)

out = pd.DataFrame(scores, columns=["file", "label", "score_sum", "score_mean"])
out = out.merge(df, on=["file", "label"], how="left")

# AUC (quanto maior, melhor separação saudável vs doente)
if out["label"].nunique() == 2 and len(out) > 1:
    auc = roc_auc_score(out["label"], out["score_sum"])
    print("AUC (score_sum):", auc)

out = out.sort_values("score_sum", ascending=False)
out.head(15)


# In[9]:


get_ipython().system('ls -1 /content/pytorch-CycleGAN-and-pix2pix/results/ramularia_colorrec_pix2pix/test_latest/images | wc -l')
get_ipython().system('ls -1 /content/pytorch-CycleGAN-and-pix2pix/results/ramularia_colorrec_pix2pix/test_latest/images | head -n 30')
get_ipython().system("python test.py -h | sed -n '1,120p'")


# In[10]:


import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from PIL import Image
from skimage.color import rgb2lab, deltaE_ciede2000

RESULTS_DIR = Path("/content/pytorch-CycleGAN-and-pix2pix/results/ramularia_colorrec_pix2pix/test_latest/images")

def load_rgb_uint8(path: Path):
    return np.asarray(Image.open(path).convert("RGB"))

def show_case(base: str, title: str = ""):
    real_b = RESULTS_DIR / f"{base}_real_B.png"
    fake_b = RESULTS_DIR / f"{base}_fake_B.png"
    real_a = RESULTS_DIR / f"{base}_real_A.png"
    if not real_b.exists() or not fake_b.exists():
        print("Não achei:", base)
        return

    rb_u8 = load_rgb_uint8(real_b)
    fb_u8 = load_rgb_uint8(fake_b)
    ra_u8 = load_rgb_uint8(real_a) if real_a.exists() else None

    rb = rb_u8.astype(np.float32) / 255.0
    fb = fb_u8.astype(np.float32) / 255.0
    de = deltaE_ciede2000(rgb2lab(rb), rgb2lab(fb))

    # Normalização simples para exibir heatmap
    de_norm = de / (np.percentile(de, 99) + 1e-6)
    de_norm = np.clip(de_norm, 0, 1)

    plt.figure(figsize=(14,4))
    if title:
        plt.suptitle(title)

    ax1 = plt.subplot(1,4,1)
    plt.title("Entrada (cinza)")
    if ra_u8 is not None:
        plt.imshow(ra_u8)
    else:
        plt.imshow(rb_u8)
    plt.axis("off")

    ax2 = plt.subplot(1,4,2)
    plt.title("Original (real_B)")
    plt.imshow(rb_u8)
    plt.axis("off")

    ax3 = plt.subplot(1,4,3)
    plt.title("Reconstruída (fake_B)")
    plt.imshow(fb_u8)
    plt.axis("off")

    ax4 = plt.subplot(1,4,4)
    plt.title("ΔE2000 (heatmap)")
    plt.imshow(de_norm)
    plt.axis("off")

    plt.show()

# Exibe alguns exemplos (pegando arquivos do results)
pngs = sorted(RESULTS_DIR.glob("*_fake_B.png"))
print("Reconstruções disponíveis:", len(pngs))
for p in pngs[:5]:
    base = p.name.replace("_fake_B.png","")
    show_case(base, title=base)


# INFERÊNCIA COM IMAGEM QUE NÕA PERTENCE AO DATASET

# In[11]:


get_ipython().run_line_magic('cd', '/content/pytorch-CycleGAN-and-pix2pix')
get_ipython().system('grep -E "netG:|norm:|input_nc:|output_nc:|ngf:|no_dropout:" checkpoints/ramularia_colorrec_pix2pix/train_opt.txt')
get_ipython().system('cp -f checkpoints/ramularia_colorrec_pix2pix/train_opt.txt checkpoints/ramularia_colorrec_pix2pix/opt.txt')


# In[12]:


get_ipython().system('mkdir -p /content/inferencia_single/single_in')
get_ipython().system('ls -lah /content/inferencia_single')
get_ipython().system('ls -lah /content/inferencia_single/single_in')


# In[13]:


get_ipython().system('pip -q install -U gdown')

from pathlib import Path
from PIL import Image, ImageOps
import gdown

URL="https://drive.google.com/file/d/1C2RHzVwYiEN16f4PtvskRVLp4t1CBkLQ/view?usp=sharing"

base = Path("/content/inferencia_single")
single_in = base / "single_in"
single_in.mkdir(parents=True, exist_ok=True)

orig_path = base / "orig.jpg"
gdown.download(URL, str(orig_path), quiet=False, fuzzy=True)

img = Image.open(orig_path).convert("RGB")
img_gray = ImageOps.grayscale(img).convert("RGB")

# arquivo que o dataset_mode single vai ler
input_path = single_in / "input.jpg"
img_gray.save(input_path, quality=95)

print("Existe pasta single_in?", single_in.exists())
print("Arquivos em single_in:", [p.name for p in single_in.glob("*")])


# In[14]:


# 0) Coloque aqui o NOVO link público
URL = "https://drive.google.com/file/d/1C2RHzVwYiEN16f4PtvskRVLp4t1CBkLQ/view?usp=sharing"

# 1) Baixar e gerar entrada em cinza
get_ipython().system('pip -q install -U gdown')

from pathlib import Path
from PIL import Image, ImageOps
import gdown

base = Path("/content/inferencia_single")
single_in = base / "single_in"
single_in.mkdir(parents=True, exist_ok=True)

orig_path = base / "orig.jpg"
gdown.download(URL, str(orig_path), quiet=False, fuzzy=True)

img = Image.open(orig_path).convert("RGB")
img_gray = ImageOps.grayscale(img).convert("RGB")

input_path = single_in / "input.jpg"
img_gray.save(input_path, quality=95)

print("OK:", orig_path, input_path)

# 2) Rodar inferência
get_ipython().run_line_magic('cd', '/content/pytorch-CycleGAN-and-pix2pix')

get_ipython().system('python test.py    --dataroot /content/inferencia_single/single_in    --name ramularia_colorrec_pix2pix    --checkpoints_dir /content/pytorch-CycleGAN-and-pix2pix/checkpoints    --model test    --dataset_mode single    --epoch latest    --num_test 1    --results_dir /content/inferencia_single/results    --netG unet_256    --norm batch    --input_nc 3    --output_nc 3    --ngf 64    --preprocess resize    --load_size 256    --crop_size 256    --no_flip  ')


# In[15]:


from PIL import Image
import matplotlib.pyplot as plt
from pathlib import Path

img_dir = Path("/content/inferencia_single/results/ramularia_colorrec_pix2pix/test_latest/images")

fake = next((p for p in img_dir.glob("*") if "fake" in p.name.lower()), None)
real = next((p for p in img_dir.glob("*") if "real" in p.name.lower()), None)

print("Arquivo real:", real)
print("Arquivo fake:", fake)

paths = [p for p in [real, fake] if p is not None]

plt.figure(figsize=(10, 4))
for i, p in enumerate(paths, 1):
    plt.subplot(1, len(paths), i)
    plt.imshow(Image.open(p))
    plt.axis("off")
    plt.title(p.name)
plt.show()



# In[16]:


# Se precisar (uma vez): !pip -q install scikit-image

from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from skimage.color import rgb2lab, deltaE_ciede2000

# 1) Caminhos
orig_path = Path("/content/inferencia_single/orig.jpg")                 # Original colorida (real_B)
gray_path = Path("/content/inferencia_single/single_in/input.jpg")     # Entrada em cinza (A)

img_dir = Path("/content/inferencia_single/results/ramularia_colorrec_pix2pix/test_latest/images")
assert img_dir.exists(), f"Pasta de imagens não existe: {img_dir}"

# acha automaticamente a saída fake
fake_path = next((p for p in sorted(img_dir.glob("*")) if "fake" in p.name.lower()), None)
assert fake_path is not None, f"Não encontrei arquivo fake em: {img_dir}"

# 2) Carregar imagens
orig = Image.open(orig_path).convert("RGB")
gray = Image.open(gray_path).convert("RGB")
fake = Image.open(fake_path).convert("RGB")

# 3) Garantir mesmo tamanho para comparação e visual
#    Eu ajusto tudo para o tamanho do fake, que é o que o modelo realmente gerou.
W, H = fake.size
orig_rs = orig.resize((W, H))
gray_rs = gray.resize((W, H))

# 4) ΔE2000 (real_B vs fake_B) em espaço Lab
real_np = np.asarray(orig_rs, dtype=np.float32) / 255.0
fake_np = np.asarray(fake,    dtype=np.float32) / 255.0

de = deltaE_ciede2000(rgb2lab(real_np), rgb2lab(fake_np))  # matriz HxW

# 5) Plot no formato que você pediu
title_id = fake_path.stem.replace("_fake", "").replace("_fake_B", "").replace("_fake_A", "")

plt.figure(figsize=(18, 5))
plt.suptitle(title_id, fontsize=14)

# Entrada (cinza)
plt.subplot(1, 4, 1)
plt.imshow(np.asarray(gray_rs.convert("L")), cmap="gray")
plt.title("Entrada (cinza)")
plt.axis("off")

# Original (real_B)
plt.subplot(1, 4, 2)
plt.imshow(orig_rs)
plt.title("Original (real_B)")
plt.axis("off")

# Reconstruída (fake_B)
plt.subplot(1, 4, 3)
plt.imshow(fake)
plt.title("Reconstruída (fake_B)")
plt.axis("off")

# Heatmap ΔE2000
plt.subplot(1, 4, 4)
plt.imshow(de)  # colormap padrão já fica bem parecido com seu exemplo em muitos ambientes
plt.title("ΔE2000 (heatmap)")
plt.axis("off")

plt.tight_layout()
plt.show()

print("Entrada:", gray_path)
print("Original:", orig_path)
print("Reconstruída:", fake_path)
print("ΔE2000 média:", float(de.mean()))



# MÉTRICAS

# In[17]:


#FUNÇÕES

import numpy as np
from pathlib import Path
from PIL import Image
from skimage.color import rgb2lab, deltaE_ciede2000

def load_rgb(p: Path) -> np.ndarray:
    """Carrega imagem RGB como numpy uint8 (H, W, 3)."""
    return np.asarray(Image.open(p).convert("RGB"))

def resize_to(img: np.ndarray, target_hw: tuple[int, int]) -> np.ndarray:
    """Redimensiona img para (H, W) do target."""
    H, W = target_hw
    return np.asarray(Image.fromarray(img).resize((W, H)))

def leaf_mask_from_rgb(rgb: np.ndarray, white_thr: int = 240) -> np.ndarray:
    """
    Máscara simples da folha, baseada em fundo branco.
    Marca como folha os pixels que NÃO são quase brancos.
    Funciona bem quando o fundo é claro e a folha é mais escura.
    """
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    mask = (r < white_thr) | (g < white_thr) | (b < white_thr)
    return mask

def de2000_map(real_rgb_u8: np.ndarray, fake_rgb_u8: np.ndarray) -> np.ndarray:
    """ΔE2000 pixel a pixel entre real e fake, ambos RGB uint8 no mesmo tamanho."""
    real = real_rgb_u8.astype(np.float32) / 255.0
    fake = fake_rgb_u8.astype(np.float32) / 255.0
    return deltaE_ciede2000(rgb2lab(real), rgb2lab(fake))

def metric_top_p_mean(de_map: np.ndarray, leaf_mask: np.ndarray, top_p: float = 0.02) -> float:
    """
    Métrica 1, detecção por imagem:
    score = média dos maiores top_p valores de ΔE dentro da folha.
    """
    vals = de_map[leaf_mask]
    if vals.size == 0:
        return 0.0
    k = max(1, int(np.ceil(top_p * vals.size)))
    topk = np.partition(vals, -k)[-k:]
    return float(topk.mean())

def metric_concentration_top_q_energy(de_map: np.ndarray, leaf_mask: np.ndarray, top_q: float = 0.01) -> float:
    """
    Métrica 2, proxy de localização:
    fração de energia dentro da folha contida no top_q pixels (mais altos).
    Quanto maior, mais concentrado e focal o heatmap está.
    """
    vals = de_map[leaf_mask]
    if vals.size == 0:
        return 0.0
    k = max(1, int(np.ceil(top_q * vals.size)))
    topk = np.partition(vals, -k)[-k:]
    denom = float(vals.sum()) + 1e-12
    return float(topk.sum() / denom)


# In[18]:


# MÉTRICAS SINGLE

import matplotlib.pyplot as plt

base = Path("/content/inferencia_single")
orig_path = base / "orig.jpg"
gray_path = base / "single_in" / "input.jpg"

img_dir = base / "results" / "ramularia_colorrec_pix2pix" / "test_latest" / "images"
fake_path = next((p for p in sorted(img_dir.glob("*")) if "fake" in p.name.lower()), None)
if fake_path is None:
    raise FileNotFoundError(f"Não encontrei arquivo fake em {img_dir}")

# Carrega imagens
orig = load_rgb(orig_path)
gray = load_rgb(gray_path)
fake = load_rgb(fake_path)

# Ajusta para o tamanho do fake (saída do modelo)
H, W = fake.shape[:2]
orig_rs = resize_to(orig, (H, W))
gray_rs = resize_to(gray, (H, W))

# Máscara da folha baseada no original (pode trocar para fake_rs se preferir)
leaf_mask = leaf_mask_from_rgb(orig_rs, white_thr=240)

# ΔE2000 e métricas
de = de2000_map(orig_rs, fake)
score_detect = metric_top_p_mean(de, leaf_mask, top_p=0.02)           # Métrica 1
score_loc = metric_concentration_top_q_energy(de, leaf_mask, top_q=0.01)  # Métrica 2

print("Arquivo fake:", fake_path.name)
print("Métrica 1, detecção por imagem, Top2% mean ΔE2000:", score_detect)
print("Métrica 2, proxy de localização, Top1% energy fraction:", score_loc)

# Visual opcional, 4 painéis no estilo do seu exemplo
plt.figure(figsize=(18, 5))

plt.subplot(1, 4, 1)
plt.imshow(np.asarray(Image.fromarray(gray_rs).convert("L")), cmap="gray")
plt.title("Entrada (cinza)")
plt.axis("off")

plt.subplot(1, 4, 2)
plt.imshow(orig_rs)
plt.title("Original (real_B)")
plt.axis("off")

plt.subplot(1, 4, 3)
plt.imshow(fake)
plt.title("Reconstruída (fake_B)")
plt.axis("off")

plt.subplot(1, 4, 4)
plt.imshow(de)
plt.title("ΔE2000 (heatmap)")
plt.axis("off")

plt.tight_layout()
plt.show()


# In[21]:


import os

def find_files(root="/content", suffix=".pth", limit=200):
    hits = []
    for dirpath, _, filenames in os.walk(root):
        for fn in filenames:
            if fn.endswith(suffix):
                hits.append(os.path.join(dirpath, fn))
                if len(hits) >= limit:
                    return hits
    return hits

hits = find_files("/content", ".pth", limit=300)

print("Total .pth encontrados:", len(hits))
for p in hits:
    print(p)

