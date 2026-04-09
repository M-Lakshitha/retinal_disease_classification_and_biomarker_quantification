# ============================================================
# FULL PIPELINE (PART A + B + C + EXTRA ANALYSIS)
# ============================================================

import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage.color import rgb2lab
from skimage.feature import canny
from skimage.transform import hough_circle, hough_circle_peaks
from scipy.ndimage import gaussian_filter
from skimage import morphology
from pathlib import Path
import pandas as pd
import seaborn as sns
from scipy.stats import shapiro, normaltest

# =========================
# CONFIG
# =========================

IMAGE_PATH = r"C:\Users\Riya\Downloads\eyedataset\dataset\glaucoma\_256_1230567.jpg"
DATASET_DIR = r"C:\Users\Riya\Downloads\eyedataset\dataset\glaucoma"

SIZE = 1024

OUT_SINGLE = "SINGLE_CAPSTONE_IMAGE"
OUT_DATA = "DATASET_CAPSTONE_IMAGE"

Path(OUT_SINGLE).mkdir(exist_ok=True)
Path(OUT_DATA).mkdir(exist_ok=True)

# =========================
# SAVE IMAGE
# =========================

def show(title, img, save=True):

    if not save:
        return

    filename = f"{OUT_SINGLE}/{title.replace(' ','_')}.png"

    if img.ndim == 2:
        img = (img * 255).astype(np.uint8) if img.max() <= 1 else img
        cv2.imwrite(filename, img)
    else:
        cv2.imwrite(filename, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))

# =========================
# CORE FUNCTIONS
# =========================

def read_image(path, save=True):
    img = cv2.imread(str(path))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    show("Original Image", img, save)
    return img

def resize(img, save=True):
    h,w = img.shape[:2]
    s=min(h,w)
    img=img[(h-s)//2:(h+s)//2,(w-s)//2:(w+s)//2]
    img=cv2.resize(img,(SIZE,SIZE))
    show("Resized", img, save)
    return img

def enhance_green(img, save=True):
    g=img[:,:,1]
    clahe=cv2.createCLAHE(2.0,(8,8))
    g=clahe.apply(g)
    show("Enhanced Green", g, save)
    return g

def detect_disc(img, save=True):
    lab=rgb2lab(img)
    L=lab[:,:,0]
    L=(L-L.min())/(L.max()-L.min()+1e-8)
    show("L channel", L, save)

    Ls=gaussian_filter(L,3)
    edges=canny(Ls)
    show("Edges", edges, save)

    radii=np.arange(40,180,4)
    hough=hough_circle(edges,radii)
    acc,cx,cy,r=hough_circle_peaks(hough,radii,total_num_peaks=1)

    return (cy[0],cx[0]),r[0]

def create_disc_mask(shape,center,r, save=True):
    H,W=shape
    Y,X=np.ogrid[:H,:W]
    mask=((X-center[1])**2+(Y-center[0])**2)<=r*r
    show("Disc Mask", mask, save)
    return mask

def detect_cup(img,center,r, save=True):
    H,W=img.shape[:2]
    pad=int(r*1.1)

    y1,y2=max(0,center[0]-pad),min(H,center[0]+pad)
    x1,x2=max(0,center[1]-pad),min(W,center[1]+pad)

    roi=img[y1:y2,x1:x2]
    show("Cup ROI", roi, save)

    g=enhance_green(roi, save)

    Z=g.reshape(-1,1).astype(np.float32)
    _,labels,centers=cv2.kmeans(
        Z,2,None,
        (cv2.TERM_CRITERIA_EPS+cv2.TERM_CRITERIA_MAX_ITER,20,1),
        5,cv2.KMEANS_PP_CENTERS
    )

    labels=labels.reshape(g.shape)
    bright=np.argmax(centers)
    cup_roi=(labels==bright)

    h,w=cup_roi.shape
    cy,cx=h//2,w//2
    Y,X=np.ogrid[:h,:w]
    dist=np.sqrt((X-cx)**2+(Y-cy)**2)

    cup_roi=cup_roi&(dist<=r*0.5)
    cup_roi=morphology.binary_opening(cup_roi,morphology.disk(3))

    show("Cup ROI FIXED", cup_roi, save)

    cup_mask=np.zeros((H,W),bool)
    cup_mask[y1:y2,x1:x2]=cup_roi

    disc_mask=create_disc_mask((H,W),center,r, save)
    cup_mask=cup_mask&disc_mask

    show("Cup Mask", cup_mask, save)

    return cup_mask

def overlay_disc_cup(img,center,r,cup_mask, save=True):
    overlay=img.copy()
    cv2.circle(overlay,(center[1],center[0]),r,(0,255,0),3)

    pts=np.column_stack(np.where(cup_mask))
    if len(pts)>5:
        (cy,cx),cr=cv2.minEnclosingCircle(pts.astype(np.float32))
        cv2.circle(overlay,(int(cx),int(cy)),int(cr),(255,0,0),3)

    show("Disc_Cup_Overlay", overlay, save)

# =========================
# FEATURES
# =========================

def compute_cdr_rim(disc_mask, cup_mask):

    ys_disc = np.where(disc_mask)[0]
    vertical_disc = ys_disc.max()-ys_disc.min()

    ys_cup = np.where(cup_mask)[0]
    vertical_cup = ys_cup.max()-ys_cup.min() if len(ys_cup)>0 else 0

    disc_area = disc_mask.sum()
    cup_area = cup_mask.sum()

    CDR = vertical_cup/max(vertical_disc,1)
    Rim = cup_area/max(disc_area,1)

    return vertical_disc, vertical_cup, disc_area, cup_area, CDR, Rim

def compute_rnfl(img,center,r, save=True):
    g=enhance_green(img, save).astype(np.float32)/255
    gx=cv2.Sobel(g,cv2.CV_32F,1,0)
    gy=cv2.Sobel(g,cv2.CV_32F,0,1)

    mag=np.sqrt(gx**2+gy**2)

    H,W=g.shape
    Y,X=np.ogrid[:H,:W]

    ring=((X-center[1])**2+(Y-center[0])**2>=(r*1.1)**2)&\
         ((X-center[1])**2+(Y-center[0])**2<=(r*1.8)**2)

    overlay=img.copy().astype(np.float32)
    overlay[ring]=overlay[ring]*0.6+np.array([0,0,255])*0.4

    show("RNFL Overlay", overlay.astype(np.uint8), save)

    return mag[ring].mean()

def compute_ppa(img,center,r, save=True):
    lab=rgb2lab(img)
    L=lab[:,:,0]
    L=(L-L.min())/(L.max()-L.min()+1e-8)

    H,W=L.shape
    Y,X=np.ogrid[:H,:W]

    ring=((X-center[1])**2+(Y-center[0])**2>=(r*1.1)**2)&\
         ((X-center[1])**2+(Y-center[0])**2<=(r*1.8)**2)

    thr=np.percentile(L[ring],85)
    mask=(L>thr)&ring

    overlay=img.copy().astype(np.float32)
    overlay[mask]=overlay[mask]*0.5+np.array([255,255,0])*0.5

    show("PPA Overlay", overlay.astype(np.uint8), save)

    return mask.sum()/ring.sum()

def compute_hem(img,center,r, save=True):
    R=img[:,:,0].astype(float)
    G=img[:,:,1].astype(float)

    red=(R-G)
    red=(red-red.min())/(red.max()-red.min()+1e-8)

    H,W=red.shape
    Y,X=np.ogrid[:H,:W]

    ring=((X-center[1])**2+(Y-center[0])**2>=(r*1.1)**2)&\
         ((X-center[1])**2+(Y-center[0])**2<=(r*1.8)**2)

    mask=(red>0.75)&ring

    overlay=img.copy().astype(np.float32)
    overlay[mask]=overlay[mask]*0.5+np.array([255,0,255])*0.5

    show("Hemorrhage Overlay", overlay.astype(np.uint8), save)

    return mask.sum()/ring.sum()

# =========================
# PART A
# =========================

img = resize(read_image(IMAGE_PATH))
center,r = detect_disc(img)

disc_mask = create_disc_mask(img.shape[:2],center,r)
cup_mask = detect_cup(img,center,r)

overlay_disc_cup(img,center,r,cup_mask)

v_disc,v_cup,disc_area,cup_area,CDR,Rim = compute_cdr_rim(disc_mask,cup_mask)

RNFL = compute_rnfl(img,center,r)
PPA  = compute_ppa(img,center,r)
HEM  = compute_hem(img,center,r)

pd.DataFrame([{
    "CDR":CDR,
    "Rim Thinning":Rim,
    "RNFL":RNFL,
    "PPA":PPA,
    "Hemorrhage":HEM
}]).to_csv(f"{OUT_SINGLE}/single_features.csv",index=False)

# =========================
# PART B
# =========================

rows=[]

for path in Path(DATASET_DIR).glob("*.*"):
    try:
        print(f"Processing: {path.name}")

        img=resize(read_image(path, save=False), save=False)
        center,r=detect_disc(img, save=False)

        disc_mask=create_disc_mask(img.shape[:2],center,r, save=False)
        cup_mask=detect_cup(img,center,r, save=False)

        v_disc,v_cup,disc_area,cup_area,CDR,Rim=compute_cdr_rim(disc_mask,cup_mask)

        rows.append({
            "Image":path.name,
            "CDR":CDR,
            "Rim Thinning":Rim,
            "RNFL":compute_rnfl(img,center,r, save=False),
            "PPA":compute_ppa(img,center,r, save=False),
            "Hemorrhage":compute_hem(img,center,r, save=False)
        })

    except:
        continue

df=pd.DataFrame(rows)
df.to_csv(f"{OUT_DATA}/dataset_features.csv",index=False)

# =========================
# PART C (EXTRA ADDED)
# =========================

features=["CDR","Rim Thinning","RNFL","PPA","Hemorrhage"]

df[features].describe().to_csv(f"{OUT_DATA}/descriptive.csv")

# Spearman
df[features].corr(method="spearman").to_csv(f"{OUT_DATA}/spearman.csv")

# Skewness + Kurtosis
pd.DataFrame({
    "Feature": features,
    "Skewness": df[features].skew().values,
    "Kurtosis": df[features].kurtosis().values
}).to_csv(f"{OUT_DATA}/skewness_kurtosis.csv", index=False)

# Normality
normality=[]
for col in features:
    data=df[col].dropna()
    normality.append({
        "Feature":col,
        "Shapiro-Wilk":shapiro(data)[1],
        "D’Agostino K2":normaltest(data)[1]
    })
pd.DataFrame(normality).to_csv(f"{OUT_DATA}/normality.csv", index=False)

# Histogram (all)
plt.figure(figsize=(12,8))
for i,col in enumerate(features,1):
    plt.subplot(2,3,i)
    plt.hist(df[col].dropna(),bins=30)
    plt.title(col)
plt.tight_layout()
plt.savefig(f"{OUT_DATA}/histogram_all.png")
plt.close()

# KDE (all)
plt.figure(figsize=(12,8))
for i,col in enumerate(features,1):
    plt.subplot(2,3,i)
    sns.kdeplot(df[col].dropna(),fill=True)
    plt.title(col)
plt.tight_layout()
plt.savefig(f"{OUT_DATA}/kde_all.png")
plt.close()