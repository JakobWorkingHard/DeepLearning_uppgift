# ReadMyFaceDude – Ansiktsuttrycksklassificering med CNN

Detta projekt är en **individuell uppgift i Deep Learning (DL_individuell)**. Målet är att bygga, träna och utvärdera en Convolutional Neural Network (CNN) som klassificerar ansiktsuttryck i sju kategorier med hjälp av FER-2013-datasetet.

Modellen tränas i en Jupyter Notebook (`ReadMyFaceDude.ipynb`) och resultatet sparas som en färdigtränad Keras-modell (`my_face_model.keras`).

---

## Förutsättningar

- Python **3.13.7** (rekommenderad, se `.python-version`)
- `pip` för installation av paket
- Eventuellt en virtuell miljö (t.ex. `venv`)

---

## Installation

1. **Klona eller ladda ner projektet** till din dator.

2. **(Rekommenderat) Skapa och aktivera en virtuell miljö:**

   ```bash
   python -m venv .venv
   .venv\Scripts\activate   # Windows
   # eller
   source .venv/bin/activate  # macOS/Linux
   ```

3. **Installera alla beroenden:**

   ```bash
   pip install -r requirements.txt
   ```

   Detta installerar bland annat TensorFlow, Keras, NumPy, Pandas, Matplotlib, Seaborn och Jupyter.

---

## Dataset – FER-2013

Projektet använder **FER-2013 (Facial Expression Recognition 2013)** från Kaggle:

- **Ladda ner här:** [FER-2013 on Kaggle](https://www.kaggle.com/datasets/msambare/fer2013)
- Extrahera filerna så att du får mappstrukturen:

  ```
  FER-2013/
  ├── train/
  │   ├── angry/
  │   ├── disgust/
  │   ├── fear/
  │   ├── happy/
  │   ├── neutral/
  │   ├── sad/
  │   └── surprise/
  └── test/
      ├── angry/
      ├── disgust/
      ├── fear/
      ├── happy/
      ├── neutral/
      ├── sad/
      └── surprise/
  ```

- Placera mappen `FER-2013` i projektets **rotmapp** (samma nivå som `ReadMyFaceDude.ipynb`).

---

## Så kör du projektet

1. **Starta Jupyter Notebook:**

   ```bash
   jupyter notebook
   ```

   eller

   ```bash
   jupyter lab
   ```

2. **Öppna `ReadMyFaceDude.ipynb`** i webbläsaren.

3. **Kör cellerna uppifrån och ner** (Shift + Enter). Notebooken består av följande huvuddelar:

   | Steg | Beskrivning |
   |------|-------------|
   | 1. Importer | Laddar in TensorFlow, Keras, NumPy, Pandas, Matplotlib, Seaborn och andra nödvändiga bibliotek |
   | 2. Dataladdning | Laddar in tränings-, validerings- och testdata från `FER-2013/` med `image_dataset_from_directory`. Utför data augmentation (flip, rotation, zoom) och skapar mindre dataset för snabb testning |
   | 3. Klassvikter | Räknar bilder per klass och beräknar vikter för att hantera obalanserat dataset |
    | 4. Modellbygge | Bygger en CNN med Conv2D-, MaxPooling-, Flatten-, Dense- och Dropout-lager |
    | 5. Snabbtest | Tränar modellen på ett litet dataset (5 batchar) för att verifiera att allt fungerar |
    | 6. Full träning | Tränar modellen på hela datasetet med `EarlyStopping` (max 50 epoker, patience=3). Sparar resultatet i `history` |
    | 7. Jämförelse | Testar flera modellvarianter (olika antal lager, regularisering, klassvikter) och jämför resultat med träningskurvor och confusion matrix |
    | 8. Utvärdering | Plottar tränings- och valideringskurvor (accuracy/loss) samt en **confusion matrix** med Seaborn |
    | 9. Prediktion | Gör prediktioner på nya bilder med den bästa modellen |

4. **Spara modellen (valfritt):**

   Om du vill spara din egen tränade modell kan du lägga till:

   ```python
   model.save('mitt_modellnamn.keras')
   ```

   i en ny cell i slutet av notebooken.

> **Obs:** På Windows kan du se en varning om att TensorFlow inte har GPU-stöd för native Windows. Detta påverkar inte körningen – modellen tränar på CPU.

---

## Projektstruktur

```
DL_individuell/
│
├── .python-version              # Anger Python 3.13.7
├── .gitignore                   # Ignorerar bl.a. .venv, checkpoints och dataset
├── requirements.txt             # Alla Python-paket som behövs
├── README.md                    # Denna fil
│
├── ReadMyFaceDude.ipynb         # Huvudfil: notebook för träning och utvärdering
├── my_face_model.keras          # Färdigtränad modell (se notis nedan)
│
└── FER-2013/                    # Dataset (måste laddas ner separat)
    ├── train/
    │   ├── angry/
    │   ├── disgust/
    │   ├── fear/
    │   ├── happy/
    │   ├── neutral/
    │   ├── sad/
    │   └── surprise/
    └── test/
        ├── angry/
        ├── disgust/
        ├── fear/
        ├── happy/
        ├── neutral/
        ├── sad/
        └── surprise/
```

---

## Använda den färdigtränade modellen (`my_face_model.keras`)

Om du inte vill träna modellen själv utan endast använda den färdiga:

```python
import tensorflow as tf
import numpy as np

# Ladda modellen
model = tf.keras.models.load_model('my_face_model.keras')

# Gör en prediktion på en ny bild
img = tf.keras.utils.load_img('min_bild.jpg', target_size=(48, 48), color_mode='grayscale')
img_array = tf.keras.utils.img_to_array(img)  # INGET / 255.0 – modellen har eget Rescaling-lager!
img_array = np.expand_dims(img_array, axis=0)  # Lägg till batch-dimension

prediction = model.predict(img_array, verbose=0)
class_names = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']
predicted_class = class_names[np.argmax(prediction)]
confidence = np.max(prediction)
print(f"Prediktion: {predicted_class} ({confidence:.2%})")
```

> **Notera:** Modellen förväntar sig **gråskalebilder** med dimensionerna **48×48 pixlar**.

---

## Felsökning

| Problem | Lösning |
|---------|---------|
| `ModuleNotFoundError` | Se till att du aktiverat din virtuella miljö och kört `pip install -r requirements.txt` |
| TensorFlow GPU-varning på Windows | Normalt – modellen kör på CPU. För GPU på Windows, använd WSL2 eller TensorFlow-DirectML |
| `FileNotFoundError: FER-2013/train` | Kontrollera att du laddat ner och extraherat datasetet till rotmappen |
| Jupyter startar inte | Prova `python -m jupyter notebook` istället för bara `jupyter notebook` |

---

## Tekniker & Arkitektur

- **Ramverk:** TensorFlow / Keras
- **Arkitektur (bästa modell):** Sekventiell CNN (4 Conv2D-block med BatchNorm → Flatten → 2 Dense-lager → Dropout → Dense(7, softmax))
- **Förbearbetning:** Rescaling (1/255), Data Augmentation (flip, rotation, zoom)
- **Regularisering:** Dropout (0.2), L2-regularisering (0.0001), Batch Normalization, EarlyStopping (patience=15), ReduceLROnPlateau
- **Obalanserade klasser:** Klassvikter beräknas per kategori
- **Bildstorlek:** 48×48 pixlar, gråskala
- **Klasser:** angry, disgust, fear, happy, neutral, sad, surprise
- **Prestanda:** ~58% test-accuracy med modellen `complex_l2`

---

*Projekt av Jakob – Individuell uppgift i Deep Learning.*
