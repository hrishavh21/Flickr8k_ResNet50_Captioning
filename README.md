### 

### **# Flickr8k ResNet50 Image Captioning**

### 

### **An image captioning model that generates English descriptions for images. A ResNet50 encoder (pretrained on ImageNet) extracts image features, and an LSTM decoder generates the caption one word at a time. Trained and evaluated on Flickr8k.**

### 

### **## Model**

### 

### **- \*\*Encoder:\*\* ResNet50 pretrained on ImageNet. Produces a 2048-dimensional feature vector per image. All layers are frozen during baseline training.**

### **- \*\*Decoder:\*\* LSTM with 256-dimensional word embeddings and a 512-dimensional hidden state.**

### **- \*\*Baseline training:\*\* AdamW, learning rate 0.0001, batch size 8, up to 15 epochs, early stopping after 3 epochs without validation improvement.**

### **- \*\*Fine-tuning:\*\* starts from the baseline and unfreezes ResNet50 `layer4`. See \[Fine-tuning](#fine-tuning-optional).**

### 

### **## Project Structure**

### 

### **```**

### **├── app.py                  # Streamlit web app**

### **├── inference/              # Command-line caption generation**

### **├── models/                 # Encoder, decoder, and full model definitions**

### **├── training/               # Dataset preparation, training, fine-tuning, and evaluation**

### **├── tests/                  # Test and inspection scripts**

### **└── requirements.txt**

### **```**

### 

### **## Installation**

### 

### **```bash**

### **git clone https://github.com/hrishavh21/Flickr8k\_ResNet50\_Captioning.git**

### **cd Flickr8k\_ResNet50\_Captioning**

### **python -m venv venv**

### **venv\\Scripts\\activate**

### **pip install -r requirements.txt**

### **```**

### 

### **## Dataset Setup**

### 

### **The dataset is downloaded from Hugging Face (`intro/flickr8k`) and processed locally. It is not included in this repository.**

### 

### **Run these from the project root, in this order:**

### 

### **```bash**

### **python training/prepare\_full\_dataset.py   # downloads Flickr8k, resizes images to 224x224, writes train.json, dev.json, test.json**

### **python training/build\_full\_vocabulary.py  # builds vocabulary.json from the training split, writes train\_tokenized.json, dev\_tokenized.json, test\_tokenized.json**

### **```**

### 

### **After both steps, `data/processed/full/` contains:**

### 

### **- `images/train/`, `images/dev/`, `images/test/`**

### **- `train.json`, `dev.json`, `test.json`**

### **- `vocabulary.json`**

### **- `train\_tokenized.json`, `dev\_tokenized.json`, `test\_tokenized.json`**

### 

### **The vocabulary is built from the training split only. Words that appear only in the dev or test splits are mapped to `<unk>`.**

### 

### **## Training**

### 

### **Train the baseline model first:**

### 

### **```bash**

### **python training/train\_model.py**

### **```**

### 

### **The best model is saved to `checkpoints/best\_model.pth`, and loss history is written to `checkpoints/training\_history.json`. Model weights are not included in the repository, so you must train the model or download the weights before using the app.**

### 

### **## Fine-tuning (optional)**

### 

### **Fine-tuning starts from the trained baseline and unfreezes the last ResNet50 block (`layer4`) so the encoder adapts to the Flickr8k images.**

### 

### **```bash**

### **python training/finetune\_model.py**

### **```**

### 

### **- \*\*Encoder (layer4):\*\* learning rate 1e-5**

### **- \*\*Decoder (LSTM):\*\* learning rate 1e-4**

### **- Batch size 4, up to 5 epochs, early stopping after 2 epochs without improvement**

### **- Output: `checkpoints/best\_model\_finetuned.pth`**

### 

### **During fine-tuning, only `layer4` is trainable. BatchNorm layers stay in evaluation mode, so their running statistics are not updated. This keeps the pretrained statistics stable with small batches.**

### 

### **This step needs `checkpoints/best\_model.pth` to exist first.**

### 

### **## Generating a Caption (command line)**

### 

### **```bash**

### **python inference/generate\_caption.py --image path/to/your\_image.jpg**

### **```**

### 

### **Uses `checkpoints/best\_model.pth` and greedy decoding, which picks the most likely word at each step, up to 30 words.**

### 

### **## Web App**

### 

### **```bash**

### **streamlit run app.py**

### **```**

### 

### **Open the URL shown in the terminal (usually http://localhost:8501). Upload a JPG or PNG image, choose a model, and click \*\*Generate Caption\*\*.**

### 

### **- \*\*Original ResNet50 + LSTM:\*\* loads `checkpoints/best\_model.pth`**

### **- \*\*Fine-tuned ResNet50 + LSTM:\*\* loads `checkpoints/best\_model\_finetuned.pth`. Run fine-tuning first to create it.**

### 

### **Both options also need `data/processed/full/vocabulary.json`.**

### 

### **## Comparing the Models**

### 

### **```bash**

### **python training/compare\_models.py**

### **```**

### 

### **Picks 10 random test images (fixed seed, so the same images are chosen each run) and prints the caption from each model next to the five reference captions. This is a qualitative comparison.**

### 

### **## Evaluation**

### 

### **Each evaluation script generates one caption per unique test image using greedy decoding and compares it with the five reference captions for that image.**

### 

### **```bash**

### **python training/evaluate\_model.py              # original model**

### **python training/evaluate\_finetuned\_model.py    # fine-tuned model**

### **```**

### 

### **Both scripts report:**

### 

### **- \*\*BLEU-1:\*\* overlap of single words**

### **- \*\*BLEU-4:\*\* overlap of up to four-word sequences**

### 

### **| Model | BLEU-1 | BLEU-4 |**

### **|---|---|---|**

### **| Original ResNet50 + LSTM | 0.6074 | 0.1946 |**

### **| Fine-tuned ResNet50 + LSTM | 0.6114 | 0.1896 |**

### 

### **On the 1000 test images, the two models score nearly the same. The fine-tuned model's best validation loss was reached after its first epoch.**

### 

### **BLEU measures n-gram overlap with reference captions, so it doesn't fully capture caption quality. Read it alongside the qualitative comparison above.**

### 

### **## Requirements**

### 

### **Listed in `requirements.txt`. Tested with Python 3.12 on Windows, with PyTorch 2.15 and Streamlit 1.67.**

