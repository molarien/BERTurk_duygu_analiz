import torch
from torch.utils.data import DataLoader
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report

MODEL = "dbmdz/bert-base-turkish-cased"
EGITIM_SAYISI, TEST_SAYISI = 2000, 500
MAX_LEN, BATCH, LR, EPOCH = 64, 16, 3e-5, 2
device = "cuda" if torch.cuda.is_available() else "cpu"

# 1. Veri
ds = load_dataset("winvoker/turkish-sentiment-analysis-dataset")
ds = ds.filter(lambda x: x["label"] != "Notr")
etiket = {"Negative": 0, "Positive": 1}
ds = ds.map(lambda x: {"label": etiket[x["label"]]})
train = ds["train"].shuffle(seed=42).select(range(EGITIM_SAYISI))
test = ds["test"].shuffle(seed=42).select(range(TEST_SAYISI))

# 2. Tokenizer
tok = AutoTokenizer.from_pretrained(MODEL)
def tokenle(batch):
    return tok(batch["text"], truncation=True, padding="max_length", max_length=MAX_LEN)
train = train.map(tokenle, batched=True)
test = test.map(tokenle, batched=True)
sutunlar = ["input_ids", "attention_mask", "label"]
train.set_format("torch", columns=sutunlar)
test.set_format("torch", columns=sutunlar)
train_loader = DataLoader(train, batch_size=BATCH, shuffle=True)
test_loader = DataLoader(test, batch_size=BATCH)

# 3. Model
model = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=2).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=LR)

# 4. Eğitim
for epoch in range(EPOCH):
    model.train()
    toplam = 0
    for batch in train_loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        loss = model(input_ids=batch["input_ids"],
                     attention_mask=batch["attention_mask"],
                     labels=batch["label"]).loss
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        toplam += loss.item()
    print(f"Epoch {epoch+1}, ortalama loss: {toplam / len(train_loader):.4f}")

# 5. Test
model.eval()
tahmin, gercek = [], []
with torch.no_grad():
    for batch in test_loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        logits = model(input_ids=batch["input_ids"],
                       attention_mask=batch["attention_mask"]).logits
        tahmin += logits.argmax(dim=1).tolist()
        gercek += batch["label"].tolist()

print("Accuracy:", round(accuracy_score(gercek, tahmin), 4))
print("Macro F1:", round(f1_score(gercek, tahmin, average="macro"), 4))
print(confusion_matrix(gercek, tahmin))
print(classification_report(gercek, tahmin, target_names=["Negatif", "Pozitif"]))

# 6. Kaydet
model.save_pretrained("berturk_duygu")
tok.save_pretrained("berturk_duygu")