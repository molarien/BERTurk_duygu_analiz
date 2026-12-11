# BERTurk ile Türkçe Duygu Analizi

Türkçe ürün yorumlarını **olumlu / olumsuz** olarak sınıflandıran bir model.
Önceden eğitilmiş BERTurk modelini (`dbmdz/bert-base-turkish-cased`) PyTorch ile fine-tune ettim.
Eğitim döngüsünü Hugging Face Trainer kullanmadan, elle yazdım.

## Veri
- `winvoker/turkish-sentiment-analysis-dataset` (Hugging Face Hub)
- Nötr yorumlar çıkarıldı, 2 sınıf kaldı
- Hızlı deneme için 2000 eğitim, 500 test örneği

## Yöntem
1. Tokenizer ile metinleri token ID'lerine çevirme (max 64 token)
2. BERTurk + sınıflandırma katmanı (`Linear(768, 2)`)
3. AdamW, lr = 3e-5, batch = 16, 2 epoch
4. Test setinde accuracy, macro F1 ve karmaşıklık matrisi

## Sonuçlar
| Metrik | Değer |
|---|---|
| Accuracy | 0.946 |
| Macro F1 | 0.889 |
| Negatif F1 | 0.81 |
| Pozitif F1 | 0.97 |

Karmaşıklık matrisi (satır = gerçek, sütun = tahmin):
```
            Tahmin Neg  Tahmin Poz
Gerçek Neg      57          17
Gerçek Poz      10         416
```

**Gözlem:** Test setinin %85'i pozitif, yani veri dengesiz. Bu yüzden accuracy yerine
macro F1'e baktım. Model negatif yorumların %77'sini yakalayabiliyor, zayıf olduğu taraf bu.


## Çalıştırma
```bash
pip install -r requirements.txt
python BERTurk_duygu_analiz.py
```

## Neler öğrendim
- Türkçede alt kelime tokenization'ı (WordPiece) neden önemli
- Fine-tuning'de neden çok küçük learning rate kullanılıyor
- Dengesiz veride accuracy yanıltıcı olabiliyor, macro F1 ve sınıf bazlı recall daha bilgilendirici