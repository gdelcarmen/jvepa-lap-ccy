# ACS Clinical Congress 2026 — Abstract Draft

**Title:** Evaluation of V-JEPA 2 Self-Supervised Video Representations for Automated Surgical Phase Recognition in Laparoscopic Cholecystectomy

**Authors:** Gabriel del Carmen, MD¹; [co-authors TBD]
**Institution:** ¹Department of Surgery, Albany Medical Center, Albany, NY

**Category:** Scientific Forum — AI Session (opt-in)

---

## Background
Automated surgical phase recognition enables intraoperative decision support, quality metrics, and surgical coaching. Current approaches require large labeled surgical video datasets for training. V-JEPA 2, a self-supervised video understanding model pretrained on 2M+ general videos, may offer strong surgical representations without domain-specific training. No study has evaluated V-JEPA 2 for surgical video understanding.

## Methods
We evaluated V-JEPA 2 (ViT-L) on the Cholec80 benchmark (80 laparoscopic cholecystectomy videos, 7 phases). Videos were sampled at 1 fps and processed as 16-frame clips. We assessed: (1) zero-shot clustering of V-JEPA 2 embeddings using K-means (k=7) with adjusted Rand index (ARI) and silhouette scores; (2) nearest-neighbor classification (k=1,5,10,20); and (3) linear probe classification on frozen features with weighted cross-entropy loss (AdamW, lr=1e-3, 50 epochs). Standard split: videos 1-40 train, 41-48 validation, 49-80 test.

## Results
[PENDING — fill after experiments]

**Zero-shot clustering:**
- ARI: [X.XXX]
- NMI: [X.XXX]  
- Silhouette (GT): [X.XXX]

**Nearest-neighbor (best k):**
- Accuracy: [XX.X%]
- F1 macro: [X.XXX]

**Linear probe:**
- Accuracy: [XX.X%]
- F1 macro: [X.XXX]
- Jaccard (IoU): [X.XXX]

Compared to published baselines:
| Model | Accuracy |
|-------|----------|
| TeCNO (2020) | 88.6% |
| Trans-SVNet (2021) | 90.1% |
| **V-JEPA 2 (ours)** | **[XX.X%]** |

## Conclusions
[PENDING — depends on results]

*If results are competitive (≥88%):*
V-JEPA 2 self-supervised representations achieve competitive surgical phase recognition accuracy without any surgical-specific training, suggesting general video understanding models can effectively transfer to the surgical domain. This approach reduces dependence on large labeled surgical datasets and opens pathways for scalable surgical AI.

*If results are modest (<88%):*
V-JEPA 2 zero-shot embeddings demonstrate meaningful surgical phase structure (ARI: X.XX), and linear probe performance of XX.X% approaches supervised baselines with minimal training. While a domain gap exists between general and surgical video, V-JEPA 2 provides a strong foundation requiring significantly less surgical-specific data than end-to-end approaches.

---

**Word count target:** 250-350 words
**Submission deadline:** March 2, 2026, 1:00 PM CT
