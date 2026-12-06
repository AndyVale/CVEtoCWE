Multilabel dataset.
No unclassified cves in the dataset (every row has at least a correctly classified cwe). 
Mean pooling to extract representation from encoder (not cls encoding since it is more robust against finetuning).
Right now BCEWithLogitsLoss is used: no need of computing sigmoid on its own + treshold is fixed a .5 -> some labels are very rare, so using adaptive tresholds might lead to overfit

Micro metrics — sorted by validation F1
Model                         Threshold  Train P  Train R  Train F1  Val P   Val R   Val F1
----------------------------  ---------  -------  -------  --------  ------  ------  ------
focal_results                 per-label  --       --       --        0.6518  0.7896  0.7141
cross_entropy_rank8_clamp3    per-label  --       --       --        0.4198  0.7978  0.5501
cross_entropy_rank16_clamp4   per-label  --       --       --        0.4166  0.7905  0.5457
cross_entropy_rank8_clamp4    per-label  --       --       --        0.4153  0.7948  0.5455
cross_results                 per-label  --       --       --        0.4150  0.7913  0.5445
focal_loss_rank8_clamp4       per-label  --       --       --        0.4138  0.7872  0.5424
cross_entropy_rank8_noclamp   per-label  --       --       --        0.2821  0.7901  0.4157
cross_entropy_rank16_noclamp  per-label  --       --       --        0.2812  0.7882  0.4145
cross_entropy_rank12_noclamp  per-label  --       --       --        0.2127  0.7968  0.3358

Weighted metrics — sorted by validation F1
Model                         Threshold  Train P  Train R  Train F1  Val P   Val R   Val F1
----------------------------  ---------  -------  -------  --------  ------  ------  ------
cross_entropy_rank16_noclamp  per-label  --       --       --        0.8450  0.7882  0.8090
cross_entropy_rank8_clamp3    per-label  --       --       --        0.8294  0.7978  0.8083
cross_entropy_rank12_noclamp  per-label  --       --       --        0.8332  0.7968  0.8080
cross_entropy_rank8_noclamp   per-label  --       --       --        0.8358  0.7901  0.8076
cross_entropy_rank8_clamp4    per-label  --       --       --        0.8311  0.7948  0.8073
cross_entropy_rank16_clamp4   per-label  --       --       --        0.8277  0.7905  0.8033
cross_results                 per-label  --       --       --        0.8257  0.7913  0.8023
focal_loss_rank8_clamp4       per-label  --       --       --        0.8234  0.7872  0.7998
focal_results                 per-label  --       --       --        0.8183  0.7896  0.7983

Macro metrics — sorted by validation F1
Model                         Threshold  Train P  Train R  Train F1  Val P   Val R   Val F1
----------------------------  ---------  -------  -------  --------  ------  ------  ------
cross_entropy_rank16_noclamp  per-label  --       --       --        0.7625  0.6369  0.6584
cross_entropy_rank8_clamp3    per-label  --       --       --        0.7281  0.6438  0.6575
cross_entropy_rank8_clamp4    per-label  --       --       --        0.7361  0.6379  0.6564
cross_entropy_rank8_noclamp   per-label  --       --       --        0.7472  0.6329  0.6546
cross_entropy_rank12_noclamp  per-label  --       --       --        0.7520  0.6441  0.6497
cross_results                 per-label  --       --       --        0.7259  0.6408  0.6491
focal_loss_rank8_clamp4       per-label  --       --       --        0.7218  0.6347  0.6447
cross_entropy_rank16_clamp4   per-label  --       --       --        0.7147  0.6370  0.6442
focal_results                 per-label  --       --       --        0.6998  0.6281  0.6301

--: training evaluation was skipped.