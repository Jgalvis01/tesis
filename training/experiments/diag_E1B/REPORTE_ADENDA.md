# Adenda v1.2 — D7-D9

Todos los diagnósticos de esta adenda usan validation; D8 usa únicamente 256 filas de train.

## D7 — Checkpoints en validation

| Fase | Checkpoint | Accuracy | Balanced accuracy | Macro-F1 | MEL recall | Macro AUC | MEL AUC |
|---|---|---:|---:|---:|---:|---:|---:|
| phase1 | `/home/invitado/Escritorio/tesisGalvis/tesis/training/experiments/densenet121_20261022_170402_phase1/best_model.keras` | 0.674354 | 0.582575 | 0.536969 | 0.578616 | 0.915347 | 0.826485 |
| phase2 | `/home/invitado/Escritorio/tesisGalvis/tesis/training/experiments/densenet121_20261022_170402_phase2/best_model.keras` | 0.705800 | 0.707160 | 0.618644 | 0.490566 | 0.938531 | 0.839895 |

## D8 — Sobreajuste controlado

```json
{
  "epochs": 60,
  "final_train_accuracy": 1.0,
  "final_train_loss": 4.8287220124620944e-05,
  "gradient_mean_abs_first_batch": {
    "first_conv": 0.07336314022541046,
    "middle_conv": 0.0035869446583092213,
    "last_conv": 0.0018712691962718964
  },
  "passed_accuracy": true,
  "passed_gradients": true
}
```

## D9 — Curvas

```json
{
  "best_epoch_zero_based": {
    "phase1": 5,
    "phase2": 26
  },
  "snapshots": [
    {
      "phase": "phase1",
      "epoch": 5,
      "train_acc": 0.5853487849235535,
      "val_acc": 0.553459107875824,
      "train_loss": 1.3213011026382446,
      "learning_rate": 0.0010000000474974513
    },
    {
      "phase": "phase1",
      "epoch": 10,
      "train_acc": 0.6052005887031555,
      "val_acc": 0.6505939960479736,
      "train_loss": 1.1675126552581787,
      "learning_rate": 0.0010000000474974513
    },
    {
      "phase": "phase1",
      "epoch": 11,
      "train_acc": 0.6004473567008972,
      "val_acc": 0.6477987170219421,
      "train_loss": 1.239808440208435,
      "learning_rate": 0.0010000000474974513,
      "final": true
    },
    {
      "phase": "phase2",
      "epoch": 5,
      "train_acc": 0.6043618321418762,
      "val_acc": 0.6631726026535034,
      "train_loss": 1.1992148160934448,
      "learning_rate": 9.999999747378752e-05
    },
    {
      "phase": "phase2",
      "epoch": 10,
      "train_acc": 0.6264504194259644,
      "val_acc": 0.6086652874946594,
      "train_loss": 1.0662188529968262,
      "learning_rate": 9.999999747378752e-05
    },
    {
      "phase": "phase2",
      "epoch": 15,
      "train_acc": 0.6922969222068787,
      "val_acc": 0.6659678816795349,
      "train_loss": 0.7704405188560486,
      "learning_rate": 2.9999999242136255e-05
    },
    {
      "phase": "phase2",
      "epoch": 28,
      "train_acc": 0.7297637462615967,
      "val_acc": 0.677847683429718,
      "train_loss": 0.5685653686523438,
      "learning_rate": 2.699999868127634e-06,
      "final": true
    }
  ],
  "loss_at_lr_decay": [
    {
      "phase": "phase2",
      "epoch": 0,
      "learning_rate": 9.999999747378752e-05,
      "loss": 1.684773325920105
    },
    {
      "phase": "phase2",
      "epoch": 13,
      "learning_rate": 2.9999999242136255e-05,
      "loss": 0.8290035128593445
    },
    {
      "phase": "phase2",
      "epoch": 20,
      "learning_rate": 8.999999408842996e-06,
      "loss": 0.6348713636398315
    },
    {
      "phase": "phase2",
      "epoch": 24,
      "learning_rate": 2.699999868127634e-06,
      "loss": 0.5661654472351074
    }
  ]
}
```
