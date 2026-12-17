import os
import math
import numpy as np

import torch
from torch import nn
import torch.nn.functional as F

import helpers
from helpers_style import LINESTYLES, get_label, safe_name, make_pads, add_legend, save_fig

'''
Classifier two-sample test (C2ST): a small MLP learns to separate two samples of [N, Ndim] rows (label 0 = original,
1 = generated). On a held-out test split its accuracy is ~0.5 if the samples agree, the p-value uses the null
accuracy ~ Gaus(0.5, 0.25/N_test). The classifier is saved next to the plots and reused unless --c2st-retrain.
'''

# ---------------------------------------------------------------------
# Model and in-memory loaders
# ---------------------------------------------------------------------
class model_classifier(nn.Module):
  def __init__(self, input_dim, hidden_dim=64, num_layers=3):
      super().__init__()
      self.config = {"input_dim": input_dim, "hidden_dim": hidden_dim, "num_layers": num_layers}

      layers = [nn.Linear(input_dim, hidden_dim), nn.SiLU()]
      for _ in range(num_layers-1): layers += [nn.Linear(hidden_dim, hidden_dim), nn.SiLU()]
      layers.append(nn.Linear(hidden_dim, 1))
      self.net = nn.Sequential(*layers)

      #Standardization of the inputs, stored in the state dict so a reloaded classifier sees the same scaling
      self.register_buffer("mean", torch.zeros(input_dim))
      self.register_buffer("std", torch.ones(input_dim))

  def forward(self, x):
      x = ((x - self.mean) / self.std).clamp(-50, 50) #clamp protects against wild generated outliers
      return self.net(x).squeeze(-1) #logits [B]

def make_loader(X, y, batch_size=1024, shuffle=False):
  '''Everything already in memory, so fetch whole batches by tensor indexing instead of per-sample collation'''
  dataset = torch.utils.data.TensorDataset(X, y)
  sampler = torch.utils.data.RandomSampler(dataset) if shuffle else torch.utils.data.SequentialSampler(dataset)
  return torch.utils.data.DataLoader(dataset, sampler=torch.utils.data.BatchSampler(sampler, batch_size, drop_last=False), batch_size=None)

def make_c2st_data(sample_a, sample_b, max_samples=-1, seed=0, fractions=(0.6, 0.2)):
  '''
  Balanced train/test/val splits of two [N, Ndim] samples, at most max_samples finite rows per sample.
  Seeded, so the same inputs give the same splits and a reloaded classifier is still evaluated on unseen rows.
  '''
  rng = np.random.default_rng(seed)
  samples = [np.asarray(s, dtype=np.float32) for s in (sample_a, sample_b)]
  samples = [s[np.all(np.isfinite(s), axis=-1)] for s in samples]
  N = min(len(samples[0]), len(samples[1]), int(max_samples)) if max_samples>0 else min(len(samples[0]), len(samples[1]))
  X = np.concatenate([s[rng.choice(len(s), N, replace=False)] for s in samples])
  y = np.concatenate([np.zeros(N), np.ones(N)]).astype(np.float32)
  perm = rng.permutation(2*N)
  X, y = torch.from_numpy(X[perm]), torch.from_numpy(y[perm])

  ntrain, ntest = int(fractions[0]*2*N), int(fractions[1]*2*N)
  return {"train": (X[:ntrain], y[:ntrain]), "test": (X[ntrain:ntrain+ntest], y[ntrain:ntrain+ntest]), "val": (X[ntrain+ntest:], y[ntrain+ntest:])}

# ---------------------------------------------------------------------
# Train and evaluate
# ---------------------------------------------------------------------
@torch.no_grad()
def predict(model, loader):
  '''Return the logits and labels of a loader as tensors'''
  model.eval()
  logits, labels = [], []
  for X, y in loader:
      logits.append(model(X))
      labels.append(y)
  return torch.cat(logits), torch.cat(labels)

def train_classifier(model, train_loader, val_loader, epochs=20, lr=1e-3, patience=3):
  '''BCE training with early stopping on the validation loss, keeps the best weights'''
  optimizer = torch.optim.Adam(model.parameters(), lr=lr)
  history = {"train_loss": [], "val_loss": [], "val_acc": []}
  best_loss, best_state, counter = float("inf"), None, 0
  for epoch in range(epochs):
      model.train()
      loss_sum, n = 0.0, 0
      for X, y in train_loader:
          optimizer.zero_grad()
          loss = F.binary_cross_entropy_with_logits(model(X), y)
          loss.backward()
          optimizer.step()
          loss_sum += loss.item()*len(y)
          n += len(y)

      logits, y = predict(model, val_loader)
      val_loss = F.binary_cross_entropy_with_logits(logits, y).item()
      history["train_loss"].append(loss_sum/n)
      history["val_loss"].append(val_loss)
      history["val_acc"].append(((logits > 0).float() == y).float().mean().item())
      print(f"C2ST epoch {epoch+1} train loss={loss_sum/n:.5f} val loss={val_loss:.5f} val acc={history['val_acc'][-1]:.4f}", flush=True)

      #early stopping
      if val_loss < best_loss:
          best_loss, counter = val_loss, 0
          best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
      else:
          counter += 1
          if counter >= patience: break

  model.load_state_dict(best_state)
  return history

def c2st_metrics(scores, labels):
  '''Accuracy, ROC AUC (Mann-Whitney ranks) and the one-sided p-value of the accuracy under the null'''
  acc = float(np.mean((scores > 0.5) == (labels == 1)))
  ranks = np.empty(len(scores))
  ranks[np.argsort(scores)] = np.arange(1, len(scores)+1)
  n1 = labels.sum()
  n0 = len(labels) - n1
  auc = float((ranks[labels == 1].sum() - n1*(n1+1)/2) / (n1*n0))
  z = (acc - 0.5) / math.sqrt(0.25/len(labels))
  return {"acc": acc, "AUC": auc, "pvalue": 0.5*math.erfc(z/math.sqrt(2)), "N_test": int(len(labels))}

# ---------------------------------------------------------------------
# Debug plots
# ---------------------------------------------------------------------
def c2st_plot(classifiers, sample_labels=["original","generated"], out_dir="./Plots/", name="projection"):
  '''Loss curves, test-score distributions and ROC curve of the (history, scores, labels, metrics) classifier of each generated sample'''
  fig, axs, _ = make_pads(3)
  single = len(classifiers)==1

  for ic, (history, scores, labels, metrics) in enumerate(classifiers):
      color, linestyle, label = f"C{ic+1}", LINESTYLES[(ic+1) % len(LINESTYLES)], sample_labels[ic+1]

      #Loss vs epoch
      epochs = range(1, len(history["train_loss"]) + 1)
      axs[0].plot(epochs, history["train_loss"], marker="o", color=color, label="Train" if single else label)
      axs[0].plot(epochs, history["val_loss"], marker="o", color=color, linestyle="--", label="Validation" if single else None)

      #Classifier score per sample, flat at 0.5 if the samples agree. Each classifier has its own scores of the original
      axs[1].hist(scores[labels == 0], bins=50, range=(0, 1), histtype="step", color="C0" if single else color, linestyle="-" if single else ":", label=sample_labels[0] if single else None)
      axs[1].hist(scores[labels == 1], bins=50, range=(0, 1), histtype="step", color=color, linestyle=linestyle if single else "-", label=label)

      #ROC curve
      order = np.argsort(-scores)
      tpr = np.cumsum(labels[order] == 1) / max(np.sum(labels == 1), 1)
      fpr = np.cumsum(labels[order] == 0) / max(np.sum(labels == 0), 1)
      axs[2].plot(fpr, tpr, color=color, linestyle=linestyle, label=f"AUC = {metrics['AUC']:.3f}" if single else f"{label} ({metrics['AUC']:.3f})")

  if not single:
      for label, linestyle in (("Train", "-"), ("Validation", "--")): axs[0].plot([], [], color="grey", linestyle=linestyle, label=label)
      axs[1].plot([], [], color="grey", linestyle=":", label=sample_labels[0])
  axs[0].axhline(math.log(2), color="grey", linestyle=":", lw=0.8, label="Random guess")
  axs[0].set_xlabel(get_label("epoch"))
  axs[0].set_ylabel(get_label("bce"))
  axs[1].set_yscale("log")
  axs[1].set_xlabel(get_label("score"))
  axs[1].set_ylabel(get_label("counts"))
  axs[2].plot([0, 1], [0, 1], color="grey", linestyle=":", lw=0.8)
  axs[2].set_xlabel(get_label("fpr"))
  axs[2].set_ylabel(get_label("tpr"))
  axs[2].set_yticks(np.linspace(0, 1, 6))
  add_legend(axs[2], loc="lower right" if single else None, title=None if single else "AUC")

  save_fig(fig, out_dir, f"c2st_{name}", panels=["loss", "score", "roc"])

# ---------------------------------------------------------------------
# Main function
# ---------------------------------------------------------------------
@torch.inference_mode(False) #plot_validation_samples runs in inference mode, so re-enable autograd and make the data/model
@torch.enable_grad()         #here as normal tensors (inference tensors can't be saved for backward or updated in-place)
def c2st(inputs, args, results=None, labels=["original","generated"], out_dir="./Plots/", name="projection", batch_size=1024):
  '''
  C2ST between inputs[0] and each of the other inputs (flat [N, Ndim] arrays). The classifier is stored in out_dir/c2st_{name}.pt
  (c2st_{name}_{label}.pt for several samples) and reused if it exists (unless --c2st-retrain), stores results[{name}_c2st_acc/AUC/pvalue]
  in the results dictionary of each generated sample.
  '''
  device = getattr(args, "device", None) or ("cuda" if torch.cuda.is_available() else "cpu")

  classifiers = []
  for ic, sample in enumerate(inputs[1:]):
      path = os.path.join(out_dir, f"c2st_{name}.pt" if len(inputs)==2 else f"c2st_{name}_{safe_name(labels[ic+1])}.pt")

      #In-memory data, already on the device
      data = make_c2st_data(inputs[0], sample, max_samples=getattr(args, "c2st_max_samples", -1), seed=getattr(args, "seed", 0))
      loaders = {key: make_loader(X.to(device), y.to(device), batch_size, shuffle=key=="train") for key, (X, y) in data.items()}
      model = model_classifier(data["train"][0].shape[1]).to(device)

      #Reuse the stored classifier if it matches, otherwise train and save it
      C2ST_SPLITS = {"fit": "train", "early_stopping": "val", "evaluate": "test"}
      saved = helpers.load_torchpickle(path) if os.path.exists(path) and not getattr(args, "c2st_retrain", False) else None
      data_info = {"splits": C2ST_SPLITS, "sizes": {key: len(y) for key, (_, y) in data.items()}}
      if saved is not None and saved["model_config"] == model.config and saved.get("data_info") == data_info:
          print(f"Reusing C2ST classifier {path}", flush=True)
          model.load_state_dict(saved["model_state_dict"])
          history = saved["history"]
      else:
          model.mean.copy_(data["train"][0].mean(dim=0).to(device))
          model.std.copy_(data["train"][0].std(dim=0).clamp_min(1e-6).to(device))
          history = train_classifier(model, loaders[C2ST_SPLITS["fit"]], loaders[C2ST_SPLITS["early_stopping"]], epochs=getattr(args, "c2st_epochs", 20))
          helpers.save_torchpickle({"model_config": model.config, "model_state_dict": model.state_dict(), "history": history, "data_info": data_info}, path)
          print(f"Saved C2ST classifier to {path}", flush=True)

      #Evaluate on the held-out test split
      logits, y = predict(model, loaders[C2ST_SPLITS["evaluate"]])
      scores, y = torch.sigmoid(logits).cpu().numpy(), y.cpu().numpy()
      metrics = c2st_metrics(scores, y)
      print(f"{labels[ic+1]} {name}_c2st", " ".join(f"{key} {value:.4g}" for key, value in metrics.items()), flush=True)
      classifiers.append((history, scores, y, metrics))

      if results is not None:
          for key in ["acc", "AUC", "pvalue"]:
              results[ic][f"{name}_c2st_{key}"] = metrics[key]

  c2st_plot(classifiers, sample_labels=labels, out_dir=out_dir, name=name)
  return [metrics for _, _, _, metrics in classifiers]
