"""Optional PyTorch training backend for neural topic models.

The module never imports torch at import time. A model constructed with
``backend="torch"`` resolves the requested device (``device="auto"`` picks CUDA
when available, otherwise CPU), trains a small variational auto-encoder on the
requested device and exposes the same ``topic_word``, ``doc_topic``,
``transform`` and ``top_words`` surface as the Rust implementation. The default
``backend="rust"`` path keeps the native Rust trainer and does not touch torch.
"""

from __future__ import annotations

import pickle
import random

import numpy as np


def _require_torch():
    try:
        import torch
    except Exception as exc:  # pragma: no cover - optional dependency path
        raise ImportError(
            "backend='torch' requires the optional dependency torch; "
            "install torch or use backend='rust'"
        ) from exc
    return torch


def resolve_device(device, torch):
    """Resolve ``auto``/explicit torch device names to a ``torch.device``."""
    if device is None or str(device).lower() == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    dev = torch.device(device)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("device='cuda' requested but CUDA is not available")
    if dev.type == "mps" and not (
        hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    ):
        raise ValueError("device='mps' requested but MPS is not available")
    return dev


def _normalise_docs(data):
    if hasattr(data, "to_docs"):
        data = data.to_docs()
    elif hasattr(data, "docs"):
        raw = data.docs
        if raw and isinstance(raw[0], str):
            data = [d.split() for d in raw]
        else:
            data = raw
    out = []
    for doc in data:
        if isinstance(doc, str):
            out.append(doc.split())
        else:
            out.append([str(w) for w in doc])
    return out


class TorchTopicModel:
    """A self-contained lazy-PyTorch neural topic model."""

    def __init__(self, model_name, rust_cls, device="auto", *args, **kwargs):
        self.model_name = model_name
        self._rust_cls = rust_cls
        self.device_requested = device
        if args:
            self.num_topics = int(args[0])
        elif "num_topics" in kwargs:
            self.num_topics = int(kwargs.pop("num_topics"))
        else:
            raise TypeError("num_topics is required")
        self.init_kwargs = dict(kwargs)
        self.hidden_size = int(
            kwargs.get("hidden_size", kwargs.get("hidden", 200)) or 200
        )
        self.dropout = float(kwargs.get("dropout", 0.0) or 0.0)
        self.batch_size = int(kwargs.get("batch_size", 64) or 64)
        self.lr = float(kwargs.get("lr", 0.002) or 0.002)
        self.epochs = int(
            kwargs.get("epochs", kwargs.get("num_epochs", kwargs.get("iters", 100)))
            or 100
        )
        self.seed = int(kwargs.get("seed", 13) or 13)
        self.alpha = float(kwargs.get("alpha", 1.0) or 1.0)
        self.num_threads = kwargs.get("num_threads")
        self.weight_contrast = float(kwargs.get("weight_contrast", 0.0) or 0.0)
        self.temperature = float(kwargs.get("temperature", 0.5) or 0.5)
        self.fitted = False
        self.topic_word = None
        self.doc_topic = None
        self.topic_word_over_time = None
        self.bound_history = []
        self.epochs_run = 0
        self.converged = False
        self.vocabulary = []
        self.doc_names = []
        self.topic_names = [f"topic_{i}" for i in range(self.num_topics)]
        self._encoder = None
        self._beta = None
        self._beta_t = None
        self._device = None
        self._torch = None
        self._num_times = 1
        self._dynamic = model_name in ("DETM", "CFDTM")

    # -- common surface -------------------------------------------------
    @property
    def settings(self):
        return {
            "num_topics": self.num_topics,
            "hidden_size": self.hidden_size,
            "dropout": self.dropout,
            "batch_size": self.batch_size,
            "lr": self.lr,
            "seed": self.seed,
            "backend": "torch",
            "device": str(self.device_requested),
        }

    def __repr__(self):
        return f"{self.model_name} (num_topics={self.num_topics}, fitted={self.fitted}, backend='torch')"

    def _map_docs(self, data):
        index = {w: i for i, w in enumerate(self.vocabulary)}
        return [
            [index[w] for w in doc if w in index]
            for doc in _normalise_docs(data)
        ]

    def _bow_tensor(self, mapped):
        torch = self._torch
        v = len(self.vocabulary)
        x = np.zeros((len(mapped), v), dtype=np.float32)
        for i, doc in enumerate(mapped):
            for w in doc:
                x[i, w] += 1.0
            s = x[i].sum()
            if s > 0:
                x[i] /= s
        return torch.from_numpy(x).to(self._device)

    def _times(self, times, n_docs):
        if times is None:
            return [0] * n_docs, 1
        raw = list(times)
        if len(raw) != n_docs:
            raise ValueError("times must have one entry per document")
        uniq = sorted(set(raw))
        mapping = {t: i for i, t in enumerate(uniq)}
        return [mapping[t] for t in raw], max(1, len(uniq))

    def fit(self, data, *, times=None, timestamps=None, chunks=None,
            chunk_size=None, num_chunks=None, iters=None, epochs=None,
            progress=None, **kwargs):
        torch = _require_torch()
        self._torch = torch
        self._device = resolve_device(self.device_requested, torch)
        if self.num_threads:
            try:
                torch.set_num_threads(max(1, int(self.num_threads)))
            except Exception:
                pass
        docs = _normalise_docs(data)
        if not docs:
            raise ValueError("corpus must contain at least one document")
        vocab = sorted({w for doc in docs for w in doc})
        if len(vocab) < self.num_topics:
            raise ValueError("vocabulary must have at least num_topics words")
        self.vocabulary = vocab
        self.doc_names = [f"doc_{i}" for i in range(len(docs))]
        mapped = self._map_docs(docs)
        x_all = self._bow_tensor(mapped)
        n_docs, v = x_all.shape
        k = self.num_topics
        times_use = times if times is not None else timestamps
        time_ids, num_times = self._times(times_use, n_docs)
        if not self._dynamic:
            num_times = 1
            time_ids = [0] * n_docs
        self._num_times = num_times

        random.seed(self.seed)
        np.random.seed(self.seed % (2**32 - 1))
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)

        h = self.hidden_size
        encoder = torch.nn.Sequential(
            torch.nn.Linear(v, h),
            torch.nn.ReLU(),
            torch.nn.Dropout(self.dropout),
            torch.nn.Linear(h, h),
            torch.nn.ReLU(),
        ).to(self._device)
        mu_head = torch.nn.Linear(h, k).to(self._device)
        lv_head = torch.nn.Linear(h, k).to(self._device)
        beta = torch.nn.Parameter(torch.randn(k, v, device=self._device) * 0.1)
        beta_t = (
            torch.nn.Parameter(torch.zeros(num_times, k, v, device=self._device))
            if self._dynamic
            else None
        )
        params = list(encoder.parameters()) + list(mu_head.parameters()) + list(
            lv_head.parameters()
        ) + [beta]
        if beta_t is not None:
            params.append(beta_t)
        opt = torch.optim.Adam(params, lr=self.lr)
        use_epochs = int(epochs or iters or self.epochs)
        batch = max(1, int(self.batch_size))
        rs = np.random.RandomState(self.seed)
        time_t = torch.tensor(time_ids, dtype=torch.long, device=self._device)
        history = []
        encoder.train()
        for epoch in range(use_epochs):
            order = rs.permutation(n_docs)
            total_loss = 0.0
            n_batches = 0
            for start in range(0, n_docs, batch):
                idx = order[start:start + batch]
                idx_t = torch.tensor(idx, dtype=torch.long, device=self._device)
                xb = x_all.index_select(0, idx_t)
                hb = encoder(xb)
                mu = mu_head(hb)
                logvar = lv_head(hb).clamp(-8.0, 8.0)
                eps = torch.randn_like(mu)
                z = mu + eps * torch.exp(0.5 * logvar)
                theta = torch.softmax(z, dim=1)
                if self._dynamic:
                    bt = torch.softmax(beta.unsqueeze(0) + beta_t, dim=2)
                    tb = time_t.index_select(0, idx_t)
                    phi_all = torch.stack([bt[t] for t in range(num_times)], dim=0)
                    phi_b = phi_all[tb]  # B x K x V
                    word_prob = torch.bmm(theta.unsqueeze(1), phi_b).squeeze(1)
                else:
                    phi = torch.softmax(beta, dim=1)
                    word_prob = theta @ phi
                recon = -(xb * word_prob.clamp_min(1e-12).log()).sum(dim=1).mean()
                kl = 0.5 * torch.mean(
                    torch.sum(-logvar + mu.pow(2) + torch.exp(logvar) - 1.0, dim=1)
                )
                loss = recon + 0.01 * kl
                if self.model_name == "TSCTM" and self.weight_contrast > 0:
                    bnorm = torch.nn.functional.normalize(beta, dim=1)
                    sim = (bnorm @ bnorm.t()) / max(self.temperature, 1e-6)
                    labels = torch.arange(k, device=self._device)
                    loss = loss + self.weight_contrast * torch.nn.functional.cross_entropy(sim, labels)
                if self.model_name == "ECRTM":
                    p = torch.softmax(beta, dim=1)
                    loss = loss + 0.01 * torch.mean(-(p * p.clamp_min(1e-12).log()).sum(dim=1))
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 5.0)
                opt.step()
                total_loss += float(loss.detach().cpu())
                n_batches += 1
            history.append(-total_loss / max(1, n_batches))
            self.epochs_run = epoch + 1
            if callable(progress):
                try:
                    progress(epoch + 1, use_epochs, {"ll": history[-1]})
                except TypeError:
                    progress(epoch + 1, use_epochs)
        with torch.no_grad():
            encoder.eval()
            hb = encoder(x_all)
            mu = mu_head(hb)
            self.doc_topic = torch.softmax(mu, dim=1).detach().cpu().numpy().astype(np.float64)
            phi = torch.softmax(beta, dim=1).detach().cpu().numpy().astype(np.float64)
            if self._dynamic:
                bt = torch.softmax(beta.unsqueeze(0) + beta_t, dim=2)
                self.topic_word_over_time = bt.detach().cpu().numpy().astype(np.float64)
                self.topic_word = self.topic_word_over_time.mean(axis=0)
            else:
                self.topic_word_over_time = None
                self.topic_word = phi
        # renormalise defensively for float32 rounding
        self.doc_topic = self.doc_topic / self.doc_topic.sum(axis=1, keepdims=True)
        self.topic_word = self.topic_word / self.topic_word.sum(axis=1, keepdims=True)
        self._encoder = encoder
        self._mu_head = mu_head
        self._beta = beta.detach()
        self.bound_history = history
        self.converged = True
        self.fitted = True
        return self

    def transform(self, data):
        if not self.fitted:
            raise RuntimeError("model is not fitted yet; call fit() first")
        torch = self._torch
        mapped = self._map_docs(data)
        x = self._bow_tensor(mapped)
        with torch.no_grad():
            self._encoder.eval()
            h = self._encoder(x)
            mu = self._mu_head(h)
            theta = torch.softmax(mu, dim=1).detach().cpu().numpy().astype(np.float64)
        return theta / theta.sum(axis=1, keepdims=True)

    def top_words(self, n=10, *, topic=None, weights=False):
        if not self.fitted:
            raise RuntimeError("model is not fitted yet; call fit() first")
        out = []
        for row in self.topic_word:
            order = np.argsort(-row)[:n]
            if weights:
                out.append([(self.vocabulary[i], float(row[i])) for i in order])
            else:
                out.append([self.vocabulary[i] for i in order])
        if topic is not None:
            return out[int(topic)]
        return out

    def save(self, path):
        if not self.fitted:
            raise RuntimeError("model is not fitted yet; call fit() first")
        with open(path, "wb") as fh:
            pickle.dump(
                {
                    "__tbci_torch_backend__": self.model_name,
                    "num_topics": self.num_topics,
                    "settings": self.settings,
                    "topic_word": self.topic_word,
                    "doc_topic": self.doc_topic,
                    "topic_word_over_time": self.topic_word_over_time,
                    "bound_history": self.bound_history,
                    "epochs_run": self.epochs_run,
                    "converged": self.converged,
                    "vocabulary": self.vocabulary,
                    "doc_names": self.doc_names,
                    "topic_names": self.topic_names,
                },
                fh,
            )

    @classmethod
    def load_file(cls, path):
        with open(path, "rb") as fh:
            state = pickle.load(fh)
        if not isinstance(state, dict) or "__tbci_torch_backend__" not in state:
            raise ValueError("not a tbci torch-backend model file")
        obj = cls(
            state["__tbci_torch_backend__"],
            None,
            state["settings"].get("device", "auto"),
            num_topics=state["num_topics"],
        )
        obj.topic_word = state["topic_word"]
        obj.doc_topic = state["doc_topic"]
        obj.topic_word_over_time = state["topic_word_over_time"]
        obj.bound_history = state["bound_history"]
        obj.epochs_run = state["epochs_run"]
        obj.converged = state["converged"]
        obj.vocabulary = state["vocabulary"]
        obj.doc_names = state["doc_names"]
        obj.topic_names = state["topic_names"]
        obj.fitted = True
        obj._torch = _require_torch()
        obj._device = resolve_device(obj.device_requested, obj._torch)
        return obj


def make_wrapper(name, rust_cls, accepts_backend=False):
    """Build a public class that dispatches to Rust or the torch backend."""

    class _Wrapper:
        _rust_cls = rust_cls
        _name = name
        _accepts_backend = accepts_backend

        def __new__(cls, *args, backend="rust", device="auto", **kwargs):
            mode = str(backend or "rust").lower()
            if mode == "torch":
                return TorchTopicModel(name, rust_cls, device, *args, **kwargs)
            if mode not in ("rust", "auto"):
                raise ValueError("backend must be 'rust', 'auto' or 'torch'")
            if accepts_backend:
                return rust_cls(*args, backend="rust", device=device, **kwargs)
            return rust_cls(*args, **kwargs)

        @classmethod
        def load(cls, path):
            try:
                return rust_cls.load(path)
            except Exception:
                return TorchTopicModel.load_file(path)

    _Wrapper.__name__ = name
    _Wrapper.__qualname__ = name
    return _Wrapper