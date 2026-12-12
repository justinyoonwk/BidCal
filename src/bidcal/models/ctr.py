"""CTR models in TensorFlow/Keras (tf.keras, TF 2.15).

All models take {"ids": int32 [B, F], "dense": float32 [B, D]} and return logits [B].
Categorical/bucketized ids are local per field; a single embedding table is used with
per-field offsets (one gather per batch).
"""
from __future__ import annotations

import numpy as np
import tensorflow as tf


class FieldEmbedding(tf.keras.layers.Layer):
    def __init__(self, field_dims, dim, l2=0.0, name=None):
        super().__init__(name=name)
        # numpy, turned into a constant inside call(): an eager tf.constant created here is
        # captured as an external graph input by tf2onnx and breaks ONNX export
        self._offsets = np.concatenate([[0], np.cumsum(field_dims)[:-1]]).astype(np.int32)
        self.total = int(np.sum(field_dims))
        self.dim = dim
        self.l2 = l2

    def build(self, _):
        self.table = self.add_weight(
            name="table", shape=(self.total, self.dim),
            initializer=tf.keras.initializers.RandomNormal(stddev=0.01 if self.dim > 1 else 0.0))

    def call(self, ids):
        e = tf.gather(self.table, ids + tf.constant(self._offsets))  # [B, F, dim]
        if self.l2 > 0:
            self.add_loss(self.l2 * tf.reduce_mean(tf.reduce_sum(tf.square(e), [1, 2])))
        return e


def mlp(units, dropout=0.0, name="mlp"):
    layers = []
    for i, u in enumerate(units):
        layers.append(tf.keras.layers.Dense(u, activation="relu", name=f"{name}_{i}"))
        if dropout > 0:
            layers.append(tf.keras.layers.Dropout(dropout))
    return tf.keras.Sequential(layers, name=name)


class LogisticRegression(tf.keras.Model):
    """Hashed LR: one weight per (field, id) plus a linear term on log-dense features."""

    def __init__(self, field_dims, n_dense, l2=0.0):
        super().__init__()
        self.w = FieldEmbedding(field_dims, 1, l2=l2, name="lr_w")
        self.wd = tf.keras.layers.Dense(1, name="lr_dense") if n_dense else None
        self.b = tf.Variable(0.0, name="bias")

    def call(self, x, training=False):
        logit = tf.reduce_sum(self.w(x["ids"]), axis=[1, 2]) + self.b
        if self.wd is not None:
            logit += tf.squeeze(self.wd(x["dense"]), -1)
        return logit


class DeepFM(tf.keras.Model):
    def __init__(self, field_dims, dim=16, hidden=(400, 400, 400), dropout=0.0, l2=0.0):
        super().__init__()
        self.first = FieldEmbedding(field_dims, 1, name="fm_first")
        self.emb = FieldEmbedding(field_dims, dim, l2=l2, name="fm_emb")
        self.deep = mlp(hidden, dropout, "deep")
        self.out = tf.keras.layers.Dense(1, name="deep_out")
        self.b = tf.Variable(0.0, name="bias")
        self.n_fields = len(field_dims)
        self.dim = dim

    def call(self, x, training=False):
        ids = x["ids"]
        first = tf.reduce_sum(self.first(ids), axis=[1, 2])
        e = self.emb(ids)                                   # [B, F, k]
        sum_sq = tf.square(tf.reduce_sum(e, 1))
        sq_sum = tf.reduce_sum(tf.square(e), 1)
        fm = 0.5 * tf.reduce_sum(sum_sq - sq_sum, 1)
        deep = tf.squeeze(self.out(self.deep(
            tf.reshape(e, [-1, self.n_fields * self.dim]), training=training)), -1)
        return first + fm + deep + self.b


class CrossLayerV2(tf.keras.layers.Layer):
    """x_{l+1} = x0 * (W x_l + b) + x_l  (DCN-v2, full-rank W)."""

    def build(self, shape):
        d = int(shape[-1])
        self.dense = tf.keras.layers.Dense(d, kernel_initializer="glorot_uniform")

    def call(self, x0, x):
        return x0 * self.dense(x) + x


class DCNv2(tf.keras.Model):
    """Parallel DCN-v2: cross network and DNN on the same input, concatenated."""

    def __init__(self, field_dims, n_dense, dim=16, n_cross=3, hidden=(400, 400, 400),
                 dropout=0.0, l2=0.0):
        super().__init__()
        self.emb = FieldEmbedding(field_dims, dim, l2=l2, name="dcn_emb")
        self.cross = [CrossLayerV2(name=f"cross_{i}") for i in range(n_cross)]
        self.deep = mlp(hidden, dropout, "deep")
        self.out = tf.keras.layers.Dense(1, name="dcn_out")
        self.n_fields, self.dim, self.n_dense = len(field_dims), dim, n_dense

    def call(self, x, training=False):
        e = tf.reshape(self.emb(x["ids"]), [-1, self.n_fields * self.dim])
        x0 = tf.concat([e, x["dense"]], 1) if self.n_dense else e
        xc = x0
        for layer in self.cross:
            xc = layer(x0, xc)
        h = self.deep(x0, training=training)
        return tf.squeeze(self.out(tf.concat([xc, h], 1)), -1)


def build(name, field_dims, n_dense, **kw):
    if name == "lr":
        return LogisticRegression(field_dims, n_dense, l2=kw.get("l2", 0.0))
    if name == "deepfm":
        return DeepFM(field_dims, dim=kw.get("dim", 16), hidden=kw.get("hidden", (400, 400, 400)),
                      dropout=kw.get("dropout", 0.0), l2=kw.get("l2", 0.0))
    if name == "dcnv2":
        return DCNv2(field_dims, n_dense, dim=kw.get("dim", 16), n_cross=kw.get("n_cross", 3),
                     hidden=kw.get("hidden", (400, 400, 400)), dropout=kw.get("dropout", 0.0),
                     l2=kw.get("l2", 0.0))
    raise ValueError(name)


# ---------------------------------------------------------------- losses
def make_loss(kind="bce", pos_weight=1.0, gamma=2.0, alpha=None):
    """Returns f(y, logits, sample_weight) -> scalar.

    bce      : standard binary cross-entropy (MLE of a Bernoulli model)
    wbce     : positives weighted by pos_weight (class weight)
    focal    : (1 - p_t)^gamma * CE, optional alpha balancing (Lin et al. 2017)
    """
    def bce(y, logits, w=None):
        ce = tf.nn.sigmoid_cross_entropy_with_logits(labels=y, logits=logits)
        if kind == "wbce":
            ce = ce * (1.0 + (pos_weight - 1.0) * y)
        elif kind == "focal":
            p = tf.sigmoid(logits)
            p_t = y * p + (1 - y) * (1 - p)
            ce = ce * tf.pow(1.0 - p_t, gamma)
            if alpha is not None:
                ce = ce * (y * alpha + (1 - y) * (1 - alpha))
        if w is not None:
            ce = ce * w
        return tf.reduce_mean(ce)
    return bce
