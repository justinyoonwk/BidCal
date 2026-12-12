"""CVR / multi-task models for Ali-CCP (TensorFlow/Keras).

Every model outputs (ctr_logit, cvr_logit); pCTCVR = sigmoid(ctr) * sigmoid(cvr).
How the CVR head is trained is decided by the objective, not the architecture:

  objective "clicked" : CVR loss = BCE(purchase, pCVR) on clicked impressions only
                        (the naive approach, trains on the click space)
  objective "entire"  : CTCVR loss = BCE(click AND purchase, pCTR * pCVR) on all
                        impressions (ESMM, Ma et al. 2018); pCVR is never directly supervised

Architectures
  separate      : two independent embedding tables and towers (no parameter sharing)
  shared_emb    : one embedding table, separate towers (ESMM's sharing)
  shared_bottom : shared embedding + shared MLP bottom, small task heads
  mmoe          : shared embedding, n experts, one softmax gate per task (Ma et al. 2018 KDD)
"""
import numpy as np
import tensorflow as tf

from bidcal.models.ctr import FieldEmbedding, mlp


class MultiTask(tf.keras.Model):
    def __init__(self, field_dims, n_dense, arch="shared_emb", dim=16, tower=(256, 128),
                 bottom=(256,), n_experts=4, expert=(256,)):
        super().__init__()
        self.arch, self.n_fields, self.dim, self.n_dense = arch, len(field_dims), dim, n_dense
        self.emb = FieldEmbedding(field_dims, dim, name="emb")
        if arch == "separate":
            self.emb_cvr = FieldEmbedding(field_dims, dim, name="emb_cvr")
        if arch == "shared_bottom":
            self.bottom = mlp(bottom, name="bottom")
        if arch == "mmoe":
            self.experts = [mlp(expert, name=f"expert{i}") for i in range(n_experts)]
            self.gates = [tf.keras.layers.Dense(n_experts, activation="softmax", name=f"gate{t}")
                          for t in range(2)]
        self.ctr_tower = mlp(tower, name="ctr_tower")
        self.cvr_tower = mlp(tower, name="cvr_tower")
        self.ctr_out = tf.keras.layers.Dense(1, name="ctr_out")
        self.cvr_out = tf.keras.layers.Dense(1, name="cvr_out")

    def _input(self, emb, x):
        e = tf.reshape(emb(x["ids"]), [-1, self.n_fields * self.dim])
        if self.n_dense:
            e = tf.concat([e, tf.math.log1p(tf.maximum(x["dense"], 0.0))], 1)
        return e

    def call(self, x, training=False):
        h = self._input(self.emb, x)
        if self.arch == "separate":
            h_ctr, h_cvr = h, self._input(self.emb_cvr, x)
        elif self.arch == "shared_emb":
            h_ctr = h_cvr = h
        elif self.arch == "shared_bottom":
            h_ctr = h_cvr = self.bottom(h)
        elif self.arch == "mmoe":
            ex = tf.stack([e(h) for e in self.experts], 1)                 # [B, E, d]
            h_ctr = tf.reduce_sum(ex * self.gates[0](h)[:, :, None], 1)
            h_cvr = tf.reduce_sum(ex * self.gates[1](h)[:, :, None], 1)
        else:
            raise ValueError(self.arch)
        ctr = tf.squeeze(self.ctr_out(self.ctr_tower(h_ctr)), -1)
        cvr = tf.squeeze(self.cvr_out(self.cvr_tower(h_cvr)), -1)
        return ctr, cvr


def loss_fn(objective):
    bce = tf.nn.sigmoid_cross_entropy_with_logits

    def f(click, buy, ctr_logit, cvr_logit):
        l_ctr = tf.reduce_mean(bce(labels=click, logits=ctr_logit))
        if objective == "clicked":
            m = click
            l_cvr = tf.reduce_sum(bce(labels=buy, logits=cvr_logit) * m) / tf.maximum(
                tf.reduce_sum(m), 1.0)
            return l_ctr + l_cvr
        # entire space: p_ctcvr = p_ctr * p_cvr, computed in log space for stability
        log_p = tf.math.log_sigmoid(ctr_logit) + tf.math.log_sigmoid(cvr_logit)
        p = tf.exp(log_p)
        log_1mp = tf.math.log(tf.maximum(1.0 - p, 1e-7))
        y = click * buy
        l_ctcvr = -tf.reduce_mean(y * log_p + (1 - y) * log_1mp)
        return l_ctr + l_ctcvr
    return f
