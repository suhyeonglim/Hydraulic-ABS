#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""MC port operator net — 2-head output.

    head 0: W_ẍ_MC (2nd-order LPA → x_MC)
    head 1: W_ṗ_MC (1st-order LPA → p_MC)

Same shared-encoder + GRU recurrent head stack as ABS4WheelOperatorNet,
just narrower (fewer heads, smaller input dim).
"""

from __future__ import annotations

import numpy as np
import tensorflow as tf

from config import (
    NP_DTYPE, TF_DTYPE,
    MCPORT_PARAM_KEYS, MCPORT_PARAM_DIM, MCPORT_LOG_SAMPLE,
    MCPORT_EXT_DIM, MCPORT_MAX_ORDER_MECH, MCPORT_N_HEADS,
)

DTYPE = getattr(tf, TF_DTYPE)


class MCPortOperatorNet(tf.keras.Model):
    """Shared encoder + 2-step recurrent heads."""

    def __init__(
        self,
        hidden: int = 256,
        param_dim: int | None = None,
        ext_dim: int | None = None,
        coef_order: int | None = None,
        n_heads: int | None = None,
        phys_mean=None, phys_std=None,
        ext_mean=None, ext_std=None,
    ):
        super().__init__()
        self.hidden_dim = int(hidden)
        self.param_dim = int(param_dim if param_dim is not None else MCPORT_PARAM_DIM)
        self.ext_dim = int(ext_dim if ext_dim is not None else MCPORT_EXT_DIM)
        self.n_coef = int(coef_order if coef_order is not None else MCPORT_MAX_ORDER_MECH) + 1
        self.n_heads = int(n_heads if n_heads is not None else MCPORT_N_HEADS)

        if phys_mean is None:
            phys_mean = np.zeros((self.param_dim,), dtype=NP_DTYPE)
        if phys_std is None:
            phys_std = np.ones((self.param_dim,), dtype=NP_DTYPE)
        if ext_mean is None:
            ext_mean = np.zeros((self.ext_dim,), dtype=NP_DTYPE)
        if ext_std is None:
            ext_std = np.ones((self.ext_dim,), dtype=NP_DTYPE)
        phys_std = np.maximum(np.asarray(phys_std, dtype=NP_DTYPE), 1e-6)
        ext_std = np.maximum(np.asarray(ext_std, dtype=NP_DTYPE), 1e-6)
        self.phys_mean = tf.constant(phys_mean.reshape(1, -1), dtype=DTYPE)
        self.phys_std = tf.constant(phys_std.reshape(1, -1), dtype=DTYPE)
        self.ext_mean = tf.constant(ext_mean.reshape(1, -1), dtype=DTYPE)
        self.ext_std = tf.constant(ext_std.reshape(1, -1), dtype=DTYPE)

        if self.param_dim == len(MCPORT_PARAM_KEYS):
            log_mask = np.array(
                [1.0 if k in MCPORT_LOG_SAMPLE else 0.0 for k in MCPORT_PARAM_KEYS],
                dtype=NP_DTYPE,
            )
        else:
            log_mask = np.zeros((self.param_dim,), dtype=NP_DTYPE)
        self.log_mask = tf.constant(log_mask.reshape(1, -1), dtype=DTYPE)

        # --- shared encoder ---
        self.encoder_l1 = tf.keras.layers.Dense(
            self.hidden_dim, activation="swish", dtype=TF_DTYPE)
        self.encoder_l2 = tf.keras.layers.Dense(
            self.hidden_dim, activation="swish", dtype=TF_DTYPE)
        self.input_skip = tf.keras.layers.Dense(
            self.hidden_dim, activation=None, use_bias=False, dtype=TF_DTYPE)

        # --- GRU + LayerNorm ---
        self.gru_cell = tf.keras.layers.GRUCell(self.hidden_dim, dtype=TF_DTYPE)
        self.h_norm = tf.keras.layers.LayerNormalization(dtype=TF_DTYPE)

        # --- per-head FC + zero-init residual ---
        # NOTE: layers are created in separate loops so that the Keras dense
        # index order matches the saved checkpoints (all head_l1 first, then
        # all head_l2, then all head_skip).
        self.head_l1 = [tf.keras.layers.Dense(
            self.hidden_dim // 2, activation="swish", dtype=TF_DTYPE)
            for _ in range(self.n_heads)]
        self.head_l2 = [tf.keras.layers.Dense(
            self.n_coef, activation=None,
            kernel_initializer="zeros", bias_initializer="zeros",
            dtype=TF_DTYPE)
            for _ in range(self.n_heads)]
        self.head_skip = [tf.keras.layers.Dense(
            self.n_coef, activation=None, use_bias=False,
            kernel_initializer="zeros", dtype=TF_DTYPE)
            for _ in range(self.n_heads)]

        # --- conditioning projections for heads ≥ 2 ---
        self.cond_projs = [None]
        for _ in range(1, self.n_heads):
            self.cond_projs.append(
                tf.keras.layers.Dense(self.hidden_dim, activation=None,
                                      use_bias=False, dtype=TF_DTYPE)
            )

    def _normalize(self, phys_raw, ext_raw):
        phys_log = tf.where(
            tf.cast(self.log_mask, tf.bool),
            tf.math.log(tf.maximum(phys_raw, 1e-30)),
            phys_raw,
        )
        phys_norm = (phys_log - self.phys_mean) / self.phys_std
        ext_norm = (ext_raw - self.ext_mean) / self.ext_std
        return tf.concat([phys_norm, ext_norm], axis=-1)

    def call(self, inputs, training=False):
        inputs = tf.cast(inputs, DTYPE)
        phys_raw = inputs[..., :self.param_dim]
        ext_raw = inputs[..., self.param_dim:self.param_dim + self.ext_dim]
        z_input = self._normalize(phys_raw, ext_raw)

        z1 = self.encoder_l1(z_input, training=training)
        z2 = self.encoder_l2(z1, training=training)
        z_enc = z2 + self.input_skip(z_input)

        batch_size = tf.shape(z_input)[0]
        h = tf.zeros((batch_size, self.hidden_dim), dtype=DTYPE)

        blocks = []
        prev_flat = []
        for k in range(self.n_heads):
            if k == 0:
                step_in = z_enc
            else:
                cond_in = tf.concat(prev_flat, axis=-1)
                step_in = z_enc + self.cond_projs[k](cond_in)

            h, _ = self.gru_cell(step_in, [h], training=training)
            h_n = self.h_norm(h, training=training)

            blk = (self.head_l2[k](self.head_l1[k](h_n, training=training),
                                   training=training)
                   + self.head_skip[k](h_n))
            blocks.append(blk)
            prev_flat.append(blk)

        return tf.stack(blocks, axis=1)   # (B, 2, n_coef)
