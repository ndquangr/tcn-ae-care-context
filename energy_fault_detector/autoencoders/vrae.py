"""Variational Recurrent Autoencoder (VRAE)."""

from typing import List
import numpy as np
import pandas as pd

import tensorflow as tf
import keras
import keras.ops as kops
import keras.random as krandom

from tensorflow.keras import Model as KerasModel
from tensorflow.keras.layers import Input, Dense, LSTM, RepeatVector, TimeDistributed

from energy_fault_detector.core.autoencoder import Autoencoder


class _SamplingWithKL(keras.layers.Layer):
    """Reparameterization sampling + KL divergence loss as a proper Keras 3 layer.

    Using keras.ops / keras.random (instead of tf.*) so Keras 3 can trace
    this layer with KerasTensors during functional model construction.

    kl_weight_var is a non-trainable tf.Variable so the KLWeightScheduler
    callback can update it between epochs and the change is reflected inside
    @tf.function-traced graphs (a plain Python float would be frozen at trace time).

    free_bits_lambda > 0 activates the "free bits" technique (Kingma et al., 2016
    "Improving Variational Inference with Inverse Autoregressive Flow", Appendix):
    KL per latent dimension is floored at lambda before averaging, preventing the
    model from collapsing low-information dimensions to the prior.
    """

    def __init__(self, kl_weight: float = 1.0, free_bits_lambda: float = 0.0, **kwargs):
        super().__init__(**kwargs)
        self.kl_weight = kl_weight            # kept for get_config() serialisation only
        self.free_bits_lambda = free_bits_lambda  # 0 = disabled (standard ELBO)

    def build(self, input_shape):
        self.kl_weight_var = self.add_weight(
            name='kl_weight_var',
            shape=(),
            initializer=keras.initializers.Constant(self.kl_weight),
            trainable=False,
        )
        super().build(input_shape)

    def call(self, inputs, training=None):
        z_mean, z_log_var = inputs
        if training:
            epsilon = krandom.normal(shape=kops.shape(z_mean))
            z = z_mean + kops.exp(0.5 * z_log_var) * epsilon
        else:
            z = z_mean  # Fix B1: mean-field — deterministic z=μ during inference

        if self.free_bits_lambda > 0:
            # Per-dimension KL averaged over batch, then floor each dim at lambda.
            # Shape: (latent_length,) — axis=0 averages over batch.
            kl_per_dim = -0.5 * kops.mean(
                1 + z_log_var - kops.square(z_mean) - kops.exp(z_log_var),
                axis=0,
            )
            kl_loss = kops.mean(kops.maximum(kl_per_dim, self.free_bits_lambda))
        else:
            kl_loss = -0.5 * kops.mean(
                1 + z_log_var - kops.square(z_mean) - kops.exp(z_log_var)
            )

        self.add_loss(self.kl_weight_var * kl_loss)
        return z

    def get_config(self):
        return {**super().get_config(), 'kl_weight': self.kl_weight,
                'free_bits_lambda': self.free_bits_lambda}


class KLWeightScheduler(keras.callbacks.Callback):
    """Linearly anneals kl_weight_var from `start` to `end` over `warmup_epochs`.

    Attach to model.fit() callbacks when training VRAE with kl_weight_schedule.
    After warmup_epochs the weight stays at `end` for the rest of training.
    """

    def __init__(self, sampling_layer: '_SamplingWithKL', schedule: dict):
        super().__init__()
        self._layer = sampling_layer
        self._start = float(schedule['start'])
        self._end = float(schedule['end'])
        self._warmup = int(schedule['warmup_epochs'])

    def on_epoch_begin(self, epoch: int, logs=None):
        t = min(epoch / max(self._warmup, 1), 1.0)
        new_w = self._start + t * (self._end - self._start)
        self._layer.kl_weight_var.assign(new_w)
        if epoch <= self._warmup:
            tf.print(f"[KLWarmup] epoch {epoch}: kl_weight → {new_w:.4f}")


class CyclicalKLScheduler(keras.callbacks.Callback):
    """Cyclical KL annealing — Fu et al. (2019) 'Cyclical Annealing Schedule:
    A Simple Approach to Mitigating KL Vanishing' (NAACL 2019, Fig. 1).

    Divides training into n_cycles equal cycles of length T/n_cycles.
    Within each cycle:
      - Linear ramp: beta_floor → beta_ceiling over warmup_ratio * cycle_len epochs.
      - Constant phase: stays at beta_ceiling for the remaining epochs.

    Args:
        sampling_layer: The _SamplingWithKL layer whose kl_weight_var to update.
        total_epochs:   Total number of training epochs (used to size each cycle).
        n_cycles:       Number of full annealing cycles.  Paper uses 4.
        beta_floor:     KL weight at the start of each ramp.  Paper uses 0.0.
        beta_ceiling:   KL weight at the end of each ramp.  Config: kl_weight param.
        warmup_ratio:   Fraction of each cycle spent ramping.  Paper uses 0.5.
    """

    def __init__(self, sampling_layer: '_SamplingWithKL',
                 total_epochs: int, n_cycles: int,
                 beta_floor: float, beta_ceiling: float,
                 warmup_ratio: float):
        super().__init__()
        self._layer = sampling_layer
        self._cycle_len = total_epochs / max(n_cycles, 1)
        self._floor = beta_floor
        self._ceiling = beta_ceiling
        self._warmup_end = warmup_ratio * self._cycle_len  # epochs into cycle where ramp ends

    def on_epoch_begin(self, epoch: int, logs=None):
        pos = epoch % self._cycle_len          # position within current cycle [0, cycle_len)
        if pos < self._warmup_end:
            t = pos / max(self._warmup_end, 1)
            new_w = self._floor + t * (self._ceiling - self._floor)
        else:
            new_w = self._ceiling
        self._layer.kl_weight_var.assign(new_w)


class VRAE(Autoencoder):
    """Variational Recurrent Autoencoder.

    Uses LSTM encoder/decoder with a variational latent space (μ, σ).
    Accepts standard 2D input (N, features) from the pipeline and internally
    converts to/from 3D sequences (windows, sequence_length, features).

    Args:
        hidden_size: Number of LSTM units in encoder and decoder.
        latent_length: Dimensionality of the latent space.
        dropout_rate: Dropout rate applied inside LSTM layers.
        kl_weight: Scalar weight for the KL divergence term in the loss.
        sequence_length: Sliding-window length used to create 3D sequences.
        # NEW: train_stride - sliding step used when building training sequences.
        #   Before: default = sequence_length (no overlap), only ~N//seq_len sequences.
        #   After: None -> use sequence_length (old behaviour); a value < sequence_length
        #        creates overlap and increases the number of training sequences.
        train_stride: Step size for training windows. None → non-overlapping (= sequence_length).
        # NEW: clip_norm - gradient clipping as proposed by the VRAE paper (2021).
        #   Before: no gradient clipping.
        #   After: None -> no clipping; float > 0 -> Adam clipnorm (1.0 recommended).
        clip_norm: Max L2-norm for gradient clipping (Adam clipnorm). None = no clipping.
    """

    def __init__(self,
                 # BEFORE: hidden_size=90 (from the paper, which used 6 features)
                 # AFTER:  hidden_size=128 (new default, better suited to ~230 SCADA features)
                 hidden_size: int = 128,
                 hidden_layer_depth: int = 1,
                 # BEFORE: latent_length=20 (from the paper, 6 features, very small bottleneck)
                 # AFTER:  latent_length=32 (new default, proportional to the 128-D space)
                 latent_length: int = 32,
                 batch_size: int = 64,
                 learning_rate: float = 0.0005,
                 epochs: int = 200,
                 dropout_rate: float = 0.2,
                 loss_name: str = 'mean_squared_error',
                 # BEFORE: kl_weight=1.0 (can cause posterior collapse, KL dominates reconstruction)
                 # AFTER:  kl_weight=0.5 (new default, better balance between KL and MSE)
                 kl_weight: float = 0.5,
                 # BEFORE: sequence_length=200 (200 x 10 min = 33 h, too long for SCADA)
                 # AFTER:  sequence_length=72 (72 x 10 min = 12 h, new default)
                 sequence_length: int = 72,
                 metrics: List[str] = None,
                 decay_rate: float = None,
                 decay_steps: float = None,
                 early_stopping: bool = False,
                 patience: int = 10,
                 min_delta: float = 1e-4,
                 noise: float = 0.0,
                 # NEW: train_stride - controls overlap when building training sequences
                 # None = no overlap (= sequence_length), integer < sequence_length = overlap
                 train_stride: int = None,
                 # NEW: clip_norm - gradient clipping as proposed by the VRAE paper (2021)
                 # None = no clipping, 1.0 = clip the gradient L2 norm to at most 1.0
                 clip_norm: float = None,
                 # NEW: kl_weight_schedule - linear warm-up to avoid posterior collapse
                 # None = keep kl_weight fixed during training (old behaviour)
                 # dict: {'type': 'linear_warmup', 'start': 0.01, 'end': 0.5, 'warmup_epochs': 30}
                 kl_weight_schedule: dict = None,
                 # NEW: kl_schedule - choose the KL annealing strategy
                 # 'fixed'        = fixed kl_weight (default, old behaviour)
                 # 'linear_warmup'= use the kl_weight_schedule dict (backward compatible)
                 # 'cyclical'     = cyclical annealing (Fu et al., NAACL 2019)
                 kl_schedule: str = 'fixed',
                 # T3.2 Variant V-A: cyclical schedule parameters
                 # n_cycles: number of annealing cycles over the whole training run (Fu et al. use 4)
                 n_cycles: int = 4,
                 # beta_floor: KL weight at the start of each cycle (Fu et al. use 0.0)
                 beta_floor: float = 0.0,
                 # beta_ceiling: KL weight at the end of the ramp (None -> use kl_weight)
                 beta_ceiling: float = None,
                 # warmup_ratio: fraction of each cycle spent on the ramp (Fu et al. use 0.5)
                 warmup_ratio: float = 0.5,
                 # T3.2 Variant V-B: free bits — Kingma et al. (2016) IAF Appendix
                 # 0.0 = disabled; 0.25 = floor of 0.25 nats per latent dimension
                 free_bits_lambda: float = 0.0,
                 **kwargs):
        metrics = ['mean_absolute_error'] if metrics is None else metrics
        super().__init__(
            learning_rate=learning_rate,
            batch_size=batch_size,
            epochs=epochs,
            loss_name=loss_name,
            metrics=metrics,
            decay_rate=decay_rate,
            decay_steps=decay_steps,
            early_stopping=early_stopping,
            patience=patience,
            min_delta=min_delta,
            noise=noise,
            **kwargs
        )
        self.hidden_size = hidden_size
        self.hidden_layer_depth = hidden_layer_depth
        self.latent_length = latent_length
        self.dropout_rate = dropout_rate
        self.kl_weight = kl_weight
        self.sequence_length = sequence_length
        self.train_stride = train_stride
        self.clip_norm = clip_norm
        self.kl_weight_schedule = kl_weight_schedule
        self.kl_schedule = kl_schedule
        self.n_cycles = n_cycles
        self.beta_floor = beta_floor
        self.beta_ceiling = beta_ceiling  # None → resolved to kl_weight at fit time
        self.warmup_ratio = warmup_ratio
        self.free_bits_lambda = free_bits_lambda
        self._kl_diagnostics: dict | None = None  # populated after each fit()

    def create_model(self, input_dimension: int, **kwargs) -> KerasModel:
        """Build VRAE: LSTM encoder → (μ, σ) → z (+ KL loss) → LSTM decoder."""
        inputs = Input(shape=(self.sequence_length, input_dimension), name='input')

        encoded = LSTM(
            units=self.hidden_size,
            return_sequences=False,
            dropout=self.dropout_rate,
            name='encoder_lstm',
        )(inputs)

        z_mean = Dense(self.latent_length, name='z_mean')(encoded)
        z_log_var = Dense(self.latent_length, name='z_log_var')(encoded)

        # _SamplingWithKL uses keras.ops so Keras 3 can trace with KerasTensors
        z = _SamplingWithKL(kl_weight=self.kl_weight,
                            free_bits_lambda=self.free_bits_lambda,
                            name='z')([z_mean, z_log_var])

        repeated_z = RepeatVector(self.sequence_length, name='repeat_z')(z)
        decoded = LSTM(
            units=self.hidden_size,
            return_sequences=True,
            dropout=self.dropout_rate,
            name='decoder_lstm',
        )(repeated_z)
        outputs = TimeDistributed(
            Dense(input_dimension, activation='linear'),
            name='decoder_output',
        )(decoded)

        self.model = KerasModel(inputs=inputs, outputs=outputs, name='VRAE')

        self.encoder = KerasModel(
            inputs=inputs,
            outputs=[z_mean, z_log_var, z],
            name='VRAE_Encoder',
        )

        return self.model

    def compile_model(self, new_learning_rate: float = None, **kwargs):
        """Compile with reconstruction loss only; KL term lives in the sampling layer."""
        # BEFORE: Adam without gradient clipping
        # AFTER:  add clipnorm if clip_norm is set (as the VRAE 2021 paper suggests, to
        #        avoid gradient explosion in the LSTM)
        optimizer_kwargs = {'learning_rate': new_learning_rate or self.learning_rate}
        if self.clip_norm is not None:
            optimizer_kwargs['clipnorm'] = self.clip_norm
        optimizer = keras.optimizers.Adam(**optimizer_kwargs)
        self.model.compile(optimizer=optimizer, loss=self.loss_name, metrics=self.metrics)

    # ------------------------------------------------------------------
    # 2D ↔ 3D helpers
    # ------------------------------------------------------------------

    def _to_sequences(self, x: np.ndarray) -> np.ndarray:
        """Sliding-window view: (N, F) → (N - seq_len + 1, seq_len, F)."""
        n = len(x)
        if n < self.sequence_length:
            raise ValueError(
                f"Data has {n} samples but sequence_length={self.sequence_length}. "
                "Reduce sequence_length or provide more data."
            )
        return np.stack([x[i:i + self.sequence_length] for i in range(n - self.sequence_length + 1)])

    def _from_sequences(self, seq_out: np.ndarray, n_original: int) -> np.ndarray:
        """Invert sliding-window: (n_windows, seq_len, F) → (n_original, F).

        First seq_len-1 timesteps come from the first window (positions 0..seq_len-2).
        Remaining timesteps take the last position of each successive window.
        Total rows = (seq_len-1) + n_windows = n_original.
        """
        result = np.empty((n_original, seq_out.shape[2]), dtype=seq_out.dtype)
        prefix = min(self.sequence_length - 1, n_original)
        result[:prefix] = seq_out[0, :prefix]
        for t in range(self.sequence_length - 1, n_original):
            result[t] = seq_out[t - self.sequence_length + 1, -1]
        return result

    # ------------------------------------------------------------------
    # Overrides to handle 2D pipeline input
    # ------------------------------------------------------------------

    def __call__(self, x, conditions=None):
        """TF-differentiable 2D→3D→2D pass for ARCANA GradientTape compatibility.

        x is a real tf.Tensor or numpy array here (not a KerasTensor), so tf.*
        ops are safe to use.
        """
        x = tf.cast(x, tf.float32)
        if len(x.shape) == 3:
            return self.model(x)

        # (N, F) → (F, N) → frame → (F, n_windows, seq_len) → (n_windows, seq_len, F)
        x_T = tf.transpose(x)
        framed = tf.signal.frame(x_T, frame_length=self.sequence_length, frame_step=1)
        sequences = tf.transpose(framed, perm=[1, 2, 0])

        seq_out = self.model(sequences, training=False)  # Fix B1: deterministic z=μ via _SamplingWithKL

        # Rebuild (N, F): prefix from first window + last timestep of each window
        # (seq_len-1) + n_windows = (seq_len-1) + (N - seq_len + 1) = N
        prefix = seq_out[0, :self.sequence_length - 1, :]  # (seq_len-1, F)
        last_steps = seq_out[:, -1, :]                     # (n_windows,  F)
        return tf.concat([prefix, last_steps], axis=0)     # (N, F)

    def _make_dataset(self, x: np.ndarray, stride: int) -> tf.data.Dataset:
        """Build a lazy tf.data.Dataset — only one batch in memory at a time.

        stride=sequence_length → non-overlapping chunks (for training).
        stride=1              → sliding window, one window per timestep (for predict).
        """
        ds = tf.keras.utils.timeseries_dataset_from_array(
            data=x,
            targets=None,
            sequence_length=self.sequence_length,
            sequence_stride=stride,
            batch_size=self.batch_size,
        )
        return ds

    def _fit_model(self, x, x_val, epochs, callbacks, **kwargs):
        """Train on sequences with configurable stride.

        BEFORE: stride was always sequence_length (no overlap).
                      Example: 39,000 samples, seq_len=200 -> only ~195 sequences/epoch.
        AFTER:  stride = train_stride if set, otherwise sequence_length.
                      Example: seq_len=72, train_stride=36 -> ~1,082 sequences/epoch (5x more).
                      More sequences expose the model to more varied temporal contexts.

        Memory: batch_size x seq_len x F  (the full set of sequences is not loaded into RAM).
        """
        x_np = x.values if isinstance(x, pd.DataFrame) else np.asarray(x)
        # BEFORE: stride=self.sequence_length (no overlap, few sequences)
        # AFTER:  stride=self.train_stride if set, otherwise sequence_length
        stride = self.train_stride if self.train_stride is not None else self.sequence_length
        train_ds = self._make_dataset(x_np, stride=stride).map(
            lambda seq: (seq, seq)
        )

        val_ds = None
        if x_val is not None:
            x_val_np = x_val.values if isinstance(x_val, pd.DataFrame) else np.asarray(x_val)
            # Validation uses non-overlapping windows to avoid data leakage in the evaluation
            val_ds = self._make_dataset(x_val_np, stride=self.sequence_length).map(
                lambda seq: (seq, seq)
            )

        if self.kl_schedule == 'cyclical':
            # Cyclical annealing: Fu et al. (NAACL 2019).
            # beta_ceiling defaults to kl_weight if not explicitly set in config.
            kl_layer = self.model.get_layer('z')  # _SamplingWithKL layer
            ceiling = self.beta_ceiling if self.beta_ceiling is not None else self.kl_weight
            callbacks = list(callbacks) + [
                CyclicalKLScheduler(kl_layer, epochs, self.n_cycles,
                                    self.beta_floor, ceiling, self.warmup_ratio)
            ]
        elif self.kl_schedule == 'linear_warmup' or self.kl_weight_schedule is not None:
            # Linear warmup (backwards-compat path via kl_weight_schedule dict).
            if self.kl_weight_schedule is not None:
                kl_layer = self.model.get_layer('z')  # _SamplingWithKL layer
                callbacks = list(callbacks) + [KLWeightScheduler(kl_layer, self.kl_weight_schedule)]

        fit_history = self.model.fit(
            train_ds,
            epochs=epochs,
            validation_data=val_ds,
            callbacks=callbacks,
            **kwargs
        )
        self._extend_fit_history(fit_history.history)

        # Compute KL diagnostics on training data (non-overlapping windows for speed).
        # Stored in self._kl_diagnostics so aefdy.py can collect them without
        # re-preprocessing or re-running the encoder separately.
        self._kl_diagnostics = self._compute_kl_diagnostics(x_np)

    def _predict(self, x, **kwargs):
        """Predict with stride=1: every timestep gets scored via the window ending at it.

        Processes one batch at a time (no full materialisation). Only the last
        timestep of each window is kept, so output memory stays small.
        """
        verbose = kwargs.get('verbose', 0)
        x_np = x.values if isinstance(x, pd.DataFrame) else np.asarray(x)
        n, n_features = x_np.shape

        if n < self.sequence_length:
            raise ValueError(
                f"Data has {n} samples but sequence_length={self.sequence_length}."
            )

        result = np.empty((n, n_features), dtype=np.float32)

        # First seq_len-1 timesteps: take from first-window prediction
        first_win = x_np[:self.sequence_length][np.newaxis].astype(np.float32)
        first_out = self.model.predict(first_win, verbose=0)  # (1, seq_len, F)
        prefix = min(self.sequence_length - 1, n)
        result[:prefix] = first_out[0, :prefix]

        # Remaining timesteps: last-step output of each sliding window, batch by batch
        n_windows = n - self.sequence_length + 1
        n_batches = int(np.ceil(n_windows / self.batch_size))
        if verbose:
            print(f"VRAE predict: {n} samples → {n_windows} windows, {n_batches} batches")
        ds = self._make_dataset(x_np, stride=1)
        t = self.sequence_length - 1
        for i, batch in enumerate(ds):
            batch_out = self.model(batch, training=False).numpy()  # (B, seq_len, F)
            last_steps = batch_out[:, -1, :]                       # (B, F)
            end = t + len(last_steps)
            result[t:end] = last_steps
            t = end
            if verbose and (i + 1) % 50 == 0:
                print(f"\r  batch {i + 1}/{n_batches}", end='', flush=True)
        if verbose:
            print(f"\r  batch {n_batches}/{n_batches} - done")

        if isinstance(x, pd.DataFrame):
            return pd.DataFrame(result, index=x.index, columns=x.columns)
        return result

    def _compute_kl_diagnostics(self, x_np: np.ndarray) -> dict:
        """Compute posterior-collapse diagnostics on training data after fit.

        Metrics and thresholds:

        active_units:
            Number of latent dimensions NOT collapsed to the prior.
            Definition: AU_j = 1 if KL_j > 0.1 nats, else 0.
            Threshold 0.1 nats from Lucas et al. (2019) "Don't Blame the ELBO!
            A Linear VAE Perspective on Posterior Collapse" (NeurIPS 2019).

        kl_sig_train:
            Fraction of active units = active_units / latent_length.
            0.0 = full posterior collapse; 1.0 = all dimensions active.

        mu_variance:
            Mean variance of posterior mean μ across latent dimensions,
            averaged over non-overlapping training windows.
            Low value (< 0.01) indicates the encoder ignores the input.

        sigma_mean:
            Mean posterior std = mean(exp(0.5 * log_var)) over all windows
            and dimensions. Near 1.0 = prior; well below 1.0 = informative posterior.
        """
        if not hasattr(self, 'encoder') or self.encoder is None:
            return {}

        try:
            # Non-overlapping windows for speed (stride = sequence_length).
            ds = self._make_dataset(x_np, stride=self.sequence_length)
            mu_list, logvar_list = [], []
            for batch in ds:
                mu_b, logvar_b, _ = self.encoder(batch, training=False)
                mu_list.append(mu_b.numpy())
                logvar_list.append(logvar_b.numpy())

            if not mu_list:
                return {}

            mu = np.concatenate(mu_list, axis=0)       # (n_windows, latent_length)
            logvar = np.concatenate(logvar_list, axis=0)

            # Per-dim KL: -0.5 * mean_batch(1 + logvar_j - mu_j^2 - exp(logvar_j))
            kl_per_dim = -0.5 * np.mean(
                1 + logvar - mu ** 2 - np.exp(logvar), axis=0
            )

            active_mask = kl_per_dim > 0.1
            active_units = int(active_mask.sum())

            return {
                "active_units": active_units,
                "kl_sig_train": round(float(active_units / max(self.latent_length, 1)), 4),
                "mu_variance": round(float(np.mean(np.var(mu, axis=0))), 6),
                "sigma_mean": round(float(np.mean(np.exp(0.5 * logvar))), 6),
                "kl_per_dim_mean": round(float(kl_per_dim.mean()), 6),
                "kl_per_dim_max": round(float(kl_per_dim.max()), 6),
            }
        except Exception:  # pylint: disable=broad-except
            return {}

    def load(self, directory: str, **kwargs):
        """Override base load to pass custom_objects for _SamplingWithKL."""
        import os
        import pickle
        import warnings
        from tensorflow.keras.models import load_model as _load_keras_model
        file_name = os.path.join(directory, self.__class__.__name__)
        with open(file_name + '.attrs', 'rb') as f:
            self.__dict__ = pickle.loads(f.read())
        if os.path.exists(file_name + '.keras'):
            custom_objs = {'_SamplingWithKL': _SamplingWithKL}
            self.model = _load_keras_model(file_name + '.keras', custom_objects=custom_objs)
            if os.path.exists(file_name + '.encoder.keras'):
                self.encoder = _load_keras_model(file_name + '.encoder.keras',
                                                  custom_objects=custom_objs)
        else:
            warnings.warn('No fitted model was found.')
        return self
