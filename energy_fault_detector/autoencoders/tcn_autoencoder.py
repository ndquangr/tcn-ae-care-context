"""Temporal Convolutional Network Autoencoder (TCN-AE).

TCN autoencoder added on top of the Fraunhofer IEE EnergyFaultDetector (see CHANGES.md).
Adapts Thill, M., Konen, W., Wang, H., Bäck, T. (2021), Applied Soft Computing 112,
107751 (dilated causal convolution encoder-decoder + skip connections, Bai et al.
2018 dilated causal conv) into the AEFDI pipeline.

Deviations from Thill et al. 2021 (deliberate):
  - Loss = MSE, not logcosh — keeps the anomaly-score pipeline (per-feature
    normalized reconstruction error) identical across all 4 architectures.
  - Outlier scoring uses the AEFDI threshold-selector pipeline (P1/P2), not
    Thill's Mahalanobis/sliding-window scoring.

Subclasses VRAE purely to reuse the 2D<->3D
sliding-window plumbing (_to_sequences/_from_sequences/_make_dataset/_fit_model/
_predict/__call__/load), which implements the frozen last-step window->timestamp
rule of the window plumbing. hidden_size/latent_length/
kl_weight from VRAE are not architecturally meaningful here and are left at
VRAE defaults (kl_weight forced to 0.0).
"""

from typing import List, Optional

import keras
from tensorflow.keras import Model as KerasModel
from tensorflow.keras.layers import Input, Conv1D, AveragePooling1D, UpSampling1D, Add

from energy_fault_detector.autoencoders.vrae import VRAE


class TCNAutoencoder(VRAE):
    """TCN encoder-decoder autoencoder with dilated causal convolutions + skip connections.

    Encoder: L layers of dilated causal Conv1D (dilation q_i = 2^i), each contributing
    a 1x1-conv skip connection; skip connections summed; 1x1 conv to `bottleneck_filters`
    channels; AveragePooling1D(pool_size=s) for temporal compression.

    Decoder: UpSampling1D(size=s); L layers of dilated causal Conv1D (dilation
    order reversed); 1x1 conv (linear) back to `input_dimension` channels.

    Receptive field r = 1 + (kernel_size - 1) * sum(dilations) must be >= sequence_length
     for the deepest encoder position to see the full window.

    Args:
        n_layers: Number of dilated conv layers L in encoder (and decoder). 
        kernel_size: Conv1D kernel size k, shared by all layers. 
        n_filters: Filters per dilated conv layer. 
        bottleneck_filters: Channels c of the 1x1 bottleneck conv (latent width). 
        pool_size: AvgPool/UpSample stride s (temporal compression factor). 
        dilations: Explicit dilation list. None -> [2**i for i in range(n_layers)] (Bai 2018).
        sequence_length: Sliding-window length. frozen = 72.
        train_stride: Window step during training. frozen = 36.
        clip_norm: Adam clipnorm. None = no clipping (Thill/Bai do not use gradient
            clipping for TCN — unlike the recurrent (VRAE) branch, which needs it for
            recurrent gradient stability).
    """

    def __init__(
        self,
        n_layers: int = 4,                  # L
        kernel_size: int = 8,                # k
        n_filters: int = 64,                 # 
        bottleneck_filters: int = 16,        # c
        pool_size: int = 4,                  # s
        dilations: Optional[List[int]] = None,  # None -> 2**i, i in range(n_layers) [BAI18]
        batch_size: int = 64,
        learning_rate: float = 1e-3,         # Adam/Keras default [THILL21]
        epochs: int = 400,                   # training schedule, see paper
        sequence_length: int = 72,           # frozen
        train_stride: Optional[int] = 36,    # frozen
        clip_norm: Optional[float] = None,
        loss_name: str = 'mean_squared_error',  # deviation vs THILL21 logcosh
        metrics: List[str] = None,
        early_stopping: bool = True,
        patience: int = 15,                  # training schedule, see paper
        min_delta: float = 0.0005,
        noise: float = 0.0,
        decay_rate: float = None,
        decay_steps: float = None,
        **kwargs,
    ):
        if n_layers < 1:
            raise ValueError(f'n_layers must be >= 1, got {n_layers}.')
        self.n_layers = n_layers
        self.kernel_size = kernel_size
        self.n_filters = n_filters
        self.bottleneck_filters = bottleneck_filters
        self.pool_size = pool_size
        self.dilations = list(dilations) if dilations is not None else [2 ** i for i in range(n_layers)]

        super().__init__(
            batch_size=batch_size,
            learning_rate=learning_rate,
            epochs=epochs,
            loss_name=loss_name,
            metrics=metrics,
            kl_weight=0.0,                   # unused — no variational branch
            kl_weight_schedule=None,         # unused
            sequence_length=sequence_length,
            train_stride=train_stride,
            clip_norm=clip_norm,
            early_stopping=early_stopping,
            patience=patience,
            min_delta=min_delta,
            noise=noise,
            decay_rate=decay_rate,
            decay_steps=decay_steps,
            **kwargs,
        )

    @property
    def receptive_field(self) -> int:
        """r = 1 + (kernel_size - 1) * sum(dilations) [Bai et al. 2018]."""
        return 1 + (self.kernel_size - 1) * sum(self.dilations)

    def create_model(self, input_dimension: int, **kwargs) -> KerasModel:
        """TCN-AE: dilated causal conv encoder (+skip) -> bottleneck -> AvgPool
        -> UpSample -> dilated causal conv decoder -> 1x1 conv(F)."""
        inputs = Input(shape=(self.sequence_length, input_dimension), name='input')

        x = inputs
        skip_connections = []
        for i, dilation in enumerate(self.dilations):
            x = Conv1D(
                filters=self.n_filters,
                kernel_size=self.kernel_size,
                dilation_rate=dilation,
                padding='causal',
                activation='relu',
                kernel_initializer='glorot_normal',  # [THILL21]
                name=f'encoder_conv_{i}',
            )(x)
            skip = Conv1D(
                filters=self.n_filters,
                kernel_size=1,
                padding='same',
                kernel_initializer='glorot_normal',
                name=f'encoder_skip_{i}',
            )(x)
            skip_connections.append(skip)

        summed_skip = Add(name='encoder_skip_sum')(skip_connections) if len(skip_connections) > 1 \
            else skip_connections[0]

        bottleneck = Conv1D(
            filters=self.bottleneck_filters,
            kernel_size=1,
            padding='same',
            kernel_initializer='glorot_normal',
            name='encoder_bottleneck',
        )(summed_skip)

        latent = AveragePooling1D(pool_size=self.pool_size, name='encoder_avgpool')(bottleneck)

        y = UpSampling1D(size=self.pool_size, name='decoder_upsample')(latent)
        for i, dilation in enumerate(reversed(self.dilations)):
            y = Conv1D(
                filters=self.n_filters,
                kernel_size=self.kernel_size,
                dilation_rate=dilation,
                padding='causal',
                activation='relu',
                kernel_initializer='glorot_normal',
                name=f'decoder_conv_{i}',
            )(y)

        outputs = Conv1D(
            filters=input_dimension,
            kernel_size=1,
            padding='same',
            activation='linear',
            kernel_initializer='glorot_normal',
            name='decoder_output',
        )(y)

        self.model = KerasModel(inputs=inputs, outputs=outputs, name='TCNAE')
        self.encoder = KerasModel(inputs=inputs, outputs=latent, name='TCNAE_Encoder')
        return self.model

    def compile_model(self, new_learning_rate: float = None, **kwargs):
        """Compile with Adam + optional gradient clipping. No KL loss term."""
        opt_kwargs = {'learning_rate': new_learning_rate or self.learning_rate}
        if self.clip_norm is not None:
            opt_kwargs['clipnorm'] = self.clip_norm
        optimizer = keras.optimizers.Adam(**opt_kwargs)
        self.model.compile(optimizer=optimizer, loss=self.loss_name, metrics=self.metrics)
