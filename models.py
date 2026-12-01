"""SignVision: a CNN-RNN (MobileNetV2 + stacked Bidirectional LSTM) video classifier."""
import keras
from keras import layers


def create_model_BDslr(frames, width, height, channels, output,
                       weights='imagenet', lstm_units=128,
                       dense_units=(200, 150), dropout=0.5,
                       train_backbone=True):
    """
    Build the SignVision model.

    :param frames: number of frames sampled from each video.
    :param width: frame width in pixels.
    :param height: frame height in pixels.
    :param channels: 3 for RGB.
    :param output: number of classes.
    :param weights: 'imagenet' for pretrained MobileNetV2 weights, or None.
    :param lstm_units: units in each direction of each BiLSTM layer.
    :param dense_units: sizes of the feed-forward hidden layers.
    :param dropout: dropout rate after each hidden dense layer.
    :param train_backbone: if False, MobileNetV2 is frozen (feature extractor).
    :return: an uncompiled keras.Model.
    """
    backbone = keras.applications.MobileNetV2(
        weights=weights, include_top=False,
        input_shape=(height, width, channels))
    backbone.trainable = train_backbone

    inputs = keras.Input(shape=(frames, height, width, channels),
                         name='frames')
    # ConvNet applied to every frame
    x = layers.TimeDistributed(backbone, name='mobilenetv2')(inputs)
    x = layers.TimeDistributed(layers.GlobalAveragePooling2D(),
                               name='frame_pooling')(x)

    # Temporal model
    x = layers.Bidirectional(layers.LSTM(lstm_units, return_sequences=True),
                             name='bilstm_1')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Bidirectional(layers.LSTM(lstm_units), name='bilstm_2')(x)

    # Feed-forward classifier
    for units in dense_units:
        x = layers.Dense(units, activation='relu')(x)
        x = layers.Dropout(dropout)(x)
    outputs = layers.Dense(output, activation='softmax', name='predictions')(x)

    return keras.Model(inputs, outputs, name='SignVision')
