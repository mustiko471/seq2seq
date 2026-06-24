import streamlit as st
import numpy as np
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, LSTM, Dense
from tensorflow.keras.preprocessing.sequence import pad_sequences

st.set_page_config(page_title="Aplikasi Seq2Seq Sederhana", layout="wide")

st.title("Aplikasi Seq2Seq Sederhana")
st.write("Model akan mempelajari cara membalik urutan angka.")

MAX_LEN = 5
VOCAB_SIZE = 20
LATENT_DIM = 64


@st.cache_resource
def train_model():

    n_samples = 1000

    X = []
    Y = []

    for _ in range(n_samples):

        length = np.random.randint(2, MAX_LEN + 1)

        seq = np.random.randint(1, 10, size=length)

        target = seq[::-1]

        X.append(seq)
        Y.append(target)

    encoder_input = pad_sequences(
        X,
        maxlen=MAX_LEN,
        padding='post'
    )

    decoder_target = pad_sequences(
        Y,
        maxlen=MAX_LEN,
        padding='post'
    )

    encoder_input = encoder_input.reshape(-1, MAX_LEN, 1)
    decoder_target = decoder_target.reshape(-1, MAX_LEN, 1)

    encoder_inputs = Input(shape=(MAX_LEN, 1))

    encoder_lstm = LSTM(
        LATENT_DIM,
        return_state=True
    )

    _, state_h, state_c = encoder_lstm(encoder_inputs)

    encoder_states = [state_h, state_c]

    decoder_inputs = Input(shape=(MAX_LEN, 1))

    decoder_lstm = LSTM(
        LATENT_DIM,
        return_sequences=True
    )

    decoder_outputs = decoder_lstm(
        decoder_inputs,
        initial_state=encoder_states
    )

    decoder_dense = Dense(1)

    outputs = decoder_dense(decoder_outputs)

    model = Model(
        [encoder_inputs, decoder_inputs],
        outputs
    )

    model.compile(
        optimizer='adam',
        loss='mse'
    )

    decoder_input_train = np.zeros_like(decoder_target)

    model.fit(
        [encoder_input, decoder_input_train],
        decoder_target,
        epochs=20,
        batch_size=32,
        verbose=0
    )

    return model


model = train_model()

st.subheader("Input Data")

user_input = st.text_input(
    "Masukkan angka dipisahkan spasi",
    "1 2 3 4"
)

if st.button("Prediksi"):

    try:

        seq = list(map(int, user_input.split()))

        padded = pad_sequences(
            [seq],
            maxlen=MAX_LEN,
            padding='post'
        )

        encoder_input = padded.reshape(1, MAX_LEN, 1)

        decoder_input = np.zeros((1, MAX_LEN, 1))

        prediction = model.predict(
            [encoder_input, decoder_input],
            verbose=0
        )

        prediction = np.round(
            prediction.flatten()
        ).astype(int)

        prediction = prediction[:len(seq)]

        st.success("Hasil Seq2Seq")

        col1, col2 = st.columns(2)

        with col1:
            st.write("Input")
            st.write(seq)

        with col2:
            st.write("Output")
            st.write(prediction.tolist())

    except:
        st.error("Masukkan angka yang valid.")