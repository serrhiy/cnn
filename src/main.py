import numpy as np
from tensorflow.keras.datasets import mnist
from tensorflow import keras
from tensorflow.keras.layers import Dense, Flatten, Conv2D, MaxPooling2D
import os, tkinter
from PIL import Image, ImageDraw
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

RESOURCES_DIR = os.path.normpath(
    os.path.join(os.path.dirname(os.path.realpath(__file__)), "..", "resources")
)
MODEL_PATH = os.path.join(RESOURCES_DIR, "model.h5")


def train_model():
    (x_train, y_train), (x_test, _) = mnist.load_data()
    x_train = x_train / 255.0
    x_test = x_test / 255.0

    y_train_cat = keras.utils.to_categorical(y_train, 10)

    x_train = np.expand_dims(x_train, axis=3)
    x_test = np.expand_dims(x_test, axis=3)

    model = keras.Sequential(
        [
            Conv2D(
                32, (3, 3), padding="same", activation="relu", input_shape=(28, 28, 1)
            ),
            MaxPooling2D((2, 2), strides=2),
            Conv2D(64, (3, 3), padding="same", activation="relu"),
            MaxPooling2D((2, 2), strides=2),
            Flatten(),
            Dense(128, activation="relu"),
            Dense(10, activation="softmax"),
        ]
    )
    model.compile(
        optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"]
    )
    model.fit(x_train, y_train_cat, batch_size=32, epochs=5, validation_split=0.2)
    return model


def retrive_model():
    if not os.path.exists(MODEL_PATH):
        model = train_model()
        model.save(MODEL_PATH)
        return model
    return keras.models.load_model(MODEL_PATH)


def main():
    model = retrive_model()
    last_x, last_y = None, None

    root = tkinter.Tk()

    canvas_width, canvas_height = 280, 280

    pil_image = Image.new("L", (canvas_width, canvas_height), color=0)
    draw = ImageDraw.Draw(pil_image)

    canvas = tkinter.Canvas(root, width=canvas_width, height=canvas_height, bg="black")
    canvas.pack(padx=10, pady=10)

    btn_frame = tkinter.Frame(root)
    btn_frame.pack(pady=5)

    fig_frame = tkinter.Frame(root)
    fig_frame.pack()

    fig, ax = plt.subplots(figsize=(5, 2))
    fig_canvas = FigureCanvasTkAgg(fig, master=fig_frame)
    fig_canvas.get_tk_widget().pack()

    def paint(event):
        nonlocal last_x, last_y
        if last_x is not None and last_y is not None:
            canvas.create_line(
                last_x,
                last_y,
                event.x,
                event.y,
                fill="white",
                width=20,
                capstyle=tkinter.ROUND,
                smooth=True,
            )
            draw.line([last_x, last_y, event.x, event.y], fill=255, width=20)
        last_x, last_y = event.x, event.y

    def reset(_):
        nonlocal last_x, last_y
        last_x, last_y = None, None

    canvas.bind("<B1-Motion>", paint)
    canvas.bind("<ButtonRelease-1>", reset)

    def clear_canvas():
        canvas.delete("all")
        ax.clear()
        fig_canvas.draw()
        pil_image.paste(0, [0, 0, canvas_width, canvas_height])

    def predict_digit():
        img_small = pil_image.resize((28, 28))
        img_array = np.array(img_small) / 255.0
        img_array = np.expand_dims(img_array, axis=(0, -1))
        prediction = model.predict(img_array)[0]

        ax.clear()
        ax.bar(range(10), prediction, color="skyblue")
        ax.set_xticks(range(10))
        ax.set_ylabel("Probability")
        ax.set_xlabel("Number")
        ax.set_ylim([0, 1])
        fig_canvas.draw()

    predict_btn = tkinter.Button(btn_frame, text="Recognize", command=predict_digit)
    predict_btn.pack(side="left", padx=5)

    clear_btn = tkinter.Button(btn_frame, text="Clear", command=clear_canvas)
    clear_btn.pack(side="left", padx=5)

    root.mainloop()


if __name__ == "__main__":
    main()
